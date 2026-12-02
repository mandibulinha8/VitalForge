from __future__ import annotations

from pathlib import Path

import numpy as np

from .cvae import build_model, require_torch


def conditional_kl(mu, logvar, prior_mu, prior_logvar, free_bits: float = 0.0):
    """Mean conditional KL, with an optional minimum budget per latent dimension."""
    torch = require_torch()
    per_value = 0.5 * (
        prior_logvar
        - logvar
        + (logvar.exp() + (mu - prior_mu).square()) / prior_logvar.exp()
        - 1
    )
    per_dimension = per_value.mean(dim=0)
    if free_bits:
        per_dimension = torch.clamp(per_dimension, min=free_bits)
    return per_dimension.mean()


def latent_metrics(mu, prior_mu, threshold: float = 0.01) -> dict[str, float | int]:
    """Measure how many posterior residual dimensions carry dataset-level variation."""
    residual_variance = (mu - prior_mu).var(dim=0, unbiased=False)
    return {
        "active_dimensions": int((residual_variance > threshold).sum()),
        "latent_dimensions": int(residual_variance.numel()),
        "mean_residual_variance": float(residual_variance.mean()),
        "active_unit_threshold": threshold,
    }


def generation_diversity(model, condition, *, count: int = 8, seed: int = 1729) -> float:
    """Mean pairwise feature distance for repeated samples of one condition."""
    torch = require_torch()
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        samples = model.generate(condition[:1], count)
    distances = torch.pdist(samples, p=1) / samples.shape[1]
    return float(distances.mean()) if len(distances) else 0.0


def decoder_active_dimensions(model, condition, threshold: float = 1e-4) -> dict[str, object]:
    """Count dimensions whose one-standard-deviation change affects decoded features."""
    torch = require_torch()
    with torch.no_grad():
        current = condition[:1]
        hidden = model.prior(current)
        prior_mu = model.prior_mu(hidden)
        prior_std = torch.exp(0.5 * model.prior_logvar(hidden))
        base = model.activate(model.decode_logits(prior_mu, current))
        sensitivities = []
        for index in range(prior_mu.shape[1]):
            perturbed = prior_mu.clone()
            perturbed[:, index] += prior_std[:, index]
            decoded = model.activate(model.decode_logits(perturbed, current))
            sensitivities.append(float((decoded - base).abs().mean()))
    return {
        "decoder_active_dimensions": sum(value > threshold for value in sensitivities),
        "decoder_activity_threshold": threshold,
        "mean_decoder_sensitivity": sum(sensitivities) / len(sensitivities),
    }


def subtype_metrics(logits, targets, names: list[str]) -> dict[str, object]:
    torch = require_torch()
    probabilities = torch.sigmoid(logits)
    result: dict[str, object] = {"by_subtype": {}}
    margins = []
    for index, name in enumerate(names):
        positives = targets[:, index].bool()
        negatives = ~positives
        recall = float((probabilities[positives, index] >= 0.5).float().mean()) if positives.any() else 0.0
        positive_score = float(probabilities[positives, index].mean()) if positives.any() else 0.0
        negative_score = float(probabilities[negatives, index].mean()) if negatives.any() else 0.0
        margin = positive_score - negative_score
        margins.append(margin)
        result["by_subtype"][name] = {
            "examples": int(positives.sum()),
            "recall": recall,
            "positive_score": positive_score,
            "negative_score": negative_score,
            "margin": margin,
        }
    result["mean_margin"] = sum(margins) / len(margins) if margins else 0.0
    return result


def contrastive_alignment_loss(projected, targets, temperature: float = 0.07, weights=None):
    torch = require_torch()
    projected = torch.nn.functional.normalize(projected, dim=1)
    targets = torch.nn.functional.normalize(targets, dim=1)
    logits = projected @ targets.T / temperature
    labels = torch.arange(len(logits), device=logits.device)
    preset_to_text = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    text_to_preset = torch.nn.functional.cross_entropy(logits.T, labels, reduction="none")
    losses = (preset_to_text + text_to_preset) / 2.0
    return (losses * weights).mean() if weights is not None else losses.mean()


def semantic_retrieval_metrics(projected, targets) -> dict[str, float]:
    torch = require_torch()
    projected = torch.nn.functional.normalize(projected, dim=1)
    targets = torch.nn.functional.normalize(targets, dim=1)
    similarities = projected @ targets.T
    diagonal = similarities.diag()
    masked = similarities.clone()
    masked.fill_diagonal_(float("-inf"))
    margins = diagonal - masked.max(dim=1).values
    predictions = similarities.argmax(dim=1)
    expected = torch.arange(len(similarities), device=similarities.device)
    return {
        "top1_accuracy": float((predictions == expected).float().mean()),
        "mean_pair_similarity": float(diagonal.mean()),
        "mean_hard_negative_margin": float(margins.mean()),
    }


def subtype_semantic_margins(
    model, condition, subtype_targets, semantic_dim: int, names: list[str]
) -> dict[str, object]:
    torch = require_torch()
    prototypes = []
    centroids = []
    valid_names = []
    for index, name in enumerate(names):
        rows = subtype_targets[:, index].bool()
        if not rows.any():
            continue
        prototypes.append(condition[rows].mean(dim=0))
        centroids.append(condition[rows, :semantic_dim].mean(dim=0))
        valid_names.append(name)
    if len(prototypes) < 2:
        return {"by_subtype": {}, "mean_margin": 0.0, "positive_margins": 0}
    prototype_matrix = torch.stack(prototypes)
    centroid_matrix = torch.nn.functional.normalize(torch.stack(centroids), dim=1)
    generated = model.generate(prototype_matrix, 1, temperature=0.0)
    projected = torch.nn.functional.normalize(model.semantic_projection(generated), dim=1)
    similarities = projected @ centroid_matrix.T
    result: dict[str, object] = {"by_subtype": {}}
    margins = []
    for index, name in enumerate(valid_names):
        own = float(similarities[index, index])
        others = torch.cat((similarities[index, :index], similarities[index, index + 1 :]))
        margin = own - float(others.max())
        margins.append(margin)
        result["by_subtype"][name] = {"score": own, "margin": margin}
    result["mean_margin"] = sum(margins) / len(margins)
    result["positive_margins"] = sum(margin > 0 for margin in margins)
    return result


def guidance_metrics(
    model,
    condition,
    subtype_targets,
    semantic_dim: int,
    names: list[str],
    values: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0, 3.0),
) -> dict[str, object]:
    torch = require_torch()
    prototypes = []
    centroids = []
    valid_names = []
    for index, name in enumerate(names):
        rows = subtype_targets[:, index].bool()
        if rows.any():
            prototypes.append(condition[rows].mean(dim=0))
            centroids.append(condition[rows, :semantic_dim].mean(dim=0))
            valid_names.append(name)
    if len(prototypes) < 2:
        return {"by_guidance": {}, "recommended": 1.0}
    prototype_matrix = torch.stack(prototypes)
    centroid_matrix = torch.nn.functional.normalize(torch.stack(centroids), dim=1)
    reports = {}
    best_value = values[0]
    best_score = float("-inf")
    for value in values:
        generated = model.generate(prototype_matrix, 1, temperature=0.0, guidance=value)
        subtype_probabilities = torch.sigmoid(model.classify_subtype(generated))
        semantic = torch.nn.functional.normalize(model.semantic_projection(generated), dim=1)
        similarities = semantic @ centroid_matrix.T
        subtype_margins = []
        semantic_margins = []
        for index in range(len(valid_names)):
            other_subtypes = torch.cat(
                (subtype_probabilities[index, :index], subtype_probabilities[index, index + 1 :])
            )
            other_semantics = torch.cat(
                (similarities[index, :index], similarities[index, index + 1 :])
            )
            subtype_margins.append(
                float((subtype_probabilities[index, index] - other_subtypes.max()).detach())
            )
            semantic_margins.append(
                float((similarities[index, index] - other_semantics.max()).detach())
            )
        report = {
            "subtype_margin": sum(subtype_margins) / len(subtype_margins),
            "semantic_margin": sum(semantic_margins) / len(semantic_margins),
            "positive_semantic_margins": sum(margin > 0 for margin in semantic_margins),
        }
        reports[str(value)] = report
        score = report["subtype_margin"] + report["semantic_margin"]
        if score > best_score:
            best_score = score
            best_value = value
    return {"by_guidance": reports, "recommended": best_value}


def write_loss_plot(
    losses: list[float], output: Path, validation_losses: list[float] | None = None
) -> None:
    if not losses:
        raise ValueError("cannot plot an empty loss history")
    width, height = 960, 540
    left, right, top, bottom = 82, 28, 38, 68
    plot_width = width - left - right
    plot_height = height - top - bottom
    all_losses = losses + (validation_losses or [])
    low, high = min(all_losses), max(all_losses)
    span = high - low or 1.0
    points = []
    for index, loss in enumerate(losses):
        x = left + (index / max(len(losses) - 1, 1)) * plot_width
        y = top + ((high - loss) / span) * plot_height
        points.append(f"{x:.2f},{y:.2f}")
    validation_points = []
    for index, loss in enumerate(validation_losses or []):
        x = left + (index / max(len(losses) - 1, 1)) * plot_width
        y = top + ((high - loss) / span) * plot_height
        validation_points.append(f"{x:.2f},{y:.2f}")
    grid = []
    for step in range(6):
        fraction = step / 5
        y = top + fraction * plot_height
        value = high - fraction * span
        grid.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" '
            'stroke="#263449" stroke-width="1"/>'
            f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" '
            f'fill="#9fb0c6" font-size="13">{value:.4f}</text>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#0f1724"/>
<text x="{width/2}" y="25" text-anchor="middle" fill="#eef4ff" font-size="20"
font-family="sans-serif">CVAE training loss</text>
{''.join(grid)}
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#9fb0c6"/>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"
stroke="#9fb0c6"/>
<polyline points="{' '.join(points)}" fill="none" stroke="#55d6be" stroke-width="3"
stroke-linejoin="round" stroke-linecap="round"/>
<polyline points="{' '.join(validation_points)}" fill="none" stroke="#ffb454" stroke-width="3"
stroke-linejoin="round" stroke-linecap="round"/>
<text x="{width/2}" y="{height-18}" text-anchor="middle" fill="#9fb0c6" font-size="14"
font-family="sans-serif">Epoch (1–{len(losses)})</text>
<text x="18" y="{height/2}" text-anchor="middle" fill="#9fb0c6" font-size="14"
font-family="sans-serif" transform="rotate(-90 18 {height/2})">Loss</text>
<text x="{width-right}" y="{top+18}" text-anchor="end" fill="#55d6be" font-size="14"
font-family="sans-serif">final: {losses[-1]:.6f}</text>
<text x="{width-right}" y="{top+38}" text-anchor="end" fill="#ffb454" font-size="14"
font-family="sans-serif">validation: {(validation_losses or [float('nan')])[-1]:.6f}</text>
</svg>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")


def train(
    matrix: Path,
    checkpoint: Path,
    *,
    epochs: int,
    seed: int = 42,
    latent_dim: int = 64,
    plot: Path | None = None,
    kl_beta: float = 0.01,
    label_weight: float = 0.1,
    validation_fraction: float = 0.15,
    patience: int = 50,
    min_delta: float = 1e-4,
    condition_dropout: float = 0.1,
    semantic_weight: float = 0.1,
    free_bits: float = 0.05,
    active_unit_threshold: float = 0.01,
    latent_cycle_weight: float = 0.05,
    diversity_weight: float = 0.5,
    diversity_target: float = 0.02,
    active_unit_weight: float = 1.0,
    subtype_weight: float = 0.5,
    contrastive_weight: float = 0.2,
    semantic_temperature: float = 0.07,
    guidance_weight: float = 0.1,
    guidance_margin: float = 0.2,
) -> list[float]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if any(
        value < 0
        for value in (
            kl_beta,
            label_weight,
            free_bits,
            latent_cycle_weight,
            diversity_weight,
            diversity_target,
            active_unit_weight,
            subtype_weight,
            contrastive_weight,
            guidance_weight,
            guidance_margin,
        )
    ):
        raise ValueError("loss weights cannot be negative")
    if patience < 0 or min_delta < 0:
        raise ValueError("early stopping values cannot be negative")
    if (
        not 0 <= condition_dropout < 1
        or semantic_weight < 0
        or active_unit_threshold < 0
        or semantic_temperature <= 0
    ):
        raise ValueError("invalid conditioning loss settings")
    torch = require_torch()
    torch.manual_seed(seed)
    data = np.load(matrix)
    x = torch.from_numpy(data["x"])
    condition = torch.from_numpy(data["condition"])
    weights = torch.from_numpy(data["feature_weights"])
    binary_mask = torch.from_numpy(data["binary_mask"]).bool()
    sample_weights = torch.from_numpy(data["sample_weights"])
    label_pos_weight = torch.from_numpy(data["label_pos_weight"])
    subtype_indices = torch.from_numpy(
        data.get("subtype_indices", np.asarray([], dtype=np.int64))
    ).long()
    subtype_names = data.get("subtype_names", np.asarray([], dtype=str)).tolist()
    subtype_pos_weight = torch.from_numpy(
        data.get("subtype_pos_weight", np.asarray([], dtype=np.float32))
    )
    subtype_sample_weights = torch.from_numpy(
        data.get("subtype_sample_weights", np.ones(len(x), dtype=np.float32))
    )
    modulation_start = int(data["modulation_start"])
    modulation_count = int(data["modulation_count"])
    categorical_groups = list(
        zip(
            data["categorical_starts"].astype(int).tolist(),
            data["categorical_lengths"].astype(int).tolist(),
        )
    )
    module_sizes = data["module_sizes"].astype(int).tolist()
    categorical_mask = torch.zeros(x.shape[1], dtype=torch.bool)
    for start, length in categorical_groups:
        categorical_mask[start : start + length] = True
    label_dim = int(data["label_dim"])
    semantic_dim = condition.shape[1] - label_dim
    if len(x) < 2:
        raise ValueError("training requires at least two presets")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=generator)
    validation_size = max(1, round(len(x) * validation_fraction))
    validation_size = min(validation_size, len(x) - 1)
    validation_indices = order[:validation_size]
    train_indices = order[validation_size:]
    train_x, validation_x = x[train_indices], x[validation_indices]
    train_sample_weights = sample_weights[train_indices]
    validation_sample_weights = sample_weights[validation_indices]
    train_subtype_weights = subtype_sample_weights[train_indices]
    validation_subtype_weights = subtype_sample_weights[validation_indices]
    train_condition = condition[train_indices]
    validation_condition = condition[validation_indices]
    model = build_model(
        x.shape[1],
        condition.shape[1],
        latent_dim=latent_dim,
        label_dim=label_dim,
        categorical_groups=categorical_groups,
        module_sizes=module_sizes,
        semantic_dim=semantic_dim,
        subtype_dim=len(subtype_indices),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses: list[float] = []
    validation_losses: list[float] = []
    best_validation = float("inf")
    best_state = None
    best_epoch = 0
    stopping_reference = float("inf")
    epochs_without_improvement = 0
    warmup_epochs = max(1, round(epochs * 0.25))
    for epoch in range(epochs):
        model.train()
        dropout_mask = (
            torch.rand((len(train_condition), 1)) < condition_dropout
            if condition_dropout
            else torch.zeros((len(train_condition), 1), dtype=torch.bool)
        )
        decoder_condition = torch.where(
            dropout_mask, torch.zeros_like(train_condition), train_condition
        )
        reconstruction, logits, mu, logvar, prior_mu, prior_logvar, z = model(
            train_x, decoder_condition
        )
        continuous_mask = ~(binary_mask | categorical_mask)
        continuous_loss = (
            torch.nn.functional.smooth_l1_loss(
                reconstruction[:, continuous_mask],
                train_x[:, continuous_mask],
                reduction="none",
            )
            * weights[continuous_mask]
        ).mean(dim=1)
        binary_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, binary_mask], train_x[:, binary_mask], reduction="none"
        ).mean(dim=1)
        categorical_loss = torch.stack(
            [
                torch.nn.functional.cross_entropy(
                    logits[:, start : start + length],
                    train_x[:, start : start + length].argmax(dim=1),
                )
                for start, length in categorical_groups
            ]
        ).mean(dim=0)
        reconstruction_loss = (
            (continuous_loss + binary_loss + categorical_loss) * train_sample_weights
        ).mean()
        predicted_density = reconstruction[
            :, modulation_start : modulation_start + modulation_count
        ].sum(dim=1) / 64.0
        target_density = train_x[
            :, modulation_start : modulation_start + modulation_count
        ].sum(dim=1) / 64.0
        density_loss = torch.nn.functional.smooth_l1_loss(
            predicted_density, target_density
        )
        kl = conditional_kl(mu, logvar, prior_mu, prior_logvar, free_bits)
        label_targets = train_condition[:, -label_dim:]
        label_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model.classify(reconstruction),
            label_targets,
            pos_weight=label_pos_weight,
            reduction="none",
        ).mean(dim=1)
        label_loss = (label_loss * train_sample_weights).mean()
        if len(subtype_indices):
            subtype_targets = label_targets[:, subtype_indices]
            subtype_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model.classify_subtype(reconstruction),
                subtype_targets,
                pos_weight=subtype_pos_weight,
                reduction="none",
            ).mean(dim=1)
            subtype_loss = (subtype_loss * train_subtype_weights).mean()
            empty_condition = torch.zeros_like(decoder_condition)
            empty_hidden = model.prior(empty_condition)
            empty_z = model.prior_mu(empty_hidden) + torch.randn_like(z) * torch.exp(
                0.5 * model.prior_logvar(empty_hidden)
            )
            unconditional = model.activate(
                model.decode_logits(empty_z, empty_condition)
            )
            conditional_subtype = model.classify_subtype(reconstruction)
            unconditional_subtype = model.classify_subtype(unconditional)
            subtype_direction = subtype_targets * 2.0 - 1.0
            subtype_guidance_loss = torch.relu(
                guidance_margin
                - subtype_direction * (conditional_subtype - unconditional_subtype)
            ).mean()
        else:
            subtype_loss = reconstruction.new_tensor(0.0)
            empty_condition = torch.zeros_like(decoder_condition)
            empty_hidden = model.prior(empty_condition)
            empty_z = model.prior_mu(empty_hidden) + torch.randn_like(z) * torch.exp(
                0.5 * model.prior_logvar(empty_hidden)
            )
            unconditional = model.activate(
                model.decode_logits(empty_z, empty_condition)
            )
            subtype_guidance_loss = reconstruction.new_tensor(0.0)
        semantic_projection = model.semantic_projection(reconstruction)
        semantic_loss = (
            1.0
            - torch.nn.functional.cosine_similarity(
                semantic_projection, train_condition[:, :semantic_dim], dim=1
            )
        )
        semantic_loss = (semantic_loss * train_sample_weights).mean()
        contrastive_loss = contrastive_alignment_loss(
            semantic_projection,
            train_condition[:, :semantic_dim],
            semantic_temperature,
            train_sample_weights,
        )
        conditioned_similarity = torch.nn.functional.cosine_similarity(
            semantic_projection, train_condition[:, :semantic_dim], dim=1
        )
        unconditional_similarity = torch.nn.functional.cosine_similarity(
            model.semantic_projection(unconditional),
            train_condition[:, :semantic_dim],
            dim=1,
        )
        semantic_guidance_loss = torch.relu(
            guidance_margin - (conditioned_similarity - unconditional_similarity)
        ).mean()
        guidance_loss = subtype_guidance_loss + semantic_guidance_loss
        latent_cycle_loss = torch.nn.functional.smooth_l1_loss(
            model.reconstruct_latent(reconstruction), z.detach()
        )
        alternate_z = prior_mu + torch.randn_like(prior_mu) * torch.exp(0.5 * prior_logvar)
        alternate = model.activate(model.decode_logits(alternate_z, decoder_condition))
        diversity_loss = torch.relu(
            diversity_target - (reconstruction - alternate).abs().mean(dim=1)
        ).mean()
        active_unit_loss = torch.relu(
            active_unit_threshold - (mu - prior_mu).var(dim=0, unbiased=False)
        ).mean()
        warmup = min(1.0, (epoch + 1) / warmup_epochs)
        loss = (
            reconstruction_loss
            + (kl_beta * warmup) * kl
            + label_weight * label_loss
            + subtype_weight * subtype_loss
            + semantic_weight * semantic_loss
            + contrastive_weight * contrastive_loss
            + guidance_weight * guidance_loss
            + latent_cycle_weight * latent_cycle_loss
            + diversity_weight * diversity_loss
            + active_unit_weight * active_unit_loss
            + 0.05 * density_loss
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            (
                val_reconstruction,
                val_logits,
                val_mu,
                val_logvar,
                val_prior_mu,
                val_prior_logvar,
                val_z,
            ) = model(validation_x, validation_condition)
            val_continuous_loss = (
                torch.nn.functional.smooth_l1_loss(
                    val_reconstruction[:, continuous_mask],
                    validation_x[:, continuous_mask],
                    reduction="none",
                )
                * weights[continuous_mask]
            ).mean(dim=1)
            val_binary_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                val_logits[:, binary_mask], validation_x[:, binary_mask], reduction="none"
            ).mean(dim=1)
            val_categorical_loss = torch.stack(
                [
                    torch.nn.functional.cross_entropy(
                        val_logits[:, start : start + length],
                        validation_x[:, start : start + length].argmax(dim=1),
                    )
                    for start, length in categorical_groups
                ]
            ).mean(dim=0)
            val_reconstruction_loss = (
                (
                    val_continuous_loss + val_binary_loss + val_categorical_loss
                )
                * validation_sample_weights
            ).mean()
            val_predicted_density = val_reconstruction[
                :, modulation_start : modulation_start + modulation_count
            ].sum(dim=1) / 64.0
            val_target_density = validation_x[
                :, modulation_start : modulation_start + modulation_count
            ].sum(dim=1) / 64.0
            val_density_loss = torch.nn.functional.smooth_l1_loss(
                val_predicted_density, val_target_density
            )
            val_kl = conditional_kl(
                val_mu, val_logvar, val_prior_mu, val_prior_logvar, free_bits
            )
            val_label_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model.classify(val_reconstruction),
                validation_condition[:, -label_dim:],
                pos_weight=label_pos_weight,
                reduction="none",
            ).mean(dim=1)
            val_label_loss = (val_label_loss * validation_sample_weights).mean()
            if len(subtype_indices):
                val_subtype_targets = validation_condition[:, -label_dim:][
                    :, subtype_indices
                ]
                val_subtype_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model.classify_subtype(val_reconstruction),
                    val_subtype_targets,
                    pos_weight=subtype_pos_weight,
                    reduction="none",
                ).mean(dim=1)
                val_subtype_loss = (
                    val_subtype_loss * validation_subtype_weights
                ).mean()
                val_empty_condition = torch.zeros_like(validation_condition)
                val_empty_hidden = model.prior(val_empty_condition)
                val_empty_z = model.prior_mu(val_empty_hidden) + torch.randn_like(val_z) * torch.exp(
                    0.5 * model.prior_logvar(val_empty_hidden)
                )
                val_unconditional = model.activate(
                    model.decode_logits(val_empty_z, val_empty_condition)
                )
                val_subtype_guidance_loss = torch.relu(
                    guidance_margin
                    - (val_subtype_targets * 2.0 - 1.0)
                    * (
                        model.classify_subtype(val_reconstruction)
                        - model.classify_subtype(val_unconditional)
                    )
                ).mean()
            else:
                val_subtype_targets = validation_condition.new_zeros(
                    (len(validation_condition), 0)
                )
                val_subtype_loss = val_reconstruction.new_tensor(0.0)
                val_empty_condition = torch.zeros_like(validation_condition)
                val_empty_hidden = model.prior(val_empty_condition)
                val_empty_z = model.prior_mu(val_empty_hidden) + torch.randn_like(val_z) * torch.exp(
                    0.5 * model.prior_logvar(val_empty_hidden)
                )
                val_unconditional = model.activate(
                    model.decode_logits(val_empty_z, val_empty_condition)
                )
                val_subtype_guidance_loss = val_reconstruction.new_tensor(0.0)
            val_semantic_loss = (
                1.0
                - torch.nn.functional.cosine_similarity(
                    model.semantic_projection(val_reconstruction),
                    validation_condition[:, :semantic_dim],
                    dim=1,
                )
            )
            val_semantic_loss = (val_semantic_loss * validation_sample_weights).mean()
            val_contrastive_loss = contrastive_alignment_loss(
                model.semantic_projection(val_reconstruction),
                validation_condition[:, :semantic_dim],
                semantic_temperature,
                validation_sample_weights,
            )
            val_conditioned_similarity = torch.nn.functional.cosine_similarity(
                model.semantic_projection(val_reconstruction),
                validation_condition[:, :semantic_dim],
                dim=1,
            )
            val_unconditional_similarity = torch.nn.functional.cosine_similarity(
                model.semantic_projection(val_unconditional),
                validation_condition[:, :semantic_dim],
                dim=1,
            )
            val_semantic_guidance_loss = torch.relu(
                guidance_margin
                - (val_conditioned_similarity - val_unconditional_similarity)
            ).mean()
            val_guidance_loss = val_subtype_guidance_loss + val_semantic_guidance_loss
            val_latent_cycle_loss = torch.nn.functional.smooth_l1_loss(
                model.reconstruct_latent(val_reconstruction), val_z.detach()
            )
            val_alternate_z = val_prior_mu + torch.randn_like(val_prior_mu) * torch.exp(
                0.5 * val_prior_logvar
            )
            val_alternate = model.activate(
                model.decode_logits(val_alternate_z, validation_condition)
            )
            val_diversity_loss = torch.relu(
                diversity_target
                - (val_reconstruction - val_alternate).abs().mean(dim=1)
            ).mean()
            val_active_unit_loss = torch.relu(
                active_unit_threshold
                - (val_mu - val_prior_mu).var(dim=0, unbiased=False)
            ).mean()
            val_loss = (
                val_reconstruction_loss
                + kl_beta * val_kl
                + label_weight * val_label_loss
                + subtype_weight * val_subtype_loss
                + semantic_weight * val_semantic_loss
                + contrastive_weight * val_contrastive_loss
                + guidance_weight * val_guidance_loss
                + latent_cycle_weight * val_latent_cycle_loss
                + diversity_weight * val_diversity_loss
                + active_unit_weight * val_active_unit_loss
                + 0.05 * val_density_loss
            )
            validation_losses.append(float(val_loss))
        current_validation = validation_losses[-1]
        if current_validation < best_validation:
            best_validation = current_validation
            best_epoch = epoch + 1
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
        if epoch + 1 >= warmup_epochs:
            if current_validation < stopping_reference - min_delta:
                stopping_reference = current_validation
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        print(
            f"epoch {epoch + 1}/{epochs} train={losses[-1]:.6f} "
            f"validation={validation_losses[-1]:.6f}"
        )
        if patience and epochs_without_improvement >= patience:
            print(
                f"early stopping at epoch {epoch + 1}; "
                f"best epoch={best_epoch} validation={best_validation:.6f}"
            )
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        evaluation_reconstruction, _, metric_mu, _, metric_prior_mu, _, _ = model(
            validation_x, validation_condition
        )
    metrics = latent_metrics(metric_mu, metric_prior_mu, active_unit_threshold)
    metrics.update(decoder_active_dimensions(model, validation_condition))
    metrics["generation_pairwise_l1"] = generation_diversity(
        model, validation_condition
    )
    with torch.no_grad():
        subtype_logits = (
            model.classify_subtype(evaluation_reconstruction)
            if len(subtype_indices)
            else val_subtype_targets
        )
        subtype_report = subtype_metrics(
            subtype_logits, val_subtype_targets, subtype_names
        )
    print(f"subtype_metrics mean_margin={subtype_report['mean_margin']:.6f}")
    with torch.no_grad():
        semantic_report = semantic_retrieval_metrics(
            model.semantic_projection(evaluation_reconstruction),
            validation_condition[:, :semantic_dim],
        )
        subtype_semantic_report = subtype_semantic_margins(
            model,
            validation_condition,
            val_subtype_targets,
            semantic_dim,
            subtype_names,
        )
        guidance_report = guidance_metrics(
            model,
            validation_condition,
            val_subtype_targets,
            semantic_dim,
            subtype_names,
        )
    print(
        f"semantic_metrics top1={semantic_report['top1_accuracy']:.6f} "
        f"subtype_positive_margins={subtype_semantic_report['positive_margins']}/"
        f"{len(subtype_semantic_report['by_subtype'])}"
    )
    print(f"guidance_metrics recommended={guidance_report['recommended']}")
    print(
        f"latent_metrics posterior_active={metrics['active_dimensions']}/{latent_dim} "
        f"decoder_active={metrics['decoder_active_dimensions']}/{latent_dim} "
        f"pairwise_l1={metrics['generation_pairwise_l1']:.6f}"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_version": 9,
            "state_dict": model.state_dict(),
            "feature_dim": x.shape[1],
            "condition_dim": condition.shape[1],
            "latent_dim": latent_dim,
            "label_dim": label_dim,
            "categorical_groups": categorical_groups,
            "module_sizes": module_sizes,
            "seed": seed,
            "losses": losses,
            "validation_losses": validation_losses,
            "kl_beta": kl_beta,
            "label_weight": label_weight,
            "validation_fraction": validation_fraction,
            "best_epoch": best_epoch,
            "best_validation": best_validation,
            "epochs_completed": len(losses),
            "patience": patience,
            "min_delta": min_delta,
            "condition_dropout": condition_dropout,
            "semantic_weight": semantic_weight,
            "free_bits": free_bits,
            "latent_metrics": metrics,
            "latent_cycle_weight": latent_cycle_weight,
            "diversity_weight": diversity_weight,
            "diversity_target": diversity_target,
            "active_unit_weight": active_unit_weight,
            "subtype_dim": len(subtype_indices),
            "subtype_indices": subtype_indices.tolist(),
            "subtype_weight": subtype_weight,
            "subtype_metrics": subtype_report,
            "contrastive_weight": contrastive_weight,
            "semantic_temperature": semantic_temperature,
            "semantic_metrics": semantic_report,
            "subtype_semantic_metrics": subtype_semantic_report,
            "guidance_weight": guidance_weight,
            "guidance_margin": guidance_margin,
            "guidance_metrics": guidance_report,
            "semantic_dim": semantic_dim,
            "modulation_start": modulation_start,
            "modulation_count": modulation_count,
        },
        checkpoint,
    )
    plot_path = plot or checkpoint.with_name(f"{checkpoint.stem}-loss.svg")
    write_loss_plot(losses, plot_path, validation_losses)
    print(f"loss plot: {plot_path}")
    return losses
