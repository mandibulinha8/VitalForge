from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .cvae import require_torch


def _matrices(catalog: dict[str, Any], kind: str) -> tuple[np.ndarray, np.ndarray]:
    resources = catalog[kind]
    id_to_index = {entry["id"]: index for index, entry in enumerate(resources)}
    inputs = np.asarray([item["embedding"] for item in catalog["examples"]], dtype=np.float32)
    targets = np.zeros((len(inputs), len(resources)), dtype=np.float32)
    key = "wavetable_ids" if kind == "wavetables" else "lfo_ids"
    for row, example in enumerate(catalog["examples"]):
        for resource_id in example[key]:
            targets[row, id_to_index[resource_id]] = 1.0
    return inputs, targets


def _build_projection(dimension: int):
    torch = require_torch()
    return torch.nn.Sequential(
        torch.nn.Linear(dimension, dimension),
        torch.nn.SiLU(),
        torch.nn.LayerNorm(dimension),
        torch.nn.Linear(dimension, dimension),
    )


def _multi_positive_loss(projected, resource_embeddings, targets, temperature: float):
    torch = require_torch()
    projected = torch.nn.functional.normalize(projected, dim=1)
    resources = torch.nn.functional.normalize(resource_embeddings, dim=1)
    logits = projected @ resources.T / temperature
    positive_logits = logits.masked_fill(targets == 0, float("-inf"))
    return (torch.logsumexp(logits, dim=1) - torch.logsumexp(positive_logits, dim=1)).mean()


def _recall_at_k(projected, resource_embeddings, targets, k: int = 5) -> float:
    torch = require_torch()
    projected = torch.nn.functional.normalize(projected, dim=1)
    resources = torch.nn.functional.normalize(resource_embeddings, dim=1)
    top = (projected @ resources.T).topk(min(k, len(resources)), dim=1).indices
    hits = targets.gather(1, top).amax(dim=1)
    return float(hits.float().mean())


def train_resource_selector(
    catalog_path: Path,
    checkpoint: Path,
    *,
    epochs: int = 200,
    seed: int = 42,
    learning_rate: float = 1e-3,
    temperature: float = 0.07,
) -> list[float]:
    torch = require_torch()
    torch.manual_seed(seed)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("format_version") != 2 or not catalog.get("examples"):
        raise ValueError("resource catalog v2 with training examples is required")
    wavetable_x, wavetable_y = _matrices(catalog, "wavetables")
    lfo_x, lfo_y = _matrices(catalog, "lfos")
    dimension = wavetable_x.shape[1]
    wavetable_model = _build_projection(dimension)
    lfo_model = _build_projection(dimension)
    parameters = list(wavetable_model.parameters()) + list(lfo_model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
    inputs = torch.from_numpy(wavetable_x)
    wavetable_targets = torch.from_numpy(wavetable_y)
    lfo_targets = torch.from_numpy(lfo_y)
    wavetable_resources = torch.tensor(
        [item["embedding"] for item in catalog["wavetables"]], dtype=torch.float32
    )
    lfo_resources = torch.tensor(
        [item["embedding"] for item in catalog["lfos"]], dtype=torch.float32
    )
    losses = []
    for epoch in range(epochs):
        wavetable_loss = _multi_positive_loss(
            wavetable_model(inputs), wavetable_resources, wavetable_targets, temperature
        )
        lfo_loss = _multi_positive_loss(
            lfo_model(torch.from_numpy(lfo_x)), lfo_resources, lfo_targets, temperature
        )
        loss = wavetable_loss + lfo_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        print(f"epoch {epoch + 1}/{epochs} resource_loss={losses[-1]:.6f}")
    wavetable_model.eval()
    lfo_model.eval()
    with torch.no_grad():
        wavetable_projected = wavetable_model(inputs)
        lfo_projected = lfo_model(torch.from_numpy(lfo_x))
        metrics = {
            "wavetable_recall_at_5": _recall_at_k(
                wavetable_projected, wavetable_resources, wavetable_targets
            ),
            "lfo_recall_at_5": _recall_at_k(lfo_projected, lfo_resources, lfo_targets),
            "by_subtype": {},
        }
        subtypes = ("sub", "reese", "neuro", "growl", "wobble", "foghorn")
        for subtype in subtypes:
            rows = [
                index
                for index, example in enumerate(catalog["examples"])
                if subtype in {str(tag).lower() for tag in example.get("tags", [])}
            ]
            if rows:
                metrics["by_subtype"][subtype] = {
                    "examples": len(rows),
                    "wavetable_recall_at_5": _recall_at_k(
                        wavetable_projected[rows], wavetable_resources, wavetable_targets[rows]
                    ),
                    "lfo_recall_at_5": _recall_at_k(
                        lfo_projected[rows], lfo_resources, lfo_targets[rows]
                    ),
                }
    print(f"resource_metrics={json.dumps(metrics, sort_keys=True)}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "embedding_source": catalog["embedding_source"],
            "dimension": dimension,
            "wavetable_state": wavetable_model.state_dict(),
            "lfo_state": lfo_model.state_dict(),
            "losses": losses,
            "metrics": metrics,
        },
        checkpoint,
    )
    return losses


def project_resource_query(
    embedding: list[float], checkpoint: Path, kind: str
) -> tuple[list[float], str]:
    torch = require_torch()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = _build_projection(int(saved["dimension"]))
    state_key = "wavetable_state" if kind == "wavetables" else "lfo_state"
    model.load_state_dict(saved[state_key])
    model.eval()
    with torch.no_grad():
        vector = model(torch.tensor([embedding], dtype=torch.float32))[0]
        vector = torch.nn.functional.normalize(vector, dim=0).numpy().tolist()
    return vector, str(saved["embedding_source"])
