from pathlib import Path

import numpy as np
import pytest

from vital_generator.cvae import build_model
from vital_generator.ml_train import (
    conditional_kl,
    contrastive_alignment_loss,
    generation_diversity,
    guidance_metrics,
    latent_metrics,
    semantic_retrieval_metrics,
    subtype_metrics,
    train,
    write_loss_plot,
)


def test_write_loss_plot_creates_svg(tmp_path: Path) -> None:
    output = tmp_path / "loss.svg"
    write_loss_plot([0.2, 0.1, 0.05], output)
    svg = output.read_text(encoding="utf-8")
    assert svg.startswith("<svg")
    assert "final: 0.050000" in svg
    assert "Epoch (1–3)" in svg


def test_write_loss_plot_rejects_empty_history(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty loss history"):
        write_loss_plot([], tmp_path / "loss.svg")


def test_train_v2_writes_validation_history(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    matrix = tmp_path / "training.npz"
    rng = np.random.default_rng(42)
    x = rng.random((8, 6), dtype=np.float32)
    x[:, :2] = 0
    x[np.arange(8), np.arange(8) % 2] = 1
    np.savez_compressed(
        matrix,
        x=x,
        condition=rng.random((8, 5), dtype=np.float32),
        feature_weights=np.ones(6, dtype=np.float32),
        binary_mask=np.asarray([0, 0, 1, 1, 1, 0], dtype=np.float32),
        categorical_starts=np.asarray([0], dtype=np.int64),
        categorical_lengths=np.asarray([2], dtype=np.int64),
        module_sizes=np.asarray([2, 4], dtype=np.int64),
        label_pos_weight=np.ones(2, dtype=np.float32),
        sample_weights=np.ones(8, dtype=np.float32),
        modulation_start=np.asarray(2, dtype=np.int64),
        modulation_count=np.asarray(2, dtype=np.int64),
        label_dim=np.asarray(2, dtype=np.int64),
    )
    checkpoint = tmp_path / "model.pt"
    losses = train(matrix, checkpoint, epochs=2, latent_dim=2)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert len(losses) == 2
    assert len(saved["validation_losses"]) == 2
    assert saved["label_dim"] == 2
    assert saved["model_version"] == 9
    assert saved["best_epoch"] in {1, 2}
    assert saved["epochs_completed"] == 2
    assert saved["free_bits"] == pytest.approx(0.05)
    assert saved["latent_cycle_weight"] == pytest.approx(0.05)
    assert saved["diversity_target"] == pytest.approx(0.02)
    assert saved["active_unit_weight"] == pytest.approx(1.0)
    assert saved["contrastive_weight"] == pytest.approx(0.2)
    assert "semantic_metrics" in saved
    assert saved["guidance_weight"] == pytest.approx(0.1)
    assert "decoder_active_dimensions" in saved["latent_metrics"]
    assert saved["latent_metrics"]["latent_dimensions"] == 2
    assert saved["latent_metrics"]["generation_pairwise_l1"] > 0
    assert checkpoint.with_name("model-loss.svg").exists()


def test_free_bits_and_latent_diversity_metrics() -> None:
    torch = pytest.importorskip("torch")
    zeros = torch.zeros((4, 3))
    assert conditional_kl(zeros, zeros, zeros, zeros, free_bits=0.05).item() == pytest.approx(0.05)

    shifted = zeros.clone()
    shifted[:, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    metrics = latent_metrics(shifted, zeros, threshold=0.01)
    assert metrics["active_dimensions"] == 1

    model = build_model(6, 4, latent_dim=3, label_dim=1, semantic_dim=3)
    condition = torch.zeros((1, 4))
    torch.manual_seed(10)
    first = model.generate(condition, 4)
    torch.manual_seed(10)
    repeated = model.generate(condition, 4)
    torch.manual_seed(11)
    different = model.generate(condition, 4)
    assert torch.equal(first, repeated)
    assert not torch.equal(first, different)
    assert generation_diversity(model, condition, count=4) > 0


def test_subtype_metrics_measure_positive_separation() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[4.0, -4.0], [-4.0, 4.0], [3.0, -3.0], [-3.0, 3.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    report = subtype_metrics(logits, targets, ["sub", "neuro"])
    assert report["mean_margin"] > 0.9
    assert report["by_subtype"]["sub"]["recall"] == 1.0


def test_contrastive_alignment_rewards_matching_pairs() -> None:
    torch = pytest.importorskip("torch")
    targets = torch.eye(3)
    aligned = contrastive_alignment_loss(targets, targets)
    mismatched = contrastive_alignment_loss(targets[[1, 2, 0]], targets)
    report = semantic_retrieval_metrics(targets, targets)
    assert aligned < mismatched
    assert report["top1_accuracy"] == 1.0
    assert report["mean_hard_negative_margin"] > 0


def test_guidance_metrics_compare_fixed_scales() -> None:
    torch = pytest.importorskip("torch")
    model = build_model(6, 4, latent_dim=3, label_dim=2, semantic_dim=2, subtype_dim=2)
    condition = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    targets = torch.eye(2)
    report = guidance_metrics(model, condition, targets, 2, ["sub", "neuro"])
    assert set(report["by_guidance"]) == {"1.0", "1.25", "1.5", "2.0", "3.0"}
    assert report["recommended"] in {1.0, 1.25, 1.5, 2.0, 3.0}
