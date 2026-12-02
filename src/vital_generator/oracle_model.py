from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .hierarchical_dataset import reconstruct_document
from .pipeline import read_jsonl

BLOCKS = ("oscillators", "filters", "movement", "modulation", "effects")


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('oracle models require: pip install -e ".[ml]"') from exc
    return torch


def _resource_payload(row: dict[str, Any]) -> dict[str, Any]:
    blocks = row["hierarchy"]["blocks"]
    return {
        "resources": blocks["resources"],
        "movement_structured": blocks["movement"].get("structured", {}),
    }


def _resource_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_layout(rows: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = sorted(
        {
            name
            for row in rows
            for block in ("global", *BLOCKS)
            for name in row["hierarchy"]["blocks"][block]["indexed"]
        }
    )
    continuous = {
        block: sorted(
            {
                name
                for row in rows
                for name in row["hierarchy"]["blocks"][block]["continuous"]
            }
        )
        for block in BLOCKS
    }
    indexed_ranges = {}
    continuous_ranges: dict[str, dict[str, list[float]]] = {}
    for name in indexed:
        values = [
            float(value)
            for row in rows
            for block in ("global", *BLOCKS)
            if (value := row["hierarchy"]["blocks"][block]["indexed"].get(name)) is not None
        ]
        indexed_ranges[name] = [min(values), max(values)]
    for block, names in continuous.items():
        continuous_ranges[block] = {}
        for name in names:
            values = [
                float(row["hierarchy"]["blocks"][block]["continuous"][name])
                for row in rows
                if name in row["hierarchy"]["blocks"][block]["continuous"]
            ]
            continuous_ranges[block][name] = [min(values), max(values)]
    resources: dict[str, dict[str, Any]] = {}
    for row in rows:
        payload = _resource_payload(row)
        resources.setdefault(_resource_id(payload), payload)
    return {
        "indexed": indexed,
        "continuous": continuous,
        "indexed_ranges": indexed_ranges,
        "continuous_ranges": continuous_ranges,
        "resource_ids": sorted(resources),
        "resource_payloads": resources,
    }


def _normalize(value: float, limits: list[float]) -> float:
    low, high = limits
    return (value - low) / (high - low) if high > low else 0.0


def encode_rows(rows: list[dict[str, Any]], layout: dict[str, Any]) -> dict[str, np.ndarray]:
    embeddings = np.asarray(
        [row["conditioning"]["text_embedding"] for row in rows], dtype=np.float32
    )
    structures = np.zeros((len(rows), len(layout["indexed"])), dtype=np.float32)
    targets = {
        block: np.zeros((len(rows), len(layout["continuous"][block])), dtype=np.float32)
        for block in BLOCKS
    }
    masks = {block: np.zeros_like(targets[block]) for block in BLOCKS}
    resource_index = {value: index for index, value in enumerate(layout["resource_ids"])}
    resource_targets = np.zeros(len(rows), dtype=np.int64)
    for row_index, row in enumerate(rows):
        blocks = row["hierarchy"]["blocks"]
        indexed_values = {
            name: value
            for block in ("global", *BLOCKS)
            for name, value in blocks[block]["indexed"].items()
        }
        for index, name in enumerate(layout["indexed"]):
            if name in indexed_values:
                structures[row_index, index] = _normalize(
                    float(indexed_values[name]), layout["indexed_ranges"][name]
                )
        for block in BLOCKS:
            values = blocks[block]["continuous"]
            for index, name in enumerate(layout["continuous"][block]):
                if name in values:
                    targets[block][row_index, index] = _normalize(
                        float(values[name]), layout["continuous_ranges"][block][name]
                    )
                    masks[block][row_index, index] = 1.0
        resource_targets[row_index] = resource_index.get(
            _resource_id(_resource_payload(row)), -1
        )
    return {
        "embeddings": embeddings,
        "structures": structures,
        "targets": targets,
        "masks": masks,
        "resource_targets": resource_targets,
    }


def _model_class():
    torch = _torch()

    class OracleBlockModel(torch.nn.Module):
        def __init__(self, embedding_dim: int, layout: dict[str, Any], hidden_dim: int = 512):
            super().__init__()
            input_dim = embedding_dim + len(layout["indexed"])
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.SiLU(),
            )
            self.heads = torch.nn.ModuleDict(
                {
                    block: torch.nn.Linear(hidden_dim, len(layout["continuous"][block]))
                    for block in BLOCKS
                }
            )
            self.resource_head = torch.nn.Linear(hidden_dim, len(layout["resource_ids"]))

        def forward(self, embedding, structure):
            state = self.trunk(torch.cat((embedding, structure), dim=1))
            return (
                {block: torch.sigmoid(head(state)) for block, head in self.heads.items()},
                self.resource_head(state),
            )

    return OracleBlockModel


def train_oracle_model(
    train_path: Path,
    validation_path: Path,
    checkpoint: Path,
    *,
    epochs: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_rows, validation_rows = read_jsonl(train_path), read_jsonl(validation_path)
    layout = build_layout(train_rows)
    train = encode_rows(train_rows, layout)
    validation = encode_rows(validation_rows, layout)
    model = _model_class()(train["embeddings"].shape[1], layout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def tensors(data):
        return {
            "embedding": torch.from_numpy(data["embeddings"]),
            "structure": torch.from_numpy(data["structures"]),
            "targets": {block: torch.from_numpy(data["targets"][block]) for block in BLOCKS},
            "masks": {block: torch.from_numpy(data["masks"][block]) for block in BLOCKS},
            "resources": torch.from_numpy(data["resource_targets"]),
        }

    train_t, validation_t = tensors(train), tensors(validation)
    history = []
    best_loss = float("inf")
    best_state = None
    patience = 30
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        predicted, resource_logits = model(train_t["embedding"], train_t["structure"])
        block_losses = [
            (((predicted[block] - train_t["targets"][block]) ** 2) * train_t["masks"][block]).sum()
            / train_t["masks"][block].sum().clamp_min(1.0)
            for block in BLOCKS
        ]
        loss = sum(block_losses) + 0.1 * torch.nn.functional.cross_entropy(
            resource_logits, train_t["resources"]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_predicted, _ = model(validation_t["embedding"], validation_t["structure"])
            val_loss = sum(
                (((val_predicted[block] - validation_t["targets"][block]) ** 2)
                 * validation_t["masks"][block]).sum()
                / validation_t["masks"][block].sum().clamp_min(1.0)
                for block in BLOCKS
            )
        value = float(val_loss)
        history.append(
            {"epoch": epoch, "train_loss": float(loss.detach()), "validation_loss": value}
        )
        if value < best_loss - 1e-5:
            best_loss, stale = value, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch {epoch}/{epochs} loss={float(loss.detach()):.6f} val={value:.6f}",
                flush=True,
            )
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "oracle-block-v1",
            "layout": layout,
            "embedding_dim": train["embeddings"].shape[1],
            "state_dict": model.state_dict(),
            "history": history,
            "best_validation_loss": best_loss,
        },
        checkpoint,
    )
    return {
        "checkpoint": str(checkpoint),
        "epochs": len(history),
        "best_validation_loss": best_loss,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "resources": len(layout["resource_ids"]),
    }


def load_oracle_model(checkpoint: Path):
    torch = _torch()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = _model_class()(saved["embedding_dim"], saved["layout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved["layout"]


def predict_row(model, layout: dict[str, Any], row: dict[str, Any]) -> tuple[dict[str, Any], int]:
    torch = _torch()
    encoded = encode_rows([row], layout)
    with torch.no_grad():
        outputs, resource_logits = model(
            torch.from_numpy(encoded["embeddings"]), torch.from_numpy(encoded["structures"])
        )
    return {block: outputs[block][0].numpy() for block in BLOCKS}, int(resource_logits.argmax(1))


def substitute_blocks(
    row: dict[str, Any],
    layout: dict[str, Any],
    predictions: dict[str, np.ndarray],
    resource_index: int,
    selected_blocks: set[str],
) -> dict[str, Any]:
    hierarchy = copy.deepcopy(row["hierarchy"])
    blocks = hierarchy["blocks"]
    for block in selected_blocks & set(BLOCKS):
        for index, name in enumerate(layout["continuous"][block]):
            if name not in blocks[block]["continuous"]:
                continue
            low, high = layout["continuous_ranges"][block][name]
            value = low + float(np.clip(predictions[block][index], 0.0, 1.0)) * (high - low)
            blocks[block]["continuous"][name] = min(max(value, low), high)
    if "resources" in selected_blocks:
        resource_id = layout["resource_ids"][resource_index]
        payload = layout["resource_payloads"][resource_id]
        blocks["resources"] = copy.deepcopy(payload["resources"])
        blocks["movement"]["structured"] = copy.deepcopy(payload["movement_structured"])
    return reconstruct_document(hierarchy)
