from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .embeddings import embed_text
from .hierarchical_dataset import decompose_document
from .oracle_model import load_oracle_model, predict_row, substitute_blocks
from .preset import load_preset

ASSISTED_BLOCKS = {"movement", "effects", "resources"}
PRESERVED_BLOCKS = {"global", "oscillators", "filters", "modulation"}


def assisted_row(document: dict[str, Any], prompt: str, embedding: list[float]) -> dict[str, Any]:
    return {
        "identity": {"split": "inference", "content_hash": ""},
        "conditioning": {
            "description": prompt,
            "text_embedding": embedding,
        },
        "hierarchy": decompose_document(document),
    }


def generate_assisted(
    base_preset: Path,
    prompt: str,
    checkpoint: Path,
    output: Path,
    *,
    embedding_base_url: str,
    embedding_model: str,
    timeout: float = 120.0,
) -> dict[str, Any]:
    base = load_preset(base_preset)
    embedding = embed_text(
        prompt,
        base_url=embedding_base_url,
        model=embedding_model,
        timeout=timeout,
    )
    model, layout = load_oracle_model(checkpoint)
    if len(embedding) != int(model.trunk[0].in_features - len(layout["indexed"])):
        raise ValueError(
            f"embedding dimension {len(embedding)} does not match checkpoint "
            f"dimension {model.trunk[0].in_features - len(layout['indexed'])}"
        )
    row = assisted_row(base.document, prompt, embedding)
    predictions, resource_index = predict_row(model, layout, row)
    document = substitute_blocks(
        row,
        layout,
        predictions,
        resource_index,
        ASSISTED_BLOCKS,
    )
    document["preset_name"] = f"AI Assisted - {prompt[:48]}"
    document["comments"] = (
        f"Generated from {base_preset.name}. Prompt: {prompt}. "
        "AI blocks: movement, effects, resources."
    )
    output = output.with_suffix(".vital")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    generated = load_preset(output)
    before = decompose_document(base.document)["blocks"]
    after = decompose_document(generated.document)["blocks"]
    preserved = {
        block: before[block] == after[block]
        for block in sorted(PRESERVED_BLOCKS)
    }
    if not all(preserved.values()):
        raise RuntimeError(f"assisted generation changed a preserved block: {preserved}")
    resource_id = layout["resource_ids"][resource_index]
    return {
        "output": str(output),
        "base": str(base_preset),
        "prompt": prompt,
        "checkpoint": str(checkpoint),
        "embedding_model": embedding_model,
        "generated_blocks": sorted(ASSISTED_BLOCKS),
        "preserved_blocks": preserved,
        "resource_id": resource_id,
        "valid_json": True,
        "parameter_hash": generated.parameter_hash,
    }
