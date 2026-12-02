from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .labels import infer_labels
from .parameter_types import (
    is_official_indexed,
    is_slot_modulation_parameter,
    module_for_parameter,
)
from .pipeline import read_jsonl

TEXT_DIM = 256
BASS_SUBTYPES = ("sub", "reese", "neuro", "growl", "wobble", "foghorn")


def text_vector(text: str, dimension: int = TEXT_DIM) -> np.ndarray:
    """Legacy deterministic vector used only when no semantic embedding is supplied."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = words + [f"{a}_{b}" for a, b in itertools.pairwise(words)]
    vector = np.zeros(dimension, dtype=np.float32)
    for token in tokens:
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "little") % dimension
        vector[index] += -1.0 if digest[4] & 1 else 1.0
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def _control_spec(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(record["controls"].get(name, 0.0)) for record in records]
    unique = sorted(set(values))
    module = module_for_parameter(name)
    if is_official_indexed(name):
        if unique == [0.0, 1.0] or unique in ([0.0], [1.0]):
            kind = "binary"
        else:
            kind = "categorical"
        return {
            "name": name,
            "kind": kind,
            "classes": unique,
            "module": module,
            "source": "Vital ValueDetails::kIndexed",
        }
    return {
        "name": name,
        "kind": "continuous",
        "min": min(values),
        "max": max(values),
        "module": module,
        "source": "Vital non-indexed parameter; empirical normalization",
    }


def _spec_width(spec: dict[str, Any]) -> int:
    return len(spec["classes"]) if spec["kind"] == "categorical" else 1


def _module_layout(controls: list[dict[str, Any]], edge_count: int) -> list[dict[str, Any]]:
    layout: list[dict[str, Any]] = []
    offset = 0
    current = ""
    start = 0
    for spec in controls:
        module = spec["module"]
        if current and module != current:
            layout.append({"name": current, "start": start, "length": offset - start})
            start = offset
        current = module
        offset += _spec_width(spec)
    if current:
        layout.append({"name": current, "start": start, "length": offset - start})
    # Edge existence and edge amount are kept together in a dedicated graph head.
    layout.append({"name": "modulation_graph", "start": offset, "length": edge_count * 2})
    return layout


def build_profile(records: list[dict[str, Any]]) -> dict[str, Any]:
    names = {
        name
        for record in records
        for name in record["controls"]
        if not is_slot_modulation_parameter(name)
    }
    controls = [_control_spec(name, records) for name in names]
    controls.sort(key=lambda spec: (spec["module"], spec["name"]))
    edge_counts = Counter(
        f"{item.get('source', '')}\u0000{item.get('destination', '')}"
        for record in records
        for item in record.get("modulations", [])
        if item.get("source") and item.get("destination")
    )
    edges = sorted(edge_counts)
    categories = sorted(
        {str(record.get("labels", {}).get("category", "unknown")) for record in records}
    )
    tags = sorted(
        {str(tag) for record in records for tag in record.get("labels", {}).get("tags", [])}
    )
    template = min(
        records,
        key=lambda record: (
            bool(record["analysis"].get("has_active_sample")),
            sum(
                name not in {"Init", "Basic Shapes", "Sine"}
                for name in record["analysis"].get("wavetable_names", [])
            ),
            record["analysis"].get("active_modulation_count", 0),
        ),
    )["relative_path"]
    return {
        "format_version": 4,
        "normalization": "typed_vital_parameters",
        "parameter_reference": "Vital tools/synth_parameters.cpp ValueDetails",
        "controls": controls,
        "modulation_edges": edges,
        "module_layout": _module_layout(controls, len(edges)),
        "text_dimension": len(records[0]["text_embedding"]),
        "embedding_source": records[0]["embedding_source"],
        "condition_categories": categories,
        "condition_tags": tags,
        "bass_subtypes": [tag for tag in BASS_SUBTYPES if tag in tags],
        "label_dimension": len(categories) + len(tags),
        "template_relative_path": template,
    }


def label_vector(category: str, tags: list[str], profile: dict[str, Any]) -> np.ndarray:
    categories = profile.get("condition_categories", [])
    known_tags = profile.get("condition_tags", [])
    values = [float(category == item) for item in categories]
    tag_set = set(tags)
    values.extend(float(item in tag_set) for item in known_tags)
    return np.asarray(values, dtype=np.float32)


def prompt_condition(
    prompt: str, profile: dict[str, Any], embedding: list[float] | np.ndarray | None = None
) -> np.ndarray:
    labels = infer_labels(relative_path="", preset_name=prompt)
    if embedding is None:
        text = text_vector(prompt, profile["text_dimension"])
    else:
        text = np.asarray(embedding, dtype=np.float32)
        if text.shape != (profile["text_dimension"],):
            raise ValueError("prompt embedding dimension does not match the profile")
    explicit = label_vector(str(labels["category"]), list(labels["tags"]), profile)
    return np.concatenate((text, explicit))


def _route_amounts(record: dict[str, Any]) -> dict[str, float]:
    amounts: dict[str, float] = {}
    for slot, item in enumerate(record.get("modulations", []), start=1):
        source, destination = item.get("source"), item.get("destination")
        if not source or not destination:
            continue
        edge = f"{source}\u0000{destination}"
        amounts[edge] = float(record["controls"].get(f"modulation_{slot}_amount", 0.0))
    return amounts


def encode_record(record: dict[str, Any], profile: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    values: list[float] = []
    for spec in profile["controls"]:
        value = float(record["controls"].get(spec["name"], 0.0))
        if spec["kind"] == "categorical":
            values.extend(float(value == item) for item in spec["classes"])
        elif spec["kind"] == "binary":
            values.append(float(value >= 0.5))
        else:
            span = spec["max"] - spec["min"]
            values.append((value - spec["min"]) / span if span else 0.0)
    route_amounts = _route_amounts(record)
    edges = profile["modulation_edges"]
    values.extend(float(edge in route_amounts) for edge in edges)
    # Vital modulation amounts are stored internally in [-1, 1].
    values.extend((np.clip(route_amounts.get(edge, 0.0), -1.0, 1.0) + 1.0) / 2.0 for edge in edges)
    labels = record.get("labels", {})
    explicit = label_vector(
        str(labels.get("category", "unknown")), list(labels.get("tags", [])), profile
    )
    semantic = np.asarray(record["text_embedding"], dtype=np.float32)
    return np.asarray(values, dtype=np.float32), np.concatenate((semantic, explicit))


def feature_metadata(
    profile: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[int]]:
    weights: list[float] = []
    binary: list[float] = []
    categorical: list[tuple[int, int]] = []
    offset = 0
    for spec in profile["controls"]:
        width = _spec_width(spec)
        if spec["kind"] == "categorical":
            categorical.append((offset, width))
            weights.extend(1.0 for _ in range(width))
            binary.extend(0.0 for _ in range(width))
        elif spec["kind"] == "binary":
            weights.append(1.0)
            binary.append(1.0)
        else:
            weights.append(1.0)
            binary.append(0.0)
        offset += width
    edge_count = len(profile["modulation_edges"])
    weights.extend(1.0 for _ in range(edge_count))
    binary.extend(1.0 for _ in range(edge_count))
    weights.extend(1.0 for _ in range(edge_count))
    binary.extend(0.0 for _ in range(edge_count))
    module_sizes = [int(item["length"]) for item in profile["module_layout"]]
    return (
        np.asarray(weights, dtype=np.float32),
        np.asarray(binary, dtype=np.float32),
        categorical,
        module_sizes,
    )


def prepare(
    dataset: Path,
    profile_path: Path,
    matrix_path: Path,
    *,
    skip_incomplete_captions: bool = False,
    category: str | None = None,
) -> dict[str, Any]:
    records = read_jsonl(dataset)
    incomplete = [
        record
        for record in records
        if not str(record.get("description_source", "")).startswith("local_llm:sonic-v2:")
    ]
    if incomplete and not skip_incomplete_captions:
        raise ValueError(
            f"{len(incomplete)}/{len(records)} presets do not have sonic-v2 LLM captions; "
            "finish the describe command before ml-prepare"
        )
    if skip_incomplete_captions:
        records = [record for record in records if record not in incomplete]
    if category is not None:
        records = [
            record
            for record in records
            if str(record.get("labels", {}).get("category", "")).casefold()
            == category.casefold()
        ]
    if not records:
        raise ValueError("no presets remain after caption/category filtering")
    missing_embeddings = [record for record in records if not record.get("text_embedding")]
    embedding_sources = {record.get("embedding_source") for record in records}
    embedding_dimensions = {len(record.get("text_embedding", [])) for record in records}
    if missing_embeddings or len(embedding_sources) != 1 or len(embedding_dimensions) != 1:
        raise ValueError(
            "all presets need embeddings from one model and with one dimension; run ml-embed"
        )
    profile = build_profile(records)
    encoded = [encode_record(record, profile) for record in records]
    x = np.stack([item[0] for item in encoded])
    condition = np.stack([item[1] for item in encoded])
    weights, binary_mask, categorical, module_sizes = feature_metadata(profile)
    label_targets = condition[:, -profile["label_dimension"] :]
    tag_offset = len(profile["condition_categories"])
    subtype_indices = np.asarray(
        [tag_offset + profile["condition_tags"].index(tag) for tag in profile["bass_subtypes"]],
        dtype=np.int64,
    )
    subtype_targets = label_targets[:, subtype_indices]
    positive_counts = label_targets.sum(axis=0)
    label_pos_weight = np.clip(
        (len(records) - positive_counts) / np.maximum(positive_counts, 1.0), 1.0, 20.0
    ).astype(np.float32)
    rarity = np.sqrt(len(records) / np.maximum(positive_counts, 1.0))
    sample_weights = np.max(np.where(label_targets > 0, rarity[None, :], 1.0), axis=1)
    sample_weights = np.clip(sample_weights, 1.0, 4.0).astype(np.float32)
    sample_weights /= sample_weights.mean()
    subtype_counts = subtype_targets.sum(axis=0)
    subtype_pos_weight = np.clip(
        (len(records) - subtype_counts) / np.maximum(subtype_counts, 1.0), 1.0, 30.0
    ).astype(np.float32)
    subtype_rarity = np.sqrt(len(records) / np.maximum(subtype_counts, 1.0))
    subtype_sample_weights = np.max(
        np.where(subtype_targets > 0, subtype_rarity[None, :], 1.0), axis=1
    )
    subtype_sample_weights = np.clip(subtype_sample_weights, 1.0, 6.0).astype(np.float32)
    subtype_sample_weights /= subtype_sample_weights.mean()
    modulation_start = sum(_spec_width(spec) for spec in profile["controls"])
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        matrix_path,
        x=x,
        condition=condition,
        feature_weights=weights,
        binary_mask=binary_mask,
        categorical_starts=np.asarray([item[0] for item in categorical], dtype=np.int64),
        categorical_lengths=np.asarray([item[1] for item in categorical], dtype=np.int64),
        module_sizes=np.asarray(module_sizes, dtype=np.int64),
        label_pos_weight=label_pos_weight,
        sample_weights=sample_weights,
        modulation_start=np.asarray(modulation_start, dtype=np.int64),
        modulation_count=np.asarray(len(profile["modulation_edges"]), dtype=np.int64),
        label_dim=np.asarray(profile["label_dimension"], dtype=np.int64),
        subtype_indices=subtype_indices,
        subtype_names=np.asarray(profile["bass_subtypes"]),
        subtype_pos_weight=subtype_pos_weight,
        subtype_sample_weights=subtype_sample_weights,
    )
    return {
        "rows": len(records),
        "feature_dimension": x.shape[1],
        "condition_dimension": condition.shape[1],
        "label_dimension": profile["label_dimension"],
        "categorical_controls": len(categorical),
        "modules": len(module_sizes),
        "max_label_weight": float(label_pos_weight.max()),
        "max_sample_weight": float(sample_weights.max()),
        "skipped_caption_rows": len(incomplete) if skip_incomplete_captions else 0,
        "category_filter": category,
    }


def decode_features(
    vector: np.ndarray, profile: dict[str, Any]
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    controls: dict[str, float | int] = {}
    offset = 0
    for spec in profile["controls"]:
        if spec["kind"] == "categorical":
            width = len(spec["classes"])
            controls[spec["name"]] = spec["classes"][int(np.argmax(vector[offset : offset + width]))]
            offset += width
        elif spec["kind"] == "binary":
            controls[spec["name"]] = int(vector[offset] >= 0.5)
            offset += 1
        else:
            value = spec["min"] + float(np.clip(vector[offset], 0, 1)) * (
                spec["max"] - spec["min"]
            )
            controls[spec["name"]] = value
            offset += 1
    edges = profile["modulation_edges"]
    presence = vector[offset : offset + len(edges)]
    amounts = vector[offset + len(edges) : offset + len(edges) * 2]
    modulations: list[dict[str, Any]] = []
    expected_routes = min(64, max(0, round(float(np.clip(presence, 0, 1).sum()))))
    selected = set(np.argsort(presence)[-expected_routes:]) if expected_routes else set()
    for index, edge in enumerate(edges):
        if index in selected:
            source, destination = edge.split("\u0000", 1)
            modulations.append(
                {
                    "source": source,
                    "destination": destination,
                    "amount": float(np.clip(amounts[index], 0, 1) * 2.0 - 1.0),
                }
            )
    return controls, modulations[:64]
