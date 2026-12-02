from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .parameter_types import is_official_indexed, module_for_parameter
from .pipeline import read_jsonl, write_jsonl
from .preset import STRUCTURED_KEYS, load_preset
from .splits import family_name

FORMAT_VERSION = 1
SPLIT_NAMES = ("train", "validation", "test")
EFFECT_MODULES = {
    "effect_chorus",
    "effect_compressor",
    "effect_delay",
    "effect_distortion",
    "effect_eq",
    "effect_flanger",
    "effect_phaser",
    "effect_reverb",
}


def block_for_parameter(name: str) -> str:
    module = module_for_parameter(name)
    if module.startswith("osc_") or module in {"sample"} or name.startswith("sub_"):
        return "oscillators"
    if module.startswith("filter_"):
        return "filters"
    if module.startswith(("env_", "lfo_", "random_")):
        return "movement"
    if module == "modulation":
        return "modulation"
    if module in EFFECT_MODULES:
        return "effects"
    return "global"


def _empty_blocks() -> dict[str, dict[str, Any]]:
    return {
        name: {"indexed": {}, "continuous": {}}
        for name in ("global", "oscillators", "filters", "movement", "modulation", "effects")
    }


def decompose_document(document: dict[str, Any]) -> dict[str, Any]:
    settings = document["settings"]
    blocks = _empty_blocks()
    structured: dict[str, Any] = {}
    for name, value in settings.items():
        if name in STRUCTURED_KEYS:
            structured[name] = value
            continue
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)):
            raise TypeError(f"unsupported non-numeric setting: {name}")
        section = "indexed" if is_official_indexed(name) else "continuous"
        blocks[block_for_parameter(name)][section][name] = value

    blocks["movement"]["structured"] = {
        name: structured.pop(name) for name in ("lfos", "random_values") if name in structured
    }
    blocks["modulation"]["routes"] = structured.pop("modulations", [])
    blocks["resources"] = {
        name: structured.pop(name)
        for name in ("wavetables", "sample", "custom_warps")
        if name in structured
    }
    if structured:
        raise ValueError(f"unassigned structured settings: {sorted(structured)}")
    return {
        "metadata": {name: value for name, value in document.items() if name != "settings"},
        "blocks": blocks,
    }


def reconstruct_document(hierarchy: dict[str, Any]) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    blocks = hierarchy["blocks"]
    for block_name in ("global", "oscillators", "filters", "movement", "modulation", "effects"):
        block = blocks[block_name]
        for section in ("indexed", "continuous"):
            for name, value in block[section].items():
                if name in settings:
                    raise ValueError(f"duplicate setting during reconstruction: {name}")
                settings[name] = value
    settings.update(blocks["movement"].get("structured", {}))
    settings["modulations"] = blocks["modulation"].get("routes", [])
    settings.update(blocks.get("resources", {}))
    return {**hierarchy["metadata"], "settings": settings}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _identity(record: dict[str, Any], split: str) -> dict[str, Any]:
    return {
        "relative_path": record["relative_path"],
        "content_hash": record.get("content_hash", ""),
        "parameter_hash": record.get("parameter_hash", ""),
        "family": family_name(record),
        "split": split,
    }


def hierarchical_record(
    record: dict[str, Any], document: dict[str, Any], split: str
) -> dict[str, Any]:
    hierarchy = decompose_document(document)
    reconstructed = reconstruct_document(hierarchy)
    if _canonical(reconstructed) != _canonical(document):
        raise ValueError(f"lossy hierarchy for {record['relative_path']}")
    hash_payload = json.dumps(reconstructed, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()
    expected = str(record.get("content_hash", ""))
    if expected and digest != expected:
        raise ValueError(f"content hash mismatch for {record['relative_path']}")
    return {
        "format_version": FORMAT_VERSION,
        "identity": _identity(record, split),
        "conditioning": {
            name: record[name]
            for name in (
                "description",
                "description_source",
                "text_embedding",
                "embedding_source",
                "labels",
                "analysis",
                "provenance",
            )
            if name in record
        },
        "hierarchy": hierarchy,
    }


def _training_constraints(records: list[dict[str, Any]]) -> dict[str, Any]:
    values: dict[tuple[str, str, str], list[float | int]] = {}
    for record in records:
        blocks = record["hierarchy"]["blocks"]
        for block_name in ("global", "oscillators", "filters", "movement", "modulation", "effects"):
            for section in ("indexed", "continuous"):
                for name, value in blocks[block_name][section].items():
                    values.setdefault((block_name, section, name), []).append(value)
    result: dict[str, Any] = {}
    for (block, section, name), observed in sorted(values.items()):
        target = result.setdefault(block, {}).setdefault(section, {})
        if section == "indexed":
            target[name] = {"values": sorted(set(observed)), "count": len(observed)}
        else:
            target[name] = {
                "min": min(observed),
                "max": max(observed),
                "count": len(observed),
            }
    return result


def _validate_split_isolation(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    intersections: dict[str, dict[str, int]] = {}
    for field in ("content_hash", "parameter_hash", "family"):
        values = {
            split: {str(row["identity"].get(field, "")) for row in rows if row["identity"].get(field)}
            for split, rows in records.items()
        }
        overlaps = {
            f"{left}_{right}": len(values[left] & values[right])
            for index, left in enumerate(SPLIT_NAMES)
            for right in SPLIT_NAMES[index + 1 :]
        }
        intersections[field] = overlaps
        if any(overlaps.values()):
            raise ValueError(f"split leakage detected for {field}: {overlaps}")
    return intersections


def export_hierarchical_dataset(
    split_dir: Path, preset_root: Path, output_dir: Path
) -> dict[str, Any]:
    exported: dict[str, list[dict[str, Any]]] = {}
    block_counts: Counter[str] = Counter()
    for split in SPLIT_NAMES:
        source = split_dir / f"{split}.jsonl"
        if not source.is_file():
            raise FileNotFoundError(source)
        rows = []
        for record in read_jsonl(source):
            preset_path = preset_root / str(record["relative_path"])
            if not preset_path.is_file():
                raise FileNotFoundError(preset_path)
            row = hierarchical_record(record, load_preset(preset_path).document, split)
            rows.append(row)
            for name, block in row["hierarchy"]["blocks"].items():
                if name == "resources" or any(block.get(key) for key in block):
                    block_counts[name] += 1
        exported[split] = rows

    intersections = _validate_split_isolation(exported)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in exported.items():
        write_jsonl(rows, output_dir / f"{split}.jsonl")
    constraints = {
        "format_version": FORMAT_VERSION,
        "source_split": "train",
        "blocks": _training_constraints(exported["train"]),
    }
    (output_dir / "train-constraints.json").write_text(
        json.dumps(constraints, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "format_version": FORMAT_VERSION,
        "source_split_dir": str(split_dir),
        "preset_root": str(preset_root),
        "rows": {name: len(exported[name]) for name in SPLIT_NAMES},
        "lossless_reconstructions": sum(map(len, exported.values())),
        "split_intersections": intersections,
        "block_presence": dict(sorted(block_counts.items())),
        "constraints": "train-constraints.json",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
