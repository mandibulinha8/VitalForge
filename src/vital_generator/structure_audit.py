from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .ml_features import BASS_SUBTYPES
from .pipeline import read_jsonl
from .parameter_types import module_for_parameter

STRUCTURAL_SUFFIXES = (
    "_destination",
    "_filter_input",
    "_model",
    "_on",
    "_spectral_morph_type",
    "_stack_style",
    "_style",
    "_unison_voices",
    "_waveform",
)
STRUCTURAL_GLOBALS = {
    "effect_chain_order",
    "sample_loop",
    "sample_on",
    "sub_on",
    "sub_waveform",
}
EFFECTS = ("chorus", "compressor", "delay", "distortion", "eq", "flanger", "phaser", "reverb")


def _active_modules(controls: dict[str, Any]) -> list[str]:
    modules = []
    for index in range(1, 4):
        if float(controls.get(f"osc_{index}_on", 0.0)) >= 0.5:
            modules.append(f"osc_{index}")
    for name in ("sample", "sub"):
        if float(controls.get(f"{name}_on", 0.0)) >= 0.5:
            modules.append(name)
    for name in ("1", "2", "fx"):
        if float(controls.get(f"filter_{name}_on", 0.0)) >= 0.5:
            modules.append(f"filter_{name}")
    for effect in EFFECTS:
        if float(controls.get(f"{effect}_on", 0.0)) >= 0.5:
            modules.append(f"effect_{effect}")
    return modules


def structure_signature(record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    controls = record["controls"]
    indexed = {
        name: float(value)
        for name, value in controls.items()
        if name in STRUCTURAL_GLOBALS or name.endswith(STRUCTURAL_SUFFIXES)
    }
    routes = sorted(
        [str(route.get("source", "")), str(route.get("destination", ""))]
        for route in record.get("modulations", [])
        if route.get("source") and route.get("destination")
    )
    structure = {
        "active_modules": _active_modules(controls),
        "indexed_structure": indexed,
        "routes": routes,
    }
    payload = json.dumps(structure, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest(), structure


def coarse_structure_signature(record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    controls = record["controls"]
    active_modules = _active_modules(controls)
    route_classes: Counter[tuple[str, str]] = Counter()
    for route in record.get("modulations", []):
        source, destination = str(route.get("source", "")), str(route.get("destination", ""))
        if not source or not destination:
            continue
        source_family = re.sub(r"_\d+$", "", source)
        route_classes[(source_family, module_for_parameter(destination))] += 1
    coarse = {
        "active_modules": active_modules,
        "oscillator_destinations": {
            f"osc_{index}": float(controls.get(f"osc_{index}_destination", 0.0))
            for index in range(1, 4)
            if f"osc_{index}" in active_modules
        },
        "filter_types": {
            f"filter_{name}": [
                float(controls.get(f"filter_{name}_model", 0.0)),
                float(controls.get(f"filter_{name}_style", 0.0)),
            ]
            for name in ("1", "2", "fx")
            if f"filter_{name}" in active_modules
        },
        "route_classes": [
            [source, destination, count]
            for (source, destination), count in sorted(route_classes.items())
        ],
    }
    payload = json.dumps(coarse, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest(), coarse


def resource_signature(record: dict[str, Any]) -> str:
    analysis = record.get("analysis", {})
    resources = {
        "wavetables": analysis.get("wavetable_names", []),
        "sample_active": bool(analysis.get("has_active_sample")),
        "sample_name": analysis.get("sample_name", ""),
    }
    payload = json.dumps(resources, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _group_summary(
    record_indices: list[int],
    signatures: list[str],
    coarse_signatures: list[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    counts = Counter(signatures[index] for index in record_indices)
    coarse_counts = Counter(coarse_signatures[index] for index in record_indices)
    examples: dict[str, list[str]] = defaultdict(list)
    for index in record_indices:
        signature = signatures[index]
        if len(examples[signature]) < 3:
            examples[signature].append(str(records[index].get("preset_name", "")))
    return {
        "presets": len(record_indices),
        "unique_structures": len(counts),
        "singleton_structures": sum(count == 1 for count in counts.values()),
        "unique_coarse_structures": len(coarse_counts),
        "singleton_coarse_structures": sum(count == 1 for count in coarse_counts.values()),
        "most_common": [
            {"signature": signature, "count": count, "examples": examples[signature]}
            for signature, count in counts.most_common(10)
        ],
    }


def audit_structures(
    dataset: Path,
    output: Path,
    *,
    markdown: Path | None = None,
    split_dir: Path | None = None,
) -> dict[str, Any]:
    records = read_jsonl(dataset)
    signatures = []
    coarse_signatures = []
    resource_signatures = []
    structures = []
    route_counts: Counter[tuple[str, str]] = Counter()
    module_counts: Counter[str] = Counter()
    for record in records:
        signature, structure = structure_signature(record)
        coarse_signature, _ = coarse_structure_signature(record)
        signatures.append(signature)
        coarse_signatures.append(coarse_signature)
        structures.append(structure)
        resource_signatures.append(resource_signature(record))
        module_counts.update(structure["active_modules"])
        route_counts.update(tuple(route) for route in structure["routes"])

    category_indices: dict[str, list[int]] = defaultdict(list)
    subtype_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        labels = record.get("labels", {})
        category_indices[str(labels.get("category", "unknown"))].append(index)
        for subtype in set(labels.get("tags", [])) & set(BASS_SUBTYPES):
            subtype_indices[subtype].append(index)

    split_counts: Counter[str] = Counter()
    if split_dir is not None:
        membership = {}
        for name in ("train", "validation", "test"):
            path = split_dir / f"{name}.jsonl"
            if not path.exists():
                continue
            for record in read_jsonl(path):
                if record.get("content_hash"):
                    membership[str(record["content_hash"])] = name
        for record in records:
            split_counts[membership.get(str(record.get("content_hash", "")), "unassigned")] += 1

    structure_counts = Counter(signatures)
    coarse_structure_counts = Counter(coarse_signatures)
    resource_counts = Counter(resource_signatures)
    report = {
        "format_version": 1,
        "dataset": str(dataset),
        "presets": len(records),
        "unique_parameter_hashes": len(
            {record.get("parameter_hash") for record in records if record.get("parameter_hash")}
        ),
        "unique_structures": len(structure_counts),
        "singleton_structures": sum(count == 1 for count in structure_counts.values()),
        "unique_coarse_structures": len(coarse_structure_counts),
        "singleton_coarse_structures": sum(
            count == 1 for count in coarse_structure_counts.values()
        ),
        "unique_resource_sets": len(resource_counts),
        "singleton_resource_sets": sum(count == 1 for count in resource_counts.values()),
        "split_membership": dict(sorted(split_counts.items())),
        "active_modules": dict(module_counts.most_common()),
        "top_routes": [
            {"source": route[0], "destination": route[1], "count": count}
            for route, count in route_counts.most_common(30)
        ],
        "categories": {
            name: _group_summary(indices, signatures, coarse_signatures, records)
            for name, indices in sorted(category_indices.items())
        },
        "bass_subtypes": {
            name: _group_summary(
                subtype_indices.get(name, []), signatures, coarse_signatures, records
            )
            for name in BASS_SUBTYPES
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if markdown is not None:
        lines = [
            "# Structural audit",
            "",
            f"- Presets: **{report['presets']}**",
            f"- Unique parameter states: **{report['unique_parameter_hashes']}**",
            f"- Unique structures: **{report['unique_structures']}**",
            f"- Singleton structures: **{report['singleton_structures']}**",
            f"- Unique coarse structures: **{report['unique_coarse_structures']}**",
            f"- Singleton coarse structures: **{report['singleton_coarse_structures']}**",
            f"- Unique resource sets: **{report['unique_resource_sets']}**",
            "",
            "## Bass subtypes",
            "",
            "| Subtype | Presets | Exact | Coarse | Coarse singletons |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, summary in report["bass_subtypes"].items():
            lines.append(
                f"| {name} | {summary['presets']} | {summary['unique_structures']} | "
                f"{summary['unique_coarse_structures']} | "
                f"{summary['singleton_coarse_structures']} |"
            )
        lines.extend(
            [
                "",
                "## Categories",
                "",
                "| Category | Presets | Exact | Coarse |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, summary in report["categories"].items():
            lines.append(
                f"| {name} | {summary['presets']} | {summary['unique_structures']} | "
                f"{summary['unique_coarse_structures']} |"
            )
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
