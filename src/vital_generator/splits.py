from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .ml_features import BASS_SUBTYPES
from .pipeline import read_jsonl, write_jsonl


def family_name(record: dict[str, Any]) -> str:
    text = unicodedata.normalize("NFKD", str(record.get("preset_name", ""))).casefold()
    text = "".join(character for character in text if not unicodedata.combining(character))
    tokens = re.findall(r"[a-z0-9]+", text)
    generic = {"bass", "bs", "ba", "dnb", "sound", "preset", "patch"}
    tokens = [token for token in tokens if token not in generic]
    while tokens and (tokens[-1].isdigit() or re.fullmatch(r"v\d+", tokens[-1])):
        tokens.pop()
    return "-".join(tokens) or hashlib.sha256(text.encode()).hexdigest()[:16]


def _group_records(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    seen: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        keys = (
            ("family", family_name(record)),
            ("content", str(record.get("content_hash", ""))),
            ("parameters", str(record.get("parameter_hash", ""))),
        )
        for key in keys:
            if not key[1]:
                continue
            if key in seen:
                union(index, seen[key])
            else:
                seen[key] = index
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[find(index)].append(record)
    return list(grouped.values())


def _group_tags(group: list[dict[str, Any]]) -> set[str]:
    return {
        tag
        for record in group
        for tag in record.get("labels", {}).get("tags", [])
        if tag in BASS_SUBTYPES
    }


def _group_tag_counts(group: list[dict[str, Any]]) -> Counter[str]:
    return Counter(
        tag
        for record in group
        for tag in set(record.get("labels", {}).get("tags", []))
        if tag in BASS_SUBTYPES
    )


def create_split(
    dataset: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, Any]:
    if len(ratios) != 3 or any(value <= 0 for value in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("split ratios must be three positive values summing to one")
    records = [
        record
        for record in read_jsonl(dataset)
        if record.get("labels", {}).get("category") == "bass"
        and str(record.get("description_source", "")).startswith("local_llm:sonic-v2:")
    ]
    groups = _group_records(records)
    totals = Counter(tag for record in records for tag in _group_tags([record]))
    names = ("train", "validation", "test")
    target_sizes = dict(zip(names, (len(records) * ratio for ratio in ratios)))
    target_tags = {
        name: {tag: totals[tag] * ratio for tag in BASS_SUBTYPES}
        for name, ratio in zip(names, ratios)
    }
    assigned: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    tag_counts: dict[str, Counter[str]] = {name: Counter() for name in names}

    def order_key(group: list[dict[str, Any]]) -> tuple[float, str]:
        rarity = sum(1.0 / max(totals[tag], 1) for tag in _group_tags(group))
        identity = "|".join(sorted(str(item.get("content_hash", "")) for item in group))
        tie = hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()
        return (-rarity, tie)

    for group in sorted(groups, key=order_key):
        group_tag_counts = _group_tag_counts(group)
        scores = {}
        for name in names:
            size_deficit = max(target_sizes[name] - len(assigned[name]), 0.0) / max(
                target_sizes[name], 1.0
            )
            tag_deficit = sum(
                group_tag_counts[tag]
                * max(target_tags[name][tag] - tag_counts[name][tag], 0.0)
                / max(target_tags[name][tag], 1.0)
                for tag in BASS_SUBTYPES
            )
            overflow = max(
                len(assigned[name]) + len(group) - target_sizes[name], 0.0
            ) / max(target_sizes[name], 1.0)
            scores[name] = size_deficit + 2.0 * tag_deficit - 10.0 * overflow
        destination = max(names, key=lambda name: (scores[name], -names.index(name)))
        assigned[destination].extend(group)
        tag_counts[destination].update(group_tag_counts)

    output_dir.mkdir(parents=True, exist_ok=True)
    group_sets = {}
    split_details = {}
    for name in names:
        rows = sorted(assigned[name], key=lambda item: item["relative_path"])
        write_jsonl(rows, output_dir / f"{name}.jsonl")
        group_sets[name] = {family_name(record) for record in rows}
        split_details[name] = {
            "rows": len(rows),
            "families": len(group_sets[name]),
            "subtypes": dict(sorted(tag_counts[name].items())),
        }
    intersections = {
        f"{left}_{right}": len(group_sets[left] & group_sets[right])
        for index, left in enumerate(names)
        for right in names[index + 1 :]
    }
    hash_intersections = {}
    for field in ("content_hash", "parameter_hash"):
        split_hashes = {
            name: {str(record.get(field, "")) for record in assigned[name] if record.get(field)}
            for name in names
        }
        hash_intersections[field] = {
            f"{left}_{right}": len(split_hashes[left] & split_hashes[right])
            for index, left in enumerate(names)
            for right in names[index + 1 :]
        }
    manifest = {
        "format_version": 1,
        "source": str(dataset),
        "seed": seed,
        "ratios": dict(zip(names, ratios)),
        "grouping": ["normalized preset family", "content_hash", "parameter_hash"],
        "limitation": "Source pack identity is unavailable because all files are flat PresetShare exports.",
        "rows": len(records),
        "groups": len(groups),
        "splits": split_details,
        "family_intersections": intersections,
        "hash_intersections": hash_intersections,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
