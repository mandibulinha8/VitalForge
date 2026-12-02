from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .pipeline import read_jsonl


def _resource_hash(resource: dict[str, Any]) -> str:
    payload = json.dumps(resource, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _add_resource(
    groups: dict[str, dict[str, Any]],
    resource: dict[str, Any],
    record: dict[str, Any],
    slot: int,
) -> str:
    key = _resource_hash(resource)
    entry = groups.setdefault(
        key,
        {
            "id": key,
            "relative_path": record["relative_path"],
            "slot": slot,
            "name": str(resource.get("name", "")),
            "embedding_sum": np.zeros(len(record["text_embedding"]), dtype=np.float64),
            "occurrences": 0,
            "tags": set(),
        },
    )
    entry["embedding_sum"] += np.asarray(record["text_embedding"], dtype=np.float64)
    entry["occurrences"] += 1
    entry["tags"].update(record.get("labels", {}).get("tags", []))
    return key


def _finalize(groups: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for entry in groups.values():
        embedding = entry.pop("embedding_sum") / entry["occurrences"]
        norm = np.linalg.norm(embedding)
        entry["embedding"] = (embedding / norm if norm else embedding).astype(float).tolist()
        entry["tags"] = sorted(entry["tags"])
        result.append(entry)
    return sorted(result, key=lambda item: item["id"])


def build_resource_catalog(dataset: Path, preset_root: Path, output: Path) -> dict[str, int]:
    records = read_jsonl(dataset)
    wavetables: dict[str, dict[str, Any]] = {}
    lfos: dict[str, dict[str, Any]] = {}
    skipped = 0
    embedding_source = ""
    source_presets = 0
    examples: list[dict[str, Any]] = []
    for record in records:
        if record.get("labels", {}).get("category") != "bass" or not record.get("text_embedding"):
            continue
        embedding_source = str(record.get("embedding_source", ""))
        path = preset_root / record["relative_path"]
        if not path.exists():
            skipped += 1
            continue
        source_presets += 1
        settings = json.loads(path.read_text(encoding="utf-8-sig")).get("settings", {})
        wavetable_ids = []
        for slot, resource in enumerate(settings.get("wavetables", [])):
            if isinstance(resource, dict):
                wavetable_ids.append(_add_resource(wavetables, resource, record, slot))
        lfo_ids = []
        for slot, resource in enumerate(settings.get("lfos", [])):
            if isinstance(resource, dict):
                lfo_ids.append(_add_resource(lfos, resource, record, slot))
        examples.append(
            {
                "content_hash": record.get("content_hash", ""),
                "embedding": record["text_embedding"],
                "tags": record.get("labels", {}).get("tags", []),
                "wavetable_ids": wavetable_ids,
                "lfo_ids": lfo_ids,
            }
        )
    catalog = {
        "format_version": 2,
        "embedding_source": embedding_source,
        "source_presets": source_presets,
        "wavetables": _finalize(wavetables),
        "lfos": _finalize(lfos),
        "examples": examples,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(catalog, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "source_presets": source_presets,
        "unique_wavetables": len(catalog["wavetables"]),
        "unique_lfos": len(catalog["lfos"]),
        "skipped": skipped,
    }


def select_resource_entries(
    entries: list[dict[str, Any]], embedding: list[float], *, count: int, seed: int | None
) -> list[dict[str, Any]]:
    if not entries:
        raise ValueError("resource catalog is empty")
    matrix = np.asarray([entry["embedding"] for entry in entries], dtype=np.float32)
    query = np.asarray(embedding, dtype=np.float32)
    scores = matrix @ query
    pool_size = min(len(entries), max(24, count * 4))
    pool = np.argsort(scores)[-pool_size:]
    shifted = scores[pool] - scores[pool].max()
    probabilities = np.exp(shifted / 0.08)
    probabilities /= probabilities.sum()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool, size=count, replace=count > pool_size, p=probabilities)
    return [entries[int(index)] for index in chosen]


def _load_resource(entry: dict[str, Any], preset_root: Path, collection: str) -> dict[str, Any]:
    document = json.loads(
        (preset_root / entry["relative_path"]).read_text(encoding="utf-8-sig")
    )
    return document["settings"][collection][int(entry["slot"])]


def apply_structural_resources(
    document: dict[str, Any],
    wavetable_sources: list[dict[str, Any]],
    lfo_sources: list[dict[str, Any]],
    preset_root: Path,
) -> None:
    settings = document["settings"]
    for slot, entry in enumerate(wavetable_sources[:3]):
        settings["wavetables"][slot] = json.loads(
            json.dumps(_load_resource(entry, preset_root, "wavetables"))
        )
    if lfo_sources:
        settings["lfos"] = [
            json.loads(json.dumps(_load_resource(entry, preset_root, "lfos")))
            for entry in lfo_sources[:8]
        ]
