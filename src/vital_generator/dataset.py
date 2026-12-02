from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .describe import describe_preset
from .labels import infer_labels
from .preset import ParsedPreset, PresetError, analyze_structured_state, load_preset


def load_sources(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    collections = document.get("collections", {})
    if not isinstance(collections, dict):
        raise TypeError("sources.json: collections debe ser un objeto")
    return [dict(config, collection=name) for name, config in collections.items()]


def source_for(relative_path: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    matches = [
        source
        for source in sources
        if relative_path.replace("\\", "/").startswith(str(source.get("path_prefix", "")))
    ]
    if not matches:
        return {"collection": "unregistered", "training_allowed": False}
    return max(matches, key=lambda source: len(str(source.get("path_prefix", ""))))


def record_for(preset: ParsedPreset, root: Path, sources: list[dict[str, Any]]) -> dict[str, Any]:
    relative = preset.path.relative_to(root).as_posix()
    document = preset.document
    provenance = source_for(relative, sources)
    analysis = analyze_structured_state(preset)
    labels = infer_labels(
        relative_path=relative,
        preset_name=str(document.get("preset_name", preset.path.stem)),
        preset_style=str(document.get("preset_style", "")),
        comments=str(document.get("comments", "")),
    )
    preset_name = str(document.get("preset_name", preset.path.stem))
    return {
        "relative_path": relative,
        "content_hash": preset.content_hash,
        "parameter_hash": preset.parameter_hash,
        "synth_version": document["synth_version"],
        "preset_name": preset_name,
        "author": document.get("author", ""),
        "comments": document.get("comments", ""),
        "preset_style": document.get("preset_style", ""),
        "provenance": provenance,
        "controls": preset.controls,
        "modulations": preset.modulations,
        "analysis": analysis,
        "labels": labels,
        "description": describe_preset(
            preset_name=preset_name,
            labels=labels,
            controls=preset.controls,
            analysis=analysis,
        ),
    }


def scan(
    root: Path, sources: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen_content: set[str] = set()

    for path in sorted(root.rglob("*.vital")):
        try:
            record = record_for(load_preset(path), root, sources)
        except PresetError as exc:
            errors.append({"path": path.relative_to(root).as_posix(), "error": str(exc)})
            continue
        record["duplicate_content"] = record["content_hash"] in seen_content
        seen_content.add(record["content_hash"])
        records.append(record)
    return records, errors


def write_jsonl(records: Iterable[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(output)
