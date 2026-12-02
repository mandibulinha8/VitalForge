from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .audio import AudioError, analyze_wav
from .dataset import write_jsonl


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_render_plan(records: list[dict[str, Any]], audio_root: Path) -> list[dict[str, Any]]:
    plan = []
    for record in records:
        relative = Path(record["relative_path"])
        plan.append(
            {
                "preset": record["relative_path"],
                "output_wav": (audio_root / relative.with_suffix(".wav")).as_posix(),
                "sample_rate": 48000,
                "tail_seconds": 2.0,
                "events": [
                    {"midi_note": 36, "velocity": 100, "start": 0.25, "duration": 2.0},
                    {"midi_note": 48, "velocity": 100, "start": 3.0, "duration": 1.0},
                    {"midi_note": 36, "velocity": 64, "start": 4.75, "duration": 1.0},
                ],
            }
        )
    return plan


def enrich_audio(
    records: list[dict[str, Any]], audio_root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    errors = []
    for record in records:
        wav_path = audio_root / Path(record["relative_path"]).with_suffix(".wav")
        if not wav_path.exists():
            record["audio_features"] = None
            continue
        try:
            record["audio_features"] = analyze_wav(wav_path)
        except AudioError as exc:
            record["audio_features"] = None
            errors.append({"path": wav_path.as_posix(), "error": str(exc)})
    return records, errors


def write_render_plan(plan: list[dict[str, Any]], output: Path) -> None:
    write_jsonl(plan, output)


def build_folder_render_plan(root: Path, audio_root: Path) -> list[dict[str, Any]]:
    records = [
        {"relative_path": path.relative_to(root).as_posix()}
        for path in sorted(root.rglob("*.vital"))
    ]
    return build_render_plan(records, audio_root)
