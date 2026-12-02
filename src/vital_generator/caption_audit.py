from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from .ml_features import BASS_SUBTYPES
from .pipeline import read_jsonl


def select_caption_audit(
    records: list[dict[str, Any]], *, per_subtype: int = 3, seed: int = 42
) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(seed)
    selected = []
    used = set()
    for subtype in BASS_SUBTYPES:
        candidates = [
            record
            for record in records
            if subtype in record.get("labels", {}).get("tags", [])
            and record.get("description")
            and record.get("content_hash") not in used
        ]
        rng.shuffle(candidates)
        chosen = candidates[:per_subtype]
        if len(chosen) < per_subtype:
            raise ValueError(f"Not enough captioned {subtype} presets")
        selected.extend((subtype, record) for record in chosen)
        used.update(record["content_hash"] for record in chosen)
    rng.shuffle(selected)
    return selected


def prepare_caption_audit(
    dataset: Path,
    preset_root: Path,
    output_dir: Path,
    audio_root: Path,
    *,
    per_subtype: int = 3,
    seed: int = 42,
) -> dict[str, object]:
    selected = select_caption_audit(
        read_jsonl(dataset), per_subtype=per_subtype, seed=seed
    )
    preset_dir = output_dir / "presets"
    preset_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        "# Caption audit",
        "",
        (
            "Listen without opening `answer-key.json`. Mark each caption as `correct`, "
            "`partial`, or `incorrect`."
        ),
        "",
        "| ID | Audio | Caption | Verdict | Heard subtype | Notes |",
        "|---|---|---|---|---|---|",
    ]
    answers = []
    for index, (subtype, record) in enumerate(selected, start=1):
        sample_id = f"S{index:03d}"
        preset_path = preset_dir / f"{sample_id}.vital"
        shutil.copy2(preset_root / record["relative_path"], preset_path)
        audio_path = audio_root / f"{sample_id}.wav"
        caption = str(record["description"]).replace("|", "\\|")
        rows.append(
            f"| {sample_id} | [WAV]({audio_path.resolve().as_posix()}) | {caption} |  |  |  |"
        )
        answers.append(
            {
                "id": sample_id,
                "preset_name": record["preset_name"],
                "relative_path": record["relative_path"],
                "expected_subtype": subtype,
                "caption": record["description"],
                "description_source": record.get("description_source"),
                "content_hash": record["content_hash"],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet = output_dir / "AUDIT.md"
    sheet.write_text("\n".join(rows) + "\n", encoding="utf-8")
    (output_dir / "answer-key.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"samples": len(answers), "sheet": str(sheet), "preset_dir": str(preset_dir)}
