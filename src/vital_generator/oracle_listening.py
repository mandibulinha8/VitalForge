from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

from .pipeline import read_jsonl


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _originals(corpus_dir: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for split in ("train", "validation", "test"):
        path = corpus_dir / f"{split}.jsonl"
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            result[str(row["identity"]["content_hash"])] = row
    return result


def prepare_oracle_listening(
    results_path: Path,
    corpus_dir: Path,
    output_dir: Path,
    *,
    seed: int = 2027,
    batch_size: int = 20,
) -> dict[str, Any]:
    generated = read_jsonl(results_path)
    originals = _originals(corpus_dir)
    source_prompts = {}
    clips = []
    for row in generated:
        source_hash = str(row["source_content_hash"])
        source_prompts[source_hash] = row["prompt"]
        clips.append(
            {
                "condition": row["condition"],
                "source_content_hash": source_hash,
                "prompt": row["prompt"],
                "source_audio": row["audio"],
                "features": row["features"],
                "render": row["render"],
            }
        )
    for source_hash, prompt in source_prompts.items():
        if source_hash not in originals:
            raise ValueError(f"original audio not found for {source_hash}")
        row = originals[source_hash]
        clips.append(
            {
                "condition": "original",
                "source_content_hash": source_hash,
                "prompt": prompt,
                "source_audio": row["audio"]["path"],
                "features": row["audio"]["features"],
                "render": row["audio"]["render"],
            }
        )
    random.Random(seed).shuffle(clips)
    answer_key = []
    for index, clip in enumerate(clips, start=1):
        clip_id = f"clip-{index:03d}"
        destination = output_dir / "audio" / f"{clip_id}.wav"
        _link_or_copy(Path(clip["source_audio"]), destination)
        answer_key.append(
            {
                "id": clip_id,
                "condition": clip["condition"],
                "source_content_hash": clip["source_content_hash"],
                "prompt": clip["prompt"],
                "audio": destination.as_posix(),
                "features": clip["features"],
                "render": clip["render"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "answer-key.json").write_text(
        json.dumps(answer_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    batches = []
    for batch_index, start in enumerate(range(0, len(answer_key), batch_size), start=1):
        batch = answer_key[start : start + batch_size]
        path = output_dir / f"LISTENING-{batch_index:02d}.md"
        lines = [
            f"# Oracle listening — batch {batch_index:02d}",
            "",
            "Listen at a fixed monitoring level. Score the sound itself, not loudness.",
            "Use integers from 0 to 10. Mark artifacts with `x`; leave them blank otherwise.",
            "Do not open `answer-key.json` before finishing every batch.",
            "",
            "| ID | Prompt | Audio | Quality | Prompt match | Silence | Severe clipping | Noise/whistle | Notes |",
            "|---|---|---|---:|---:|:---:|:---:|:---:|---|",
        ]
        for item in batch:
            relative_audio = f"audio/{item['id']}.wav"
            prompt = str(item["prompt"]).replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {item['id']} | {prompt} | [listen]({relative_audio}) |  |  |  |  |  |  |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        batches.append(path.name)

    conditions = sorted({item["condition"] for item in answer_key})
    automatic = {}
    for condition in conditions:
        rows = [item for item in answer_key if item["condition"] == condition]
        automatic[condition] = {
            "samples": len(rows),
            "silent": sum(int(item["features"]["silent"]) for item in rows),
            "pcm_clipped": sum(
                int(item["features"]["clipped_sample_fraction"] > 0.001) for item in rows
            ),
            "pre_gain_peak_over_1": sum(
                int(float(item["render"].get("peak_before_pcm_clip", 0.0)) > 1.0)
                for item in rows
            ),
        }
    report = {
        "format_version": 1,
        "results": str(results_path),
        "corpus": str(corpus_dir),
        "seed": seed,
        "blind": True,
        "clips": len(answer_key),
        "samples_per_condition": {
            condition: sum(item["condition"] == condition for item in answer_key)
            for condition in conditions
        },
        "batches": batches,
        "criteria": {
            "quality_mean_min": 6.5,
            "prompt_match_mean_min": 6.5,
            "artifact_fraction_max": 0.10,
            "silence_fraction_max": 0.0,
            "severe_clipping_fraction_max": 0.05,
            "noise_fraction_max": 0.10,
        },
        "automatic_screening": automatic,
        "clap": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def score_oracle_listening(pack_dir: Path, output: Path) -> dict[str, Any]:
    answer_key = {
        item["id"]: item
        for item in json.loads((pack_dir / "answer-key.json").read_text(encoding="utf-8"))
    }
    scores = []
    for path in sorted(pack_dir.glob("LISTENING-*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("| clip-"):
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) != 9:
                raise ValueError(f"invalid score row in {path.name}: {line}")
            clip_id = cells[0]
            if not cells[3] or not cells[4]:
                continue
            quality, prompt_match = int(cells[3]), int(cells[4])
            if not 0 <= quality <= 10 or not 0 <= prompt_match <= 10:
                raise ValueError(f"scores must be 0..10 for {clip_id}")
            key = answer_key[clip_id]
            scores.append(
                {
                    "id": clip_id,
                    "condition": key["condition"],
                    "quality": quality,
                    "prompt_match": prompt_match,
                    "silence": bool(cells[5]),
                    "severe_clipping": bool(cells[6]),
                    "noise": bool(cells[7]),
                    "notes": cells[8],
                }
            )
    conditions = sorted({item["condition"] for item in answer_key.values()})
    summaries = {}
    for condition in conditions:
        rows = [item for item in scores if item["condition"] == condition]
        if not rows:
            summaries[condition] = {"scored": 0, "passed": False}
            continue
        count = len(rows)
        quality = sum(item["quality"] for item in rows) / count
        prompt_match = sum(item["prompt_match"] for item in rows) / count
        silence = sum(item["silence"] for item in rows) / count
        clipping = sum(item["severe_clipping"] for item in rows) / count
        noise = sum(item["noise"] for item in rows) / count
        artifacts = sum(
            item["silence"] or item["severe_clipping"] or item["noise"] for item in rows
        ) / count
        summaries[condition] = {
            "scored": count,
            "quality_mean": quality,
            "prompt_match_mean": prompt_match,
            "artifact_fraction": artifacts,
            "silence_fraction": silence,
            "severe_clipping_fraction": clipping,
            "noise_fraction": noise,
            "passed": count >= 20
            and quality >= 6.5
            and prompt_match >= 6.5
            and artifacts <= 0.10
            and silence == 0.0
            and clipping <= 0.05
            and noise <= 0.10,
        }
    report = {
        "format_version": 1,
        "scored": len(scores),
        "required": len(answer_key),
        "complete": len(scores) == len(answer_key),
        "conditions": summaries,
        "scores": scores,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
