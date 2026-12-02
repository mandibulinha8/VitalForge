from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def create_blind_listening_pack(
    audio_root: Path,
    benchmark_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    subtypes: set[str] | None = None,
    mode: str = "standard",
) -> dict[str, object]:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    items = []
    for entry in benchmark["manifest"]:
        if subtypes is not None and entry["subtype"] not in subtypes:
            continue
        preset_path = Path(entry["path"])
        audio_path = audio_root / Path(*preset_path.parts[1:]).with_suffix(".wav")
        identity = hashlib.sha256(f"{seed}:{audio_path}".encode()).hexdigest()
        items.append((identity, entry, audio_path))
    items.sort(key=lambda item: item[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet = ["# Blind listening evaluation", ""]
    if mode == "strategy":
        sheet.extend(
            [
                f"Prompt: **{benchmark['prompt']}**",
                "",
                (
                    "Score quality, prompt match and originality from 1–5. Do not open "
                    "`answer-key.json` until scoring is complete."
                ),
                "",
                "| ID | Audio | Quality | Prompt match | Originality | Artifacts / notes |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
    else:
        sheet.extend(
            [
                "Vital version: `TODO` | Date: `TODO` | Listener: `TODO`",
                "",
                "Score 1–5. Do not open `answer-key.json` until scoring is complete.",
                "",
                "| ID | Audio | Bass | Quality | Prompt match | Predicted subtype | Notes |",
                "|---|---|---:|---:|---:|---|---|",
            ]
        )
    answers = []
    blind_audio = output_dir / "audio"
    blind_audio.mkdir(parents=True, exist_ok=True)
    for index, (_, entry, audio_path) in enumerate(items, start=1):
        sample_id = f"S{index:03d}"
        blind_path = blind_audio / f"{sample_id}.wav"
        shutil.copy2(audio_path, blind_path)
        if mode == "strategy":
            sheet.append(
                f"| {sample_id} | [WAV]({blind_path.resolve().as_posix()}) |  |  |  |  |"
            )
        else:
            sheet.append(
                f"| {sample_id} | [WAV]({blind_path.resolve().as_posix()}) |  |  |  |  |  |"
            )
        answers.append(
            {
                "id": sample_id,
                "audio": str(blind_path),
                "source_audio": str(audio_path),
                "subtype": entry["subtype"],
                "prompt": entry["prompt"],
                "seed": entry["seed"],
                **({"method": entry["method"]} if "method" in entry else {}),
            }
        )
    (output_dir / "LISTENING.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    (output_dir / "answer-key.json").write_text(
        json.dumps(answers, indent=2) + "\n", encoding="utf-8"
    )
    return {"samples": len(answers), "sheet": str(output_dir / "LISTENING.md")}


def _correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _read_scores(sheet: Path) -> dict[str, dict[str, object]]:
    scores: dict[str, dict[str, object]] = {}
    for line in sheet.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or not cells[0].startswith("S") or not cells[0][1:].isdigit():
            continue
        if len(cells) != 7:
            raise ValueError(f"Invalid listening row: {line}")
        try:
            numeric = [float(cells[index]) for index in (2, 3, 4)]
        except ValueError as exc:
            raise ValueError(f"Missing score in {cells[0]}") from exc
        if any(value < 0 or value > 5 for value in numeric):
            raise ValueError(f"Score outside 0-5 in {cells[0]}")
        scores[cells[0]] = {
            "bass": numeric[0],
            "quality": numeric[1],
            "prompt_match": numeric[2],
            "predicted_subtype": cells[5].lower(),
            "notes": cells[6],
        }
    return scores


def summarize_listening(
    sheet: Path, answer_key: Path, clap_report: Path, output: Path
) -> dict[str, object]:
    scores = _read_scores(sheet)
    answers = json.loads(answer_key.read_text(encoding="utf-8"))
    clap = json.loads(clap_report.read_text(encoding="utf-8"))
    clap_by_key = {
        (row["subtype"], int(Path(row["path"]).parent.name.removeprefix("seed-"))): row
        for row in clap["rows"]
    }
    if set(scores) != {answer["id"] for answer in answers}:
        raise ValueError("Listening sheet and answer key contain different sample IDs")

    rows = []
    for answer in answers:
        score = scores[answer["id"]]
        clap_row = clap_by_key[(answer["subtype"], answer["seed"])]
        human_prediction = score["predicted_subtype"]
        rows.append(
            {
                **answer,
                **score,
                "audible": score["bass"] > 0,
                "human_subtype_correct": human_prediction == answer["subtype"],
                "clap_predicted_subtype": clap_row["predicted_subtype"],
                "clap_subtype_correct": clap_row["predicted_subtype"] == answer["subtype"],
                "clap_score": clap_row["score"],
                "clap_margin": clap_row["margin"],
            }
        )

    audible = [row for row in rows if row["audible"]]
    per_subtype = {}
    for subtype in sorted({row["subtype"] for row in rows}):
        selected = [row for row in rows if row["subtype"] == subtype]
        per_subtype[subtype] = {
            "samples": len(selected),
            "audible": sum(row["audible"] for row in selected),
            "mean_bass": float(np.mean([row["bass"] for row in selected])),
            "mean_quality": float(np.mean([row["quality"] for row in selected])),
            "mean_prompt_match": float(np.mean([row["prompt_match"] for row in selected])),
            "human_subtype_accuracy": float(
                np.mean([row["human_subtype_correct"] for row in selected])
            ),
            "clap_subtype_accuracy": float(
                np.mean([row["clap_subtype_correct"] for row in selected])
            ),
        }

    report: dict[str, object] = {
        "samples": len(rows),
        "audible": len(audible),
        "silent": len(rows) - len(audible),
        "mean_bass": float(np.mean([row["bass"] for row in rows])),
        "mean_quality": float(np.mean([row["quality"] for row in rows])),
        "mean_prompt_match": float(np.mean([row["prompt_match"] for row in rows])),
        "human_subtype_accuracy": float(np.mean([row["human_subtype_correct"] for row in rows])),
        "human_subtype_accuracy_audible": float(
            np.mean([row["human_subtype_correct"] for row in audible])
        ),
        "clap_subtype_accuracy": float(np.mean([row["clap_subtype_correct"] for row in rows])),
        "human_clap_prediction_agreement": float(
            np.mean(
                [
                    row["predicted_subtype"] == row["clap_predicted_subtype"]
                    for row in rows
                ]
            )
        ),
        "clap_score_prompt_match_correlation": _correlation(
            [row["clap_score"] for row in rows], [row["prompt_match"] for row in rows]
        ),
        "clap_margin_prompt_match_correlation": _correlation(
            [row["clap_margin"] for row in rows], [row["prompt_match"] for row in rows]
        ),
        "per_subtype": per_subtype,
        "rows": rows,
    }
    methods = sorted({str(row["method"]) for row in rows if "method" in row})
    if methods:
        report["per_method"] = {
            method: {
                "samples": len(selected),
                "mean_bass": float(np.mean([row["bass"] for row in selected])),
                "mean_quality": float(np.mean([row["quality"] for row in selected])),
                "mean_prompt_match": float(
                    np.mean([row["prompt_match"] for row in selected])
                ),
            }
            for method in methods
            if (selected := [row for row in rows if row.get("method") == method])
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
