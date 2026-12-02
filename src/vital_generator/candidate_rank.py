from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _bounded(value: float, low: float, high: float) -> float:
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _acoustic_score(features: dict[str, float], subtype: str) -> float:
    movement = _bounded(features["movement"], 0.15, 1.2)
    bandwidth = _bounded(features["spectral_bandwidth_hz"], 80.0, 3000.0)
    sub = _bounded(features["sub_energy"], 0.05, 0.8)
    bass = _bounded(features["bass_energy"], 0.15, 0.9)
    width = _bounded(features["stereo_width"], 0.02, 0.8)
    dynamic = _bounded(features["dynamic_range_db"], 6.0, 45.0)
    audible = _bounded(features["rms_dbfs"], -35.0, -10.0)
    subtype_scores = {
        "sub": 0.50 * sub + 0.25 * bass + 0.15 * audible + 0.10 * (1.0 - movement),
        "reese": 0.30 * bass + 0.25 * width + 0.25 * movement + 0.20 * bandwidth,
        "neuro": 0.25 * bass + 0.30 * movement + 0.30 * bandwidth + 0.15 * dynamic,
        "growl": 0.25 * bass + 0.35 * movement + 0.30 * bandwidth + 0.10 * dynamic,
        "wobble": 0.25 * bass + 0.45 * movement + 0.20 * dynamic + 0.10 * width,
        "foghorn": 0.40 * sub + 0.25 * bass + 0.20 * dynamic + 0.15 * audible,
    }
    return subtype_scores.get(subtype, 0.4 * bass + 0.3 * audible + 0.3 * movement)


def score_candidate(
    features: dict[str, float], subtype: str, semantic_percentile: float
) -> dict[str, Any]:
    reasons = []
    if features["silent"]:
        reasons.append("silent")
    if features["rms_dbfs"] < -45.0:
        reasons.append("too_quiet")
    clipping = float(features["clipped_sample_fraction"])
    if clipping > 0.50:
        reasons.append("severe_clipping")
    if features["spectral_flatness"] > 0.02 and features["high_energy"] > 0.75:
        reasons.append("excessive_noise")
    if subtype == "neuro" and features["spectral_bandwidth_hz"] < 1500.0:
        reasons.append("insufficient_neuro_complexity")
    acoustic = _acoustic_score(features, subtype)
    clipping_penalty = min(clipping / 0.25, 1.0) * 0.30
    noise_penalty = min(float(features["spectral_flatness"]) / 0.05, 1.0) * 0.15
    score = (
        0.90 * acoustic
        + 0.10 * semantic_percentile
        - clipping_penalty
        - noise_penalty
    )
    return {
        "eligible": not reasons,
        "rejection_reasons": reasons,
        "acoustic_score": acoustic,
        "semantic_percentile": semantic_percentile,
        "clipping_penalty": clipping_penalty,
        "noise_penalty": noise_penalty,
        "score": score,
    }


def _diversity_vector(row: dict[str, Any]) -> np.ndarray:
    features = row["features"]
    return np.asarray(
        [
            _bounded(features["movement"], 0.0, 1.5),
            _bounded(features["spectral_bandwidth_hz"], 0.0, 4000.0),
            _bounded(features["spectral_centroid_hz"], 20.0, 4000.0),
            features["sub_energy"],
            features["bass_energy"],
            _bounded(features["stereo_width"], 0.0, 1.0),
            _bounded(features["dynamic_range_db"], 0.0, 60.0),
        ]
    )


def _select_diverse(candidates: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if not candidates or count <= 0:
        return []
    remaining = list(candidates)
    selected = [remaining.pop(0)]
    while remaining and len(selected) < count:
        def adjusted(row: dict[str, Any]) -> float:
            vector = _diversity_vector(row)
            distance = min(
                float(np.linalg.norm(vector - _diversity_vector(other))) for other in selected
            )
            return float(row["score"]) + 0.08 * distance

        choice = max(remaining, key=adjusted)
        remaining.remove(choice)
        selected.append(choice)
    return selected


def rank_candidates(
    benchmark_path: Path,
    audio_report_path: Path,
    clap_report_path: Path,
    output: Path,
    *,
    top: int = 3,
) -> dict[str, Any]:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    audio = json.loads(audio_report_path.read_text(encoding="utf-8"))
    clap = json.loads(clap_report_path.read_text(encoding="utf-8"))
    audio_by_key = {}
    for item in audio["results"]:
        path = Path(item["path"])
        audio_by_key[(path.parts[-3], int(path.parts[-2].removeprefix("seed-")))] = item
    clap_by_key = {
        (row["subtype"], int(Path(row["path"]).parent.name.removeprefix("seed-"))): row
        for row in clap["rows"]
    }
    semantic_by_subtype: dict[str, list[float]] = {}
    for row in clap["rows"]:
        semantic_by_subtype.setdefault(row["subtype"], []).append(float(row["score"]))

    rows = []
    for item in benchmark["manifest"]:
        key = (item["subtype"], int(item["seed"]))
        audio_item = audio_by_key[key]
        clap_item = clap_by_key[key]
        values = sorted(semantic_by_subtype[item["subtype"]])
        rank = values.index(float(clap_item["score"]))
        percentile = rank / max(len(values) - 1, 1)
        scored = score_candidate(audio_item["features"], item["subtype"], percentile)
        rows.append(
            {
                **item,
                "audio": audio_item["path"],
                "clap_predicted_subtype": clap_item["predicted_subtype"],
                "clap_score": clap_item["score"],
                **scored,
                "features": audio_item["features"],
            }
        )

    selected = []
    for subtype in benchmark["prompts"]:
        candidates = sorted(
            (row for row in rows if row["subtype"] == subtype and row["eligible"]),
            key=lambda row: row["score"],
            reverse=True,
        )
        selected.extend(_select_diverse(candidates, top))
    report = {
        "format_version": 1,
        "prompts": benchmark["prompts"],
        "generated": len(rows),
        "eligible": sum(row["eligible"] for row in rows),
        "rejected": sum(not row["eligible"] for row in rows),
        "top_per_subtype": top,
        "selected": selected,
        "manifest": selected,
        "candidates": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
