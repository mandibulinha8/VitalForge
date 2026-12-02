from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .audio import analyze_wav
from .pipeline import build_folder_render_plan, write_render_plan
from .vst_render import render_plan, render_preset

DEFAULT_THRESHOLDS = {
    "quiet_dbfs": -45.0,
    "severe_clipping_fraction": 0.05,
    "noise_flatness": 0.02,
    "noise_high_energy": 0.65,
    "whistle_score": 0.12,
}


def classify_artifacts(
    features: dict[str, float | int], thresholds: dict[str, float] | None = None
) -> list[str]:
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons = []
    if features["silent"]:
        reasons.append("silent")
    if float(features["rms_dbfs"]) < limits["quiet_dbfs"]:
        reasons.append("too_quiet")
    if float(features["clipped_sample_fraction"]) > limits["severe_clipping_fraction"]:
        reasons.append("severe_clipping")
    if (
        float(features["spectral_flatness"]) > limits["noise_flatness"]
        and float(features["high_energy"]) > limits["noise_high_energy"]
    ):
        reasons.append("excessive_noise")
    if float(features["whistle_score"]) > limits["whistle_score"]:
        reasons.append("persistent_high_tone")
    return reasons


def _quality_score(features: dict[str, float | int]) -> float:
    rms = float(np.clip((float(features["rms_dbfs"]) + 35.0) / 25.0, 0.0, 1.0))
    bass = float(features["bass_energy"])
    movement = float(np.clip(float(features["movement"]) / 1.2, 0.0, 1.0))
    clipping = min(float(features["clipped_sample_fraction"]) / 0.05, 1.0)
    noise = min(float(features["spectral_flatness"]) / 0.02, 1.0)
    whistle = min(float(features["whistle_score"]) / 0.12, 1.0)
    return (
        0.35 * rms
        + 0.30 * bass
        + 0.20 * movement
        - 0.25 * clipping
        - 0.15 * noise
        - 0.20 * whistle
    )


def render_and_select(
    candidates_root: Path,
    plugin: Path,
    audio_root: Path,
    novelty_report: Path,
    output: Path,
    *,
    top: int = 8,
    thresholds: dict[str, float] | None = None,
    reuse_audio: bool = False,
) -> dict[str, Any]:
    novelty = json.loads(novelty_report.read_text(encoding="utf-8"))
    novelty_by_path = {
        str(Path(item["path"]).resolve()): item for item in novelty["candidates"]
    }
    diverse_paths = {str(Path(path).resolve()) for path in novelty["selected"]}
    plan = build_folder_render_plan(candidates_root, audio_root)
    plan_path = output.with_name(f"{output.stem}-render-plan.jsonl")
    write_render_plan(plan, plan_path)
    if reuse_audio:
        render_results = []
        for item in plan:
            output_wav = Path(item["output_wav"])
            if output_wav.exists():
                render_results.append(
                    {"preset": str(candidates_root / item["preset"]), "output_wav": str(output_wav)}
                )
            else:
                render_results.append(
                    render_preset(
                        candidates_root / item["preset"],
                        output_wav,
                        plugin,
                        item["events"],
                        sample_rate=int(item.get("sample_rate", 48000)),
                        tail_seconds=float(item.get("tail_seconds", 2.0)),
                    )
                )
    else:
        render_results = render_plan(plan_path, candidates_root, plugin)
    rows = []
    for rendered in render_results:
        preset_path = Path(rendered["preset"]).resolve()
        wav_path = Path(rendered["output_wav"])
        features = analyze_wav(wav_path)
        novelty_item = novelty_by_path.get(str(preset_path))
        novelty_distance = (
            float(novelty_item["source_distance"]["l1_mean"]) if novelty_item else 0.0
        )
        reasons = classify_artifacts(features, thresholds)
        if novelty_item and not novelty_item["eligible"]:
            reasons.extend(novelty_item["rejection_reasons"])
        elif str(preset_path) not in diverse_paths:
            reasons.append("not_selected_for_diversity")
        rows.append(
            {
                "preset": str(preset_path),
                "audio": str(wav_path),
                "eligible": not reasons,
                "rejection_reasons": sorted(set(reasons)),
                "quality_score": _quality_score(features),
                "novelty_distance": novelty_distance,
                "features": features,
            }
        )
    eligible = [row for row in rows if row["eligible"]]
    if eligible:
        novelty_values = np.asarray([row["novelty_distance"] for row in eligible])
        low, high = float(novelty_values.min()), float(novelty_values.max())
        for row in eligible:
            novelty_scaled = (
                (row["novelty_distance"] - low) / (high - low) if high > low else 0.5
            )
            row["selection_score"] = 0.90 * row["quality_score"] + 0.10 * novelty_scaled
    selected = sorted(eligible, key=lambda row: row["selection_score"], reverse=True)[:top]
    report = {
        "format_version": 1,
        "candidates_root": str(candidates_root),
        "plugin": str(plugin),
        "audio_root": str(audio_root),
        "novelty_report": str(novelty_report),
        "thresholds": {**DEFAULT_THRESHOLDS, **(thresholds or {})},
        "analyzed": len(rows),
        "eligible": len(eligible),
        "rejected": len(rows) - len(eligible),
        "selected": [row["preset"] for row in selected],
        "candidates": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
