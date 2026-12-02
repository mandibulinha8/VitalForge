from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .audio import analyze_wav
from .oracle_model import load_oracle_model, predict_row, substitute_blocks
from .pipeline import read_jsonl, write_jsonl
from .vst_render import render_document

SINGLE_CONDITIONS = {
    "oscillators": {"oscillators"},
    "filters": {"filters"},
    "movement": {"movement"},
    "modulation": {"modulation"},
    "effects": {"effects"},
    "resources": {"resources"},
}
CUMULATIVE_CONDITIONS = {
    "cumulative-02-filters": {"oscillators", "filters"},
    "cumulative-03-movement": {"oscillators", "filters", "movement"},
    "cumulative-04-modulation": {"oscillators", "filters", "movement", "modulation"},
    "cumulative-05-effects": {"oscillators", "filters", "movement", "modulation", "effects"},
    "all-generated": {"oscillators", "filters", "movement", "modulation", "effects", "resources"},
}


def _choose_rows(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    ordered = list(rows)
    random.Random(seed).shuffle(ordered)
    return ordered[:count]


def run_oracle_experiment(
    checkpoint: Path,
    validation_path: Path,
    plugin_path: Path,
    output_dir: Path,
    *,
    count: int = 20,
    seed: int = 42,
    sample_rate: int = 48000,
    target_peak_dbfs: float = -1.0,
) -> dict[str, Any]:
    try:
        from pedalboard import load_plugin
    except ImportError as exc:
        raise RuntimeError('rendering requires: pip install -e ".[audio]"') from exc

    rows = _choose_rows(read_jsonl(validation_path), count, seed)
    if len(rows) < count:
        raise ValueError(f"validation has only {len(rows)} rows; {count} required")
    model, layout = load_oracle_model(checkpoint)
    plugin = load_plugin(str(plugin_path), initialization_timeout=30)
    if not plugin.is_instrument:
        raise RuntimeError(f"plugin is not an instrument: {plugin_path}")
    template = bytes(plugin.preset_data)
    events = [
        {"midi_note": 36, "velocity": 100, "start": 0.25, "duration": 2.0},
        {"midi_note": 48, "velocity": 100, "start": 3.0, "duration": 1.0},
        {"midi_note": 36, "velocity": 64, "start": 4.75, "duration": 1.0},
    ]
    conditions = {**SINGLE_CONDITIONS, **CUMULATIVE_CONDITIONS}
    results = []
    total = len(rows) * len(conditions)
    completed = 0
    for row_index, row in enumerate(rows, start=1):
        predictions, resource_index = predict_row(model, layout, row)
        for condition, selected_blocks in conditions.items():
            document = substitute_blocks(
                row, layout, predictions, resource_index, selected_blocks
            )
            document["preset_name"] = f"Oracle {condition} {row_index:02d}"
            preset_path = output_dir / "presets" / condition / f"{row_index:02d}.vital"
            wav_path = output_dir / "audio" / condition / f"{row_index:02d}.wav"
            preset_path.parent.mkdir(parents=True, exist_ok=True)
            preset_path.write_text(
                json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            render = render_document(
                plugin,
                document,
                preset_path,
                wav_path,
                events,
                sample_rate=sample_rate,
                target_peak_dbfs=target_peak_dbfs,
                template_data=template,
            )
            features = analyze_wav(wav_path)
            results.append(
                {
                    "condition": condition,
                    "generated_blocks": sorted(selected_blocks),
                    "sample": row_index,
                    "source_content_hash": row["identity"]["content_hash"],
                    "prompt": row["conditioning"]["description"],
                    "preset": preset_path.as_posix(),
                    "audio": wav_path.as_posix(),
                    "render": render,
                    "features": features,
                }
            )
            completed += 1
            print(f"[{completed}/{total}] {condition} {row_index:02d}", flush=True)
    write_jsonl(results, output_dir / "results.jsonl")
    condition_summary = {}
    for condition in conditions:
        selected = [result for result in results if result["condition"] == condition]
        condition_summary[condition] = {
            "samples": len(selected),
            "silent": sum(int(item["features"]["silent"]) for item in selected),
            "pcm_clipped": sum(
                int(item["features"]["clipped_sample_fraction"] > 0.001) for item in selected
            ),
            "attenuated": sum(int(item["render"]["applied_gain"] < 1.0) for item in selected),
        }
    manifest = {
        "format_version": 1,
        "checkpoint": str(checkpoint),
        "validation": str(validation_path),
        "split": "validation",
        "samples_per_condition": count,
        "seed": seed,
        "sample_rate": sample_rate,
        "target_peak_dbfs": target_peak_dbfs,
        "conditions": condition_summary,
        "total_renders": len(results),
        "clap": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
