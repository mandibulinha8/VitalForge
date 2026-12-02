from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .audio import analyze_wav
from .pipeline import read_jsonl, write_jsonl
from .vst_render import render_document

SPLIT_NAMES = ("train", "validation", "test")
FIXED_EVENTS = [
    {"midi_note": 36, "velocity": 100, "start": 0.25, "duration": 2.0},
    {"midi_note": 48, "velocity": 100, "start": 3.0, "duration": 1.0},
    {"midi_note": 36, "velocity": 64, "start": 4.75, "duration": 1.0},
]


def _corpus_row(
    record: dict[str, Any], wav_path: Path, render: dict[str, Any], features: dict[str, Any]
) -> dict[str, Any]:
    identity = record["identity"]
    return {
        "format_version": 1,
        "identity": identity,
        "conditioning": record["conditioning"],
        "hierarchy_ref": {
            "split": identity["split"],
            "content_hash": identity["content_hash"],
        },
        "audio": {
            "path": wav_path.as_posix(),
            "midi_events": FIXED_EVENTS,
            "render": render,
            "features": features,
        },
    }


def build_audio_corpus(
    hierarchical_dir: Path,
    preset_root: Path,
    plugin_path: Path,
    audio_root: Path,
    output_dir: Path,
    *,
    reuse_audio: bool = False,
    sample_rate: int = 48000,
    target_peak_dbfs: float = -1.0,
) -> dict[str, Any]:
    try:
        from pedalboard import load_plugin
    except ImportError as exc:
        raise RuntimeError('rendering requires: pip install -e ".[audio]"') from exc

    plugin = load_plugin(str(plugin_path), initialization_timeout=30)
    if not plugin.is_instrument:
        raise RuntimeError(f"plugin is not an instrument: {plugin_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    template_data = bytes(plugin.preset_data)
    counts: dict[str, int] = {}
    errors: list[dict[str, str]] = []
    summary = {
        "analyzed": 0,
        "silent": 0,
        "pcm_clipped": 0,
        "pre_gain_peak_over_1": 0,
        "attenuated": 0,
    }
    total = sum(len(read_jsonl(hierarchical_dir / f"{name}.jsonl")) for name in SPLIT_NAMES)
    completed = 0
    for split in SPLIT_NAMES:
        records = read_jsonl(hierarchical_dir / f"{split}.jsonl")
        existing_path = output_dir / f"{split}.jsonl"
        existing = {
            str(row["identity"]["content_hash"]): row
            for row in read_jsonl(existing_path)
        } if existing_path.is_file() else {}
        rows = []
        for record in records:
            identity = record["identity"]
            relative = Path(str(identity["relative_path"]))
            preset_path = preset_root / relative
            wav_path = audio_root / split / relative.with_suffix(".wav")
            try:
                if reuse_audio and wav_path.is_file():
                    previous = existing.get(str(identity["content_hash"]), {})
                    render = dict(previous.get("audio", {}).get("render", {}))
                    render["reused"] = True
                else:
                    document = json.loads(preset_path.read_text(encoding="utf-8-sig"))
                    render = render_document(
                        plugin,
                        document,
                        preset_path,
                        wav_path,
                        FIXED_EVENTS,
                        sample_rate=sample_rate,
                        target_peak_dbfs=target_peak_dbfs,
                        template_data=template_data,
                    )
                features = analyze_wav(wav_path)
                rows.append(_corpus_row(record, wav_path, render, features))
                summary["analyzed"] += 1
                summary["silent"] += int(features["silent"])
                summary["pcm_clipped"] += int(features["clipped_sample_fraction"] > 0.001)
                summary["pre_gain_peak_over_1"] += int(
                    float(render.get("peak_before_pcm_clip", 0.0)) > 1.0
                )
                summary["attenuated"] += int(float(render.get("applied_gain", 1.0)) < 1.0)
            except (OSError, UnicodeError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
                errors.append({"split": split, "path": relative.as_posix(), "error": str(exc)})
            completed += 1
            print(f"[{completed}/{total}] {split}", flush=True)
        write_jsonl(rows, output_dir / f"{split}.jsonl")
        counts[split] = len(rows)

    report = {
        "format_version": 1,
        "hierarchical_dir": str(hierarchical_dir),
        "preset_root": str(preset_root),
        "plugin": str(plugin_path),
        "audio_root": str(audio_root),
        "sample_rate": sample_rate,
        "target_peak_dbfs": target_peak_dbfs,
        "midi_events": FIXED_EVENTS,
        "rows": counts,
        "summary": summary,
        "errors": errors,
        "clap": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
