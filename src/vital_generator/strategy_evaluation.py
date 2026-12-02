from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ARTIFACT_REASONS = {
    "silent",
    "too_quiet",
    "severe_clipping",
    "excessive_noise",
    "persistent_high_tone",
}


def prepare_strategy_comparison(
    source: Path,
    mutation_report: Path,
    cvae_root: Path,
    output_dir: Path,
    *,
    prompt: str,
    per_strategy: int = 3,
) -> dict[str, Any]:
    report = json.loads(mutation_report.read_text(encoding="utf-8"))
    preset_root = output_dir / "presets"
    manifest = []

    def copy_entry(path: Path, strategy: str, index: int, **extra: Any) -> None:
        destination = preset_root / strategy / f"sample-{index:02d}.vital"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest.append(
            {
                "method": strategy,
                "subtype": "neuro",
                "prompt": prompt,
                "seed": index,
                "path": destination.relative_to(output_dir).as_posix(),
                "source": str(path),
                **extra,
            }
        )

    copy_entry(source, "original", 1)
    for intensity in ("soft", "medium", "strong"):
        candidates = [
            item
            for item in report["candidates"]
            if Path(item["preset"]).parent.name == intensity
            and not (set(item["rejection_reasons"]) & ARTIFACT_REASONS)
        ]
        candidates.sort(key=lambda item: item["quality_score"], reverse=True)
        if len(candidates) < per_strategy:
            raise ValueError(f"not enough acoustically valid {intensity} mutations")
        for index, item in enumerate(candidates[:per_strategy], start=1):
            copy_entry(
                Path(item["preset"]),
                intensity,
                index,
                quality_score=item["quality_score"],
                novelty_distance=item["novelty_distance"],
            )
    cvae_paths = sorted(cvae_root.rglob("*.vital"))
    if len(cvae_paths) < per_strategy:
        raise ValueError("not enough CVAE presets")
    for index, path in enumerate(cvae_paths[:per_strategy], start=1):
        copy_entry(path, "cvae", index)

    comparison = {
        "format_version": 1,
        "prompt": prompt,
        "strategies": ["original", "soft", "medium", "strong", "cvae"],
        "per_strategy": per_strategy,
        "manifest": manifest,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = output_dir / "comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "samples": len(manifest),
        "preset_root": str(preset_root),
        "comparison": str(comparison_path),
    }
