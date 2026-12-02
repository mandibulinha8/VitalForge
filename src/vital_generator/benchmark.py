from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .cvae import require_torch
from .ml_generate import generate
from .validation import validate_batch

DEFAULT_PROMPTS = {
    "sub": "clean deep sub bass with a solid low end",
    "reese": "wide dark reese bass with evolving movement",
    "neuro": "aggressive neuro bass with a metallic growl",
    "growl": "gritty growl bass with an animal-like snarl",
    "wobble": "rhythmic wobble bass with pulsing movement",
    "foghorn": "massive foghorn bass with a long brassy blast",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _listening_sheet(output: Path, manifest: list[dict[str, Any]]) -> None:
    rows = [
        "# Vital listening report",
        "",
        "Vital version: `TODO`  |  Date: `TODO`  |  Tester: `TODO`",
        "",
        "Score each item from 1 (poor) to 5 (production-ready).",
        "",
        "| File | Prompt | Seed | Loads | Bass | Match | Quality | Notes |",
        "|---|---|---:|:---:|:---:|---:|---:|---|",
    ]
    for item in manifest:
        relative = Path(item["path"]).relative_to(output).as_posix()
        rows.append(
            f"| `{relative}` | {item['prompt']} | {item['seed']} | TODO | TODO |  |  |  |"
        )
    rows.extend(
        [
            "",
            (
                "Acceptance: every file loads in Vital, is audibly a bass, and scores at least "
                "3/5 for prompt match and overall quality."
            ),
        ]
    )
    (output / "LISTENING.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_benchmark(
    *,
    checkpoint: Path,
    profile: Path,
    template_root: Path,
    resources: Path,
    resource_selector: Path,
    output: Path,
    embedding_base_url: str,
    embedding_model: str,
    seeds: list[int],
    guidance: float,
    temperature: float,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for subtype, prompt in DEFAULT_PROMPTS.items():
        for seed in seeds:
            destination = output / subtype / f"seed-{seed}"
            [path] = generate(
                prompt,
                checkpoint,
                profile,
                template_root,
                destination,
                count=1,
                temperature=temperature,
                embedding_base_url=embedding_base_url,
                embedding_model=embedding_model,
                seed=seed,
                guidance=guidance,
                resources=resources,
                resource_selector=resource_selector,
            )
            manifest.append({"subtype": subtype, "prompt": prompt, "seed": seed, "path": str(path)})
    validation = validate_batch(output, profile, output / "validation.json")
    torch = require_torch()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    report = {
        "format_version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "profile": str(profile),
        "profile_sha256": _sha256(profile),
        "prompts": DEFAULT_PROMPTS,
        "seeds": seeds,
        "guidance": guidance,
        "temperature": temperature,
        "generated": len(manifest),
        "unique_parameter_states": len(
            {item.get("parameter_hash") for item in validation["results"]}
        ),
        "mean_active_routes": sum(item.get("active_routes", 0) for item in validation["results"])
        / max(len(validation["results"]), 1),
        "validation": {key: validation[key] for key in ("files", "valid", "invalid")},
        "model_metrics": {
            "semantic": saved.get("semantic_metrics", {}),
            "subtypes": saved.get("subtype_semantic_metrics", {}),
            "guidance": saved.get("guidance_metrics", {}),
            "latent": saved.get("latent_metrics", {}),
        },
        "manifest": manifest,
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _listening_sheet(output, manifest)
    return report
