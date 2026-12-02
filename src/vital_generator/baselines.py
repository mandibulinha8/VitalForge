from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import DEFAULT_PROMPTS
from .embeddings import embed_text
from .ml_generate import generate
from .pipeline import read_jsonl
from .validation import validate_batch


def nearest_record(records: list[dict[str, Any]], embedding: list[float]) -> dict[str, Any]:
    query = np.asarray(embedding, dtype=np.float32)
    return max(
        records,
        key=lambda record: float(
            np.dot(query, np.asarray(record["text_embedding"], dtype=np.float32))
        ),
    )


_PERTURB_PREFIXES = (
    "filter_",
    "osc_",
    "env_",
    "lfo_",
    "distortion_",
    "compressor_",
    "eq_",
    "chorus_",
    "flanger_",
    "phaser_",
    "reverb_",
    "delay_",
)
_PERTURB_EXCLUDED = ("_on", "_level", "_destination", "_midi_track")


def perturb_document(
    document: dict[str, Any], profile: dict[str, Any], *, seed: int, count: int = 12
) -> list[str]:
    rng = np.random.default_rng(seed)
    settings = document["settings"]
    specs = [
        spec
        for spec in profile["controls"]
        if spec["kind"] == "continuous"
        and spec["name"].startswith(_PERTURB_PREFIXES)
        and not spec["name"].endswith(_PERTURB_EXCLUDED)
        and spec["name"] in settings
        and spec["max"] > spec["min"]
    ]
    chosen = rng.choice(len(specs), size=min(count, len(specs)), replace=False)
    changed = []
    for index in chosen:
        spec = specs[int(index)]
        name = spec["name"]
        span = float(spec["max"] - spec["min"])
        delta = float(rng.normal(0.0, 0.02) * span)
        settings[name] = float(np.clip(float(settings[name]) + delta, spec["min"], spec["max"]))
        changed.append(name)
    return changed


def build_baseline_comparison(
    *,
    dataset: Path,
    preset_root: Path,
    checkpoint: Path,
    profile_path: Path,
    template_root: Path,
    resources: Path,
    resource_selector: Path,
    ranking_path: Path,
    output: Path,
    embedding_base_url: str,
    embedding_model: str,
    seed: int = 202,
    guidance: float = 1.0,
) -> dict[str, Any]:
    records = read_jsonl(dataset)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    ranking = json.loads(ranking_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for subtype, prompt in DEFAULT_PROMPTS.items():
        embedding = embed_text(prompt, base_url=embedding_base_url, model=embedding_model)
        nearest = nearest_record(records, embedding)
        source = preset_root / nearest["relative_path"]

        nearest_path = output / "nearest" / subtype / f"seed-{seed}" / "preset.vital"
        nearest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, nearest_path)
        manifest.append(
            {
                "method": "nearest",
                "subtype": subtype,
                "prompt": prompt,
                "seed": seed,
                "path": str(nearest_path),
                "source": nearest["relative_path"],
                "similarity": float(
                    np.dot(embedding, np.asarray(nearest["text_embedding"], dtype=np.float32))
                ),
            }
        )

        document = json.loads(source.read_text(encoding="utf-8-sig"))
        changed = perturb_document(document, profile, seed=seed + len(manifest))
        document["preset_name"] = f"Perturbed {subtype.title()}"
        document["comments"] = f"Controlled perturbation of {nearest['preset_name']}"
        perturbed_path = output / "perturbed" / subtype / f"seed-{seed}" / "preset.vital"
        perturbed_path.parent.mkdir(parents=True, exist_ok=True)
        perturbed_path.write_text(
            json.dumps(document, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        manifest.append(
            {
                "method": "perturbed",
                "subtype": subtype,
                "prompt": prompt,
                "seed": seed,
                "path": str(perturbed_path),
                "source": nearest["relative_path"],
                "changed_controls": changed,
            }
        )

        direct_dir = output / "cvae-direct" / subtype / f"seed-{seed}"
        [direct_path] = generate(
            prompt,
            checkpoint,
            profile_path,
            template_root,
            direct_dir,
            count=1,
            temperature=0.8,
            embedding_base_url=embedding_base_url,
            embedding_model=embedding_model,
            seed=seed,
            guidance=guidance,
            resources=resources,
            resource_selector=resource_selector,
        )
        manifest.append(
            {
                "method": "cvae-direct",
                "subtype": subtype,
                "prompt": prompt,
                "seed": seed,
                "path": str(direct_path),
            }
        )

        ranked = max(
            (item for item in ranking["selected"] if item["subtype"] == subtype),
            key=lambda item: item["score"],
        )
        ranked_path = output / "cvae-ranked" / subtype / f"seed-{seed}" / "preset.vital"
        ranked_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ranked["path"], ranked_path)
        manifest.append(
            {
                "method": "cvae-ranked",
                "subtype": subtype,
                "prompt": prompt,
                "seed": seed,
                "path": str(ranked_path),
                "candidate_seed": ranked["seed"],
                "ranking_score": ranked["score"],
            }
        )
    validation = validate_batch(output, profile_path, output / "validation.json")
    report = {
        "format_version": 1,
        "prompts": DEFAULT_PROMPTS,
        "seed": seed,
        "methods": ["nearest", "perturbed", "cvae-direct", "cvae-ranked"],
        "generated": len(manifest),
        "validation": {key: validation[key] for key in ("files", "valid", "invalid")},
        "manifest": manifest,
    }
    (output / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
