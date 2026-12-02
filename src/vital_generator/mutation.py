from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

INTENSITIES = {
    "soft": {"blocks": 2, "fraction": 0.20, "sigma": 0.010, "limit": 0.025},
    "medium": {"blocks": 3, "fraction": 0.40, "sigma": 0.030, "limit": 0.075},
    "strong": {"blocks": 5, "fraction": 0.60, "sigma": 0.070, "limit": 0.150},
}

EFFECTS = ("chorus", "compressor", "delay", "distortion", "eq", "flanger", "phaser", "reverb")


def _active_modules(settings: dict[str, Any]) -> dict[str, set[str]]:
    modulations = settings.get("modulations", [])
    sources = {
        str(route.get("source", ""))
        for route in modulations
        if route.get("source") and route.get("destination")
    }
    oscillators = {
        f"osc_{index}"
        for index in range(1, 4)
        if float(settings.get(f"osc_{index}_on", 0.0)) >= 0.5
    }
    filters = {
        f"filter_{name}"
        for name in ("1", "2", "fx")
        if float(settings.get(f"filter_{name}_on", 0.0)) >= 0.5
    }
    movement = {
        source for source in sources if source.startswith(("env_", "lfo_"))
    }
    movement.add("env_1")
    effects = {
        f"effect_{name}"
        for name in EFFECTS
        if float(settings.get(f"{name}_on", 0.0)) >= 0.5
    }
    return {
        "oscillators": oscillators,
        "filters": filters,
        "movement": movement,
        "effects": effects,
    }


def _spec_blocks(profile: dict[str, Any], settings: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    active = _active_modules(settings)
    blocks = {name: [] for name in (*active, "modulations")}
    for spec in profile["controls"]:
        if spec["kind"] != "continuous" or spec["name"] not in settings:
            continue
        module = spec["module"]
        for block, modules in active.items():
            if module in modules:
                blocks[block].append(spec)
                break
    active_routes = [
        index
        for index, route in enumerate(settings.get("modulations", []), start=1)
        if route.get("source") and route.get("destination")
        and f"modulation_{index}_amount" in settings
    ]
    blocks["modulations"] = [
        {
            "name": f"modulation_{index}_amount",
            "kind": "continuous",
            "min": -1.0,
            "max": 1.0,
            "module": "modulation",
            "source": "Vital modulation amount internal range",
        }
        for index in active_routes
    ]
    return {name: specs for name, specs in blocks.items() if specs}


def mutate_document(
    document: dict[str, Any], profile: dict[str, Any], *, intensity: str, seed: int
) -> dict[str, Any]:
    if intensity not in INTENSITIES:
        raise ValueError(f"unknown intensity: {intensity}")
    config = INTENSITIES[intensity]
    rng = np.random.default_rng(seed)
    settings = document["settings"]
    blocks = _spec_blocks(profile, settings)
    block_names = sorted(blocks)
    chosen_count = min(int(config["blocks"]), len(block_names))
    chosen_blocks = sorted(
        str(name) for name in rng.choice(block_names, size=chosen_count, replace=False)
    )
    changes = []
    for block in chosen_blocks:
        specs = blocks[block]
        parameter_count = max(1, int(np.ceil(len(specs) * float(config["fraction"]))))
        indices = rng.choice(len(specs), size=min(parameter_count, len(specs)), replace=False)
        for index in indices:
            spec = specs[int(index)]
            name = spec["name"]
            old = float(settings[name])
            low, high = float(spec["min"]), float(spec["max"])
            span = high - low
            if span <= 0:
                continue
            normalized_delta = float(
                np.clip(
                    rng.normal(0.0, float(config["sigma"])),
                    -float(config["limit"]),
                    float(config["limit"]),
                )
            )
            new = float(np.clip(old + normalized_delta * span, low, high))
            if new == old:
                continue
            settings[name] = new
            changes.append(
                {
                    "block": block,
                    "parameter": name,
                    "old": old,
                    "new": new,
                    "normalized_delta": (new - old) / span,
                    "range": [low, high],
                    "range_source": spec.get("source"),
                }
            )
    return {"intensity": intensity, "seed": seed, "blocks": chosen_blocks, "changes": changes}


def generate_mutations(
    source: Path,
    profile_path: Path,
    output_dir: Path,
    *,
    intensity: str,
    count: int,
    seed: int,
) -> dict[str, Any]:
    if count <= 0:
        raise ValueError("count must be positive")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    original = json.loads(source.read_text(encoding="utf-8-sig"))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = []
    for index in range(1, count + 1):
        document = json.loads(json.dumps(original))
        variant_seed = seed + index - 1
        mutation = mutate_document(document, profile, intensity=intensity, seed=variant_seed)
        document["preset_name"] = f"Mutated {intensity.title()} {index}"
        document["comments"] = (
            f"Controlled {intensity} mutation; source SHA-256 {source_hash}"
        )
        path = output_dir / f"mutation-{index:03d}.vital"
        path.write_text(
            json.dumps(document, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        variants.append({"path": str(path), **mutation})
    report = {
        "format_version": 1,
        "source": str(source),
        "source_sha256": source_hash,
        "profile": str(profile_path),
        "intensity": intensity,
        "count": count,
        "seed": seed,
        "policy": INTENSITIES[intensity],
        "variants": variants,
    }
    (output_dir / "mutations.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
