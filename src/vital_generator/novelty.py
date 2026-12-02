from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def normalized_state(
    document: dict[str, Any], profile: dict[str, Any]
) -> tuple[dict[str, float], dict[str, str]]:
    settings = document["settings"]
    values: dict[str, float] = {}
    modules: dict[str, str] = {}
    for spec in profile["controls"]:
        name = spec["name"]
        if name not in settings:
            continue
        module = str(spec["module"])
        value = float(settings[name])
        if spec["kind"] == "categorical":
            for class_value in spec["classes"]:
                key = f"{name}=={class_value}"
                values[key] = float(value == float(class_value))
                modules[key] = module
        elif spec["kind"] == "binary":
            values[name] = float(value >= 0.5)
            modules[name] = module
        else:
            low, high = float(spec["min"]), float(spec["max"])
            values[name] = float(np.clip((value - low) / (high - low), 0.0, 1.0)) if high > low else 0.0
            modules[name] = module
    for index, route in enumerate(settings.get("modulations", []), start=1):
        source, destination = route.get("source"), route.get("destination")
        if not source or not destination:
            continue
        key = f"route:{source}->{destination}"
        amount = float(settings.get(f"modulation_{index}_amount", 0.0))
        values[key] = (float(np.clip(amount, -1.0, 1.0)) + 1.0) / 2.0
        modules[key] = "modulation"
    return values, modules


def state_distance(
    left: dict[str, float], right: dict[str, float], modules: dict[str, str] | None = None
) -> dict[str, Any]:
    keys = sorted(set(left) | set(right))
    differences = np.asarray([abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys])
    changed = differences > 1e-7
    report: dict[str, Any] = {
        "dimensions": len(keys),
        "changed_dimensions": int(changed.sum()),
        "changed_fraction": float(changed.mean()) if len(keys) else 0.0,
        "l1_mean": float(differences.mean()) if len(keys) else 0.0,
        "rms": float(np.sqrt(np.mean(differences**2))) if len(keys) else 0.0,
        "max": float(differences.max()) if len(keys) else 0.0,
        "active_l1_mean": float(differences[changed].mean()) if changed.any() else 0.0,
    }
    if modules is not None:
        by_module = {}
        for module in sorted(set(modules.values())):
            indices = [index for index, key in enumerate(keys) if modules.get(key) == module]
            if not indices:
                continue
            selected = differences[indices]
            by_module[module] = {
                "dimensions": len(indices),
                "changed_dimensions": int((selected > 1e-7).sum()),
                "l1_mean": float(selected.mean()),
                "rms": float(np.sqrt(np.mean(selected**2))),
            }
        report["by_module"] = by_module
    return report


def _structure_hash(document: dict[str, Any]) -> str:
    structured = {
        key: value
        for key, value in document["settings"].items()
        if not isinstance(value, (int, float))
    }
    payload = json.dumps(structured, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def analyze_novelty(
    source: Path,
    candidates_root: Path,
    profile_path: Path,
    output: Path,
    *,
    min_source_distance: float = 0.0005,
    min_pairwise_distance: float = 0.00025,
    top: int = 8,
) -> dict[str, Any]:
    if min_source_distance < 0 or min_pairwise_distance < 0:
        raise ValueError("distance thresholds cannot be negative")
    if top <= 0:
        raise ValueError("top must be positive")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    source_document = json.loads(source.read_text(encoding="utf-8-sig"))
    source_state, source_modules = normalized_state(source_document, profile)
    source_structure = _structure_hash(source_document)
    candidates = []
    for path in sorted(candidates_root.rglob("*.vital")):
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        state, modules = normalized_state(document, profile)
        distance = state_distance(source_state, state, {**source_modules, **modules})
        candidates.append(
            {
                "path": str(path),
                "state": state,
                "source_distance": distance,
                "structure_equal": _structure_hash(document) == source_structure,
                "eligible": distance["l1_mean"] >= min_source_distance,
                "rejection_reasons": (
                    [] if distance["l1_mean"] >= min_source_distance else ["too_close_to_source"]
                ),
            }
        )

    eligible = [item for item in candidates if item["eligible"]]
    eligible.sort(key=lambda item: item["source_distance"]["l1_mean"], reverse=True)
    selected: list[dict[str, Any]] = []
    remaining = list(eligible)
    while remaining and len(selected) < top:
        if not selected:
            choice = remaining[0]
            choice["nearest_selected_distance"] = None
        else:
            scored = []
            for item in remaining:
                nearest = min(
                    state_distance(item["state"], other["state"])["l1_mean"]
                    for other in selected
                )
                scored.append((nearest, item))
            nearest, choice = max(scored, key=lambda pair: pair[0])
            choice["nearest_selected_distance"] = nearest
            if nearest < min_pairwise_distance:
                break
        selected.append(choice)
        remaining.remove(choice)

    for item in candidates:
        item.pop("state")
    report = {
        "format_version": 1,
        "source": str(source),
        "candidates_root": str(candidates_root),
        "profile": str(profile_path),
        "thresholds": {
            "min_source_distance": min_source_distance,
            "min_pairwise_distance": min_pairwise_distance,
        },
        "analyzed": len(candidates),
        "eligible": len(eligible),
        "selected": [item["path"] for item in selected],
        "candidates": candidates,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
