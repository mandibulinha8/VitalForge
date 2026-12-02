from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .preset import PresetError, load_preset


def _non_finite(value: Any, path: str = "settings") -> list[str]:
    errors: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{path}: non-finite numeric value")
    elif isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_non_finite(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            errors.extend(_non_finite(item, f"{path}[{index}]"))
    return errors


def validate_preset(path: Path, profile: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        preset = load_preset(path)
    except PresetError as exc:
        return {"path": str(path), "valid": False, "errors": [str(exc)], "warnings": []}
    settings = preset.document["settings"]
    errors.extend(_non_finite(settings))
    specs = {item["name"]: item for item in profile["controls"]}
    for name, value in preset.controls.items():
        spec = specs.get(name)
        if spec is None or not math.isfinite(float(value)):
            continue
        if spec["kind"] == "categorical" and float(value) not in spec["classes"]:
            errors.append(f"{name}: {value} is not an allowed class")
        elif spec["kind"] == "binary" and float(value) not in {0.0, 1.0}:
            errors.append(f"{name}: {value} is not binary")
        elif spec["kind"] == "continuous" and not spec["min"] <= float(value) <= spec["max"]:
            errors.append(f"{name}: {value} outside [{spec['min']}, {spec['max']}]")

    active_routes = []
    known_edges = set(profile["modulation_edges"])
    for index, route in enumerate(preset.modulations[:64], start=1):
        source = str(route.get("source", ""))
        destination = str(route.get("destination", ""))
        if bool(source) != bool(destination):
            errors.append(f"modulation {index}: incomplete source/destination")
        if source and destination:
            edge = f"{source}\0{destination}"
            if edge not in known_edges:
                errors.append(f"modulation {index}: unknown route {source} -> {destination}")
            if edge in active_routes:
                errors.append(f"modulation {index}: duplicate route {source} -> {destination}")
            active_routes.append(edge)
            amount = preset.controls.get(f"modulation_{index}_amount", 0.0)
            if not math.isfinite(float(amount)) or not -1.0 <= float(amount) <= 1.0:
                errors.append(f"modulation {index}: invalid amount {amount}")
    if len(preset.modulations) > 64:
        errors.append("more than 64 modulation slots")

    audible_oscillator = any(
        float(preset.controls.get(f"osc_{slot}_on", 0.0)) >= 0.5
        and float(preset.controls.get(f"osc_{slot}_level", 0.0)) > 0.0
        for slot in range(1, 4)
    )
    sample = settings.get("sample", {})
    audible_sample = (
        float(preset.controls.get("sample_on", 0.0)) >= 0.5
        and float(preset.controls.get("sample_level", 0.0)) > 0.0
        and isinstance(sample, dict)
        and int(sample.get("length", 0)) > 0
    )
    if not audible_oscillator and not audible_sample:
        errors.append("no enabled source has a positive output level")
    if not active_routes:
        warnings.append("preset has no active modulation routes")
    return {
        "path": str(path),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "parameter_hash": preset.parameter_hash,
        "active_routes": len(active_routes),
    }


def validate_batch(root: Path, profile_path: Path, report_path: Path | None = None) -> dict[str, Any]:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    paths = sorted(root.rglob("*.vital")) if root.is_dir() else [root]
    results = [validate_preset(path, profile) for path in paths]
    hashes: dict[str, list[int]] = {}
    for index, result in enumerate(results):
        parameter_hash = result.get("parameter_hash")
        if parameter_hash:
            hashes.setdefault(str(parameter_hash), []).append(index)
    for indices in hashes.values():
        if len(indices) > 1:
            names = ", ".join(results[index]["path"] for index in indices)
            for index in indices:
                results[index]["errors"].append(f"duplicate parameter state: {names}")
                results[index]["valid"] = False
    report = {
        "root": str(root),
        "files": len(results),
        "valid": sum(bool(item["valid"]) for item in results),
        "invalid": sum(not item["valid"] for item in results),
        "results": results,
    }
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
