from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STRUCTURED_KEYS = {
    "modulations",
    "sample",
    "wavetables",
    "lfos",
    "custom_warps",
    "random_values",
}


class PresetError(ValueError):
    """A file is not a usable Vital preset."""


@dataclass(frozen=True)
class ParsedPreset:
    path: Path
    document: dict[str, Any]
    controls: dict[str, int | float]
    modulations: list[dict[str, Any]]

    @property
    def content_hash(self) -> str:
        canonical = json.dumps(self.document, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def parameter_hash(self) -> str:
        state = {"controls": self.controls, "modulations": self.modulations}
        canonical = json.dumps(state, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_preset(path: Path) -> ParsedPreset:
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PresetError(f"JSON ilegible: {exc}") from exc

    if not isinstance(document, dict):
        raise PresetError("la raíz debe ser un objeto JSON")
    if not isinstance(document.get("synth_version"), str):
        raise PresetError("falta synth_version o no es texto")
    settings = document.get("settings")
    if not isinstance(settings, dict):
        raise PresetError("falta el objeto settings")

    controls: dict[str, int | float] = {}
    for name, value in settings.items():
        if name in STRUCTURED_KEYS:
            continue
        if isinstance(value, bool):
            controls[name] = int(value)
        elif isinstance(value, (int, float)):
            controls[name] = value

    raw_modulations = settings.get("modulations", [])
    if not isinstance(raw_modulations, list):
        raise PresetError("settings.modulations debe ser una lista")
    modulations = [m for m in raw_modulations if isinstance(m, dict)]

    return ParsedPreset(path, document, controls, modulations)


def analyze_structured_state(preset: ParsedPreset) -> dict[str, Any]:
    settings = preset.document["settings"]
    sample = settings.get("sample")
    sample_length = sample.get("length", 0) if isinstance(sample, dict) else 0
    sample_name = sample.get("name", "") if isinstance(sample, dict) else ""
    sample_on = float(preset.controls.get("sample_on", 0)) > 0.5

    wavetables = settings.get("wavetables", [])
    if not isinstance(wavetables, list):
        wavetables = []
    wavetable_names = [
        str(table.get("name", "")) for table in wavetables if isinstance(table, dict)
    ]
    embedded_wave_data = any(
        _contains_large_encoded_blob(table) for table in wavetables if isinstance(table, dict)
    )

    active_modulations = [
        modulation
        for modulation in preset.modulations
        if modulation.get("source") and modulation.get("destination")
    ]
    return {
        "sample_on": sample_on,
        "sample_name": sample_name,
        "sample_length": sample_length,
        "has_active_sample": sample_on and bool(sample_length),
        "wavetable_count": len(wavetables),
        "wavetable_names": wavetable_names,
        "has_embedded_wave_data": embedded_wave_data,
        "active_modulation_count": len(active_modulations),
    }


def _contains_large_encoded_blob(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) > 4096
    if isinstance(value, list):
        return any(_contains_large_encoded_blob(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_large_encoded_blob(item) for item in value.values())
    return False
