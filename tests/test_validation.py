import json
from pathlib import Path

from vital_generator.validation import validate_batch


def _profile(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "controls": [
                    {"name": "osc_1_on", "kind": "binary"},
                    {"name": "osc_1_level", "kind": "continuous", "min": 0.0, "max": 1.0},
                ],
                "modulation_edges": ["lfo_1\0filter_1_cutoff"],
            }
        ),
        encoding="utf-8",
    )


def _preset(path: Path, *, level: float, destination: str = "filter_1_cutoff") -> None:
    path.write_text(
        json.dumps(
            {
                "synth_version": "1.5.5",
                "settings": {
                    "osc_1_on": 1,
                    "osc_1_level": level,
                    "modulation_1_amount": 0.5,
                    "modulations": [
                        {"source": "lfo_1", "destination": destination}
                    ],
                    "wavetables": [],
                    "lfos": [],
                },
            }
        ),
        encoding="utf-8",
    )


def test_validate_accepts_valid_preset(tmp_path: Path) -> None:
    profile = tmp_path / "profile.json"
    preset = tmp_path / "valid.vital"
    _profile(profile)
    _preset(preset, level=0.7)
    report = validate_batch(preset, profile)
    assert report["valid"] == 1
    assert report["invalid"] == 0


def test_validate_rejects_silence_unknown_route_and_duplicates(tmp_path: Path) -> None:
    profile = tmp_path / "profile.json"
    _profile(profile)
    _preset(tmp_path / "a.vital", level=0.0, destination="unknown")
    _preset(tmp_path / "b.vital", level=0.0, destination="unknown")
    report = validate_batch(tmp_path, profile)
    assert report["invalid"] == 2
    assert any("positive output level" in error for error in report["results"][0]["errors"])
    assert any("unknown route" in error for error in report["results"][0]["errors"])
    assert any("duplicate parameter state" in error for error in report["results"][0]["errors"])
