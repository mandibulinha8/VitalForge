import json
from pathlib import Path

import pytest

from vital_generator.dataset import record_for, scan
from vital_generator.preset import PresetError, analyze_structured_state, load_preset


def make_preset(path: Path, *, name: str = "Bass", sample_on: int = 0) -> None:
    document = {
        "synth_version": "1.0.7",
        "preset_name": name,
        "author": "Test",
        "settings": {
            "osc_1_level": 0.7,
            "sample_on": sample_on,
            "modulations": [
                {"source": "lfo_1", "destination": "filter_1_cutoff"},
                {"source": "", "destination": ""},
            ],
            "sample": {"name": "Noise", "length": 16, "sample_rate": 44100, "samples": "AA=="},
            "wavetables": [{"name": "Init", "groups": []}],
            "lfos": [],
        },
    }
    path.write_text(json.dumps(document), encoding="utf-8")


def test_load_separates_controls_and_structured_state(tmp_path: Path) -> None:
    path = tmp_path / "bass.vital"
    make_preset(path)
    preset = load_preset(path)
    assert preset.controls == {"osc_1_level": 0.7, "sample_on": 0}
    assert len(preset.modulations) == 2
    analysis = analyze_structured_state(preset)
    assert analysis["active_modulation_count"] == 1
    assert analysis["has_active_sample"] is False


def test_missing_settings_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.vital"
    path.write_text('{"synth_version":"1.0.7"}', encoding="utf-8")
    with pytest.raises(PresetError, match="settings"):
        load_preset(path)


def test_record_includes_provenance_and_stable_hashes(tmp_path: Path) -> None:
    path = tmp_path / "pack" / "bass.vital"
    path.parent.mkdir()
    make_preset(path)
    sources = [{"collection": "pack", "path_prefix": "pack/", "training_allowed": True}]
    first = record_for(load_preset(path), tmp_path, sources)
    second = record_for(load_preset(path), tmp_path, sources)
    assert first["content_hash"] == second["content_hash"]
    assert first["provenance"]["training_allowed"] is True


def test_scan_marks_exact_duplicates(tmp_path: Path) -> None:
    make_preset(tmp_path / "a.vital")
    make_preset(tmp_path / "b.vital")
    records, errors = scan(tmp_path, [])
    assert not errors
    assert records[0]["duplicate_content"] is False
    assert records[1]["duplicate_content"] is True
