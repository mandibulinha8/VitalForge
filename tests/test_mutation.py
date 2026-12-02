import copy

import pytest

from vital_generator.mutation import mutate_document


def _fixture() -> tuple[dict, dict]:
    settings = {
        "osc_1_on": 1.0,
        "osc_1_wave_frame": 0.5,
        "osc_1_unison_detune": 2.0,
        "filter_1_on": 1.0,
        "filter_1_cutoff": 50.0,
        "filter_1_resonance": 0.5,
        "env_1_attack": 0.1,
        "env_1_decay": 1.0,
        "distortion_on": 1.0,
        "distortion_drive": 10.0,
        "distortion_mix": 0.5,
        "modulation_1_amount": 0.4,
        "modulations": [
            {"source": "env_1", "destination": "filter_1_cutoff"},
        ],
    }
    controls = []
    for name, module, low, high in (
        ("osc_1_wave_frame", "osc_1", 0.0, 256.0),
        ("osc_1_unison_detune", "osc_1", 0.0, 10.0),
        ("filter_1_cutoff", "filter_1", 0.0, 120.0),
        ("filter_1_resonance", "filter_1", 0.0, 1.0),
        ("env_1_attack", "env_1", 0.0, 4.0),
        ("env_1_decay", "env_1", 0.0, 4.0),
        ("distortion_drive", "effect_distortion", 0.0, 40.0),
        ("distortion_mix", "effect_distortion", 0.0, 1.0),
    ):
        controls.append(
            {
                "name": name,
                "module": module,
                "kind": "continuous",
                "min": low,
                "max": high,
                "source": "test range",
            }
        )
    return {"settings": settings}, {"controls": controls}


def test_mutation_is_reproducible_and_bounded() -> None:
    document, profile = _fixture()
    first, second = copy.deepcopy(document), copy.deepcopy(document)
    first_report = mutate_document(first, profile, intensity="strong", seed=7)
    second_report = mutate_document(second, profile, intensity="strong", seed=7)
    assert first == second
    assert first_report == second_report
    assert first_report["changes"]
    for change in first_report["changes"]:
        assert change["range"][0] <= change["new"] <= change["range"][1]


def test_intensity_limits_normalized_changes() -> None:
    document, profile = _fixture()
    for intensity, limit in (("soft", 0.025), ("medium", 0.075), ("strong", 0.15)):
        report = mutate_document(copy.deepcopy(document), profile, intensity=intensity, seed=3)
        assert all(abs(change["normalized_delta"]) <= limit for change in report["changes"])


def test_mutation_preserves_structure_and_on_states() -> None:
    document, profile = _fixture()
    mutated = copy.deepcopy(document)
    mutate_document(mutated, profile, intensity="strong", seed=11)
    assert mutated["settings"]["osc_1_on"] == 1.0
    assert mutated["settings"]["filter_1_on"] == 1.0
    assert mutated["settings"]["distortion_on"] == 1.0
    assert mutated["settings"]["modulations"] == document["settings"]["modulations"]


def test_unknown_intensity_is_rejected() -> None:
    document, profile = _fixture()
    with pytest.raises(ValueError, match="unknown intensity"):
        mutate_document(document, profile, intensity="extreme", seed=1)
