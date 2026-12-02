from vital_generator.structure_audit import (
    coarse_structure_signature,
    resource_signature,
    structure_signature,
)


def _record(cutoff: float = 50.0) -> dict:
    return {
        "controls": {
            "osc_1_on": 1.0,
            "osc_1_destination": 1.0,
            "filter_1_on": 1.0,
            "filter_1_model": 0.0,
            "filter_1_cutoff": cutoff,
            "distortion_on": 1.0,
        },
        "modulations": [
            {"source": "lfo_1", "destination": "filter_1_cutoff"},
        ],
        "analysis": {
            "wavetable_names": ["Basic Shapes"],
            "has_active_sample": False,
            "sample_name": "",
        },
    }


def test_continuous_values_do_not_change_structure_signature() -> None:
    first, structure = structure_signature(_record(20.0))
    second, _ = structure_signature(_record(90.0))
    assert first == second
    assert structure["active_modules"] == ["osc_1", "filter_1", "effect_distortion"]


def test_routes_and_resources_change_their_signatures() -> None:
    original = _record()
    changed_route = _record()
    changed_route["modulations"][0]["destination"] = "osc_1_wave_frame"
    assert structure_signature(original)[0] != structure_signature(changed_route)[0]
    changed_resource = _record()
    changed_resource["analysis"]["wavetable_names"] = ["Monster"]
    assert resource_signature(original) != resource_signature(changed_resource)


def test_coarse_signature_groups_destinations_in_same_module() -> None:
    first = _record()
    second = _record()
    second["modulations"][0]["destination"] = "filter_1_resonance"
    assert coarse_structure_signature(first)[0] == coarse_structure_signature(second)[0]
