from vital_generator.novelty import normalized_state, state_distance


def _profile() -> dict:
    return {
        "controls": [
            {
                "name": "filter_1_cutoff",
                "kind": "continuous",
                "min": 0.0,
                "max": 100.0,
                "module": "filter_1",
            },
            {
                "name": "osc_1_on",
                "kind": "binary",
                "module": "osc_1",
            },
            {
                "name": "filter_1_model",
                "kind": "categorical",
                "classes": [0.0, 1.0],
                "module": "filter_1",
            },
        ]
    }


def _document(cutoff: float, model: float = 0.0) -> dict:
    return {
        "settings": {
            "filter_1_cutoff": cutoff,
            "filter_1_model": model,
            "osc_1_on": 1.0,
            "modulation_1_amount": 0.5,
            "modulations": [
                {"source": "env_1", "destination": "filter_1_cutoff"},
            ],
        }
    }


def test_normalized_state_uses_typed_parameters_and_routes() -> None:
    state, modules = normalized_state(_document(50.0), _profile())
    assert state["filter_1_cutoff"] == 0.5
    assert state["osc_1_on"] == 1.0
    assert state["filter_1_model==0.0"] == 1.0
    assert state["route:env_1->filter_1_cutoff"] == 0.75
    assert modules["route:env_1->filter_1_cutoff"] == "modulation"


def test_distance_detects_identical_and_changed_states() -> None:
    left, modules = normalized_state(_document(50.0), _profile())
    identical, _ = normalized_state(_document(50.0), _profile())
    changed, _ = normalized_state(_document(75.0, 1.0), _profile())
    assert state_distance(left, identical)["l1_mean"] == 0.0
    report = state_distance(left, changed, modules)
    assert report["l1_mean"] > 0.0
    assert report["changed_dimensions"] == 3
    assert report["by_module"]["filter_1"]["changed_dimensions"] == 3
