import copy

from vital_generator.baselines import nearest_record, perturb_document


def test_nearest_record_uses_cosine_for_normalized_embeddings() -> None:
    records = [
        {"text_embedding": [1.0, 0.0], "name": "first"},
        {"text_embedding": [0.0, 1.0], "name": "second"},
    ]
    assert nearest_record(records, [0.9, 0.1])["name"] == "first"


def test_perturbation_is_bounded_and_reproducible() -> None:
    document = {"settings": {"filter_1_cutoff": 50.0, "osc_1_on": 1.0}}
    profile = {
        "controls": [
            {
                "name": "filter_1_cutoff",
                "kind": "continuous",
                "min": 0.0,
                "max": 100.0,
            },
            {"name": "osc_1_on", "kind": "binary"},
        ]
    }
    first = copy.deepcopy(document)
    second = copy.deepcopy(document)
    assert perturb_document(first, profile, seed=4) == ["filter_1_cutoff"]
    perturb_document(second, profile, seed=4)
    assert first == second
    assert 0.0 <= first["settings"]["filter_1_cutoff"] <= 100.0
    assert first["settings"]["osc_1_on"] == 1.0
