import numpy as np

from vital_generator.ml_features import (
    build_profile,
    decode_features,
    encode_record,
    prompt_condition,
    text_vector,
)


def record(name: str, cutoff: float, edge: bool) -> dict:
    return {
        "relative_path": f"{name}.vital",
        "preset_name": name,
        "description": f"A {name} bass",
        "description_source": "local_llm:sonic-v2:test",
        "text_embedding": [0.0, 1.0, 0.0, 0.0],
        "embedding_source": "embedding:test",
        "labels": {"category": "bass", "tags": ["bass", name]},
        "controls": {"filter_1_cutoff": cutoff, "osc_1_on": 1},
        "modulations": ([{"source": "lfo_1", "destination": "filter_1_cutoff"}] if edge else []),
        "analysis": {
            "has_active_sample": False,
            "wavetable_names": ["Init"],
            "active_modulation_count": int(edge),
        },
    }


def test_text_vector_is_stable_and_normalized() -> None:
    first = text_vector("dark neuro bass")
    second = text_vector("dark neuro bass")
    assert np.array_equal(first, second)
    assert np.isclose(np.linalg.norm(first), 1.0)


def test_profile_roundtrip_respects_ranges_and_edges() -> None:
    records = [record("dark", 40.0, True), record("bright", 100.0, False)]
    profile = build_profile(records)
    vector, condition = encode_record(records[0], profile)
    controls, modulations = decode_features(vector, profile)
    assert controls["filter_1_cutoff"] == 40
    assert modulations == [
        {"source": "lfo_1", "destination": "filter_1_cutoff", "amount": 0.0}
    ]
    assert condition.shape == (4 + profile["label_dimension"],)
    prompt = prompt_condition("dark neuro bass", profile, [0.0, 1.0, 0.0, 0.0])
    category_offset = profile["text_dimension"]
    assert prompt[category_offset + profile["condition_categories"].index("bass")] == 1


def test_categorical_transpose_decodes_only_observed_classes() -> None:
    records = [record("low", 40.0, False), record("high", 100.0, False)]
    records[0]["controls"]["osc_1_transpose"] = -12
    records[1]["controls"]["osc_1_transpose"] = 0
    profile = build_profile(records)
    spec = next(item for item in profile["controls"] if item["name"] == "osc_1_transpose")
    assert spec["kind"] == "categorical"
    assert spec["classes"] == [-12.0, 0.0]
    vector, _ = encode_record(records[0], profile)
    controls, _ = decode_features(vector, profile)
    assert controls["osc_1_transpose"] == -12.0
