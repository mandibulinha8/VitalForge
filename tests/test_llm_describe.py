import pytest

from vital_generator.llm_describe import describe_dataset, facts_for_description, validate_grounding


def test_facts_are_restricted_to_grounded_features() -> None:
    facts = facts_for_description(
        {
            "preset_name": "Neuro",
            "labels": {"category": "bass", "tags": ["neuro", "heavy"]},
            "controls": {"osc_1_on": 1, "osc_2_on": 0, "distortion_on": 1},
            "analysis": {
                "active_modulation_count": 4,
                "has_active_sample": False,
                "sample_name": "White Noise",
            },
        }
    )
    assert set(facts) == {"preset_name", "category", "tags", "audio_features"}
    assert facts["audio_features"] is None


def test_grounding_rejects_invented_genre() -> None:
    record = {"labels": {"tags": ["bass", "dnb"]}}
    with pytest.raises(RuntimeError, match="dubstep"):
        validate_grounding("A dubstep bass with modulation.", record)


def test_grounding_accepts_present_style() -> None:
    record = {"labels": {"tags": ["bass", "neuro", "reese"]}}
    validate_grounding("A neuro Reese bass with modulation.", record)


def test_grounding_allows_interpreted_timbre() -> None:
    record = {"labels": {"tags": ["bass"]}}
    validate_grounding("A gritty, metallic bass with an animalistic growl.", record)


def test_grounding_rejects_invented_dnb_genre() -> None:
    record = {"labels": {"tags": ["bass"]}}
    with pytest.raises(RuntimeError, match="dnb"):
        validate_grounding("A punchy DnB bass.", record)


def test_grounding_rejects_absence_descriptions() -> None:
    record = {"labels": {"tags": ["bass", "reese"]}}
    with pytest.raises(RuntimeError, match="absent features"):
        validate_grounding("A Reese bass without modulation or effects.", record)


def test_grounding_rejects_technical_caption() -> None:
    record = {"labels": {"tags": ["bass"]}}
    with pytest.raises(RuntimeError, match="technical language"):
        validate_grounding("A bass with three active oscillators.", record)


def test_dataset_reuses_matching_model_cache() -> None:
    source = {
        "content_hash": "abc",
        "preset_name": "Bass",
        "relative_path": "bass.vital",
        "labels": {"category": "bass", "tags": ["bass"]},
        "controls": {},
        "analysis": {},
    }
    cached = {
        "content_hash": "abc",
        "description": "A cached bass preset.",
        "description_source": "local_llm:sonic-v2:qwen",
    }
    records, errors = describe_dataset(
        [source], base_url="http://unused", model="qwen", cache_records=[cached]
    )
    assert not errors
    assert records[0]["description"] == "A cached bass preset."


def test_dataset_reports_cached_record_to_checkpoint(capsys: pytest.CaptureFixture[str]) -> None:
    source = {"content_hash": "abc", "preset_name": "Bass"}
    cached = {
        "content_hash": "abc",
        "description": "A cached bass preset.",
        "description_source": "local_llm:sonic-v2:qwen",
    }
    checkpoints: list[str] = []

    describe_dataset(
        [source],
        base_url="http://unused",
        model="qwen",
        cache_records=[cached],
        on_progress=lambda records, _errors: checkpoints.append(records[0]["description"]),
    )

    assert checkpoints == ["A cached bass preset."]
    assert "cached: Bass -> A cached bass preset." in capsys.readouterr().out
