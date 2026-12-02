from vital_generator.describe import describe_preset


def test_description_combines_labels_architecture_and_effects() -> None:
    description = describe_preset(
        preset_name="Dark Reese",
        labels={"category": "bass", "tags": ["bass", "dark", "heavy", "neuro", "reese"]},
        controls={
            "osc_1_on": 1,
            "osc_2_on": 1,
            "distortion_on": 1,
            "reverb_on": 1,
        },
        analysis={
            "active_modulation_count": 6,
            "has_active_sample": True,
            "sample_name": "Pink Noise",
        },
    )
    assert description.startswith(
        '"Dark Reese" is a dark, heavy, neuro and Reese-style bass preset.'
    )
    assert "2 active oscillators" in description
    assert "6 active modulation routes" in description
    assert 'sample layer named "Pink Noise"' in description
    assert "distortion and reverb" in description


def test_description_does_not_invent_missing_features() -> None:
    description = describe_preset(
        preset_name="Init",
        labels={"category": "unknown", "tags": []},
        controls={},
        analysis={"active_modulation_count": 0, "has_active_sample": False},
    )
    assert description == '"Init" is a Vital preset.'
