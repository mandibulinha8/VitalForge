from vital_generator.labels import infer_labels


def test_infers_bass_subtypes_from_filename() -> None:
    labels = infer_labels(
        relative_path="BASS_Dark Neurostep Reese.vital",
        preset_name="Dark Reese",
    )
    assert labels["category"] == "bass"
    assert {"bass", "dark", "neuro", "reese"} <= set(labels["tags"])


def test_official_style_wins_for_category() -> None:
    labels = infer_labels(relative_path="odd.vital", preset_name="Odd", preset_style="Lead")
    assert labels["category"] == "lead"
    assert labels["category_source"] == "preset_style"
