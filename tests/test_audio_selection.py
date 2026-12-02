from vital_generator.audio_selection import classify_artifacts


def _features(**updates: float) -> dict[str, float]:
    values = {
        "silent": 0.0,
        "rms_dbfs": -15.0,
        "clipped_sample_fraction": 0.0,
        "spectral_flatness": 0.001,
        "high_energy": 0.1,
        "whistle_score": 0.01,
    }
    values.update(updates)
    return values


def test_artifact_classifier_accepts_clean_audio() -> None:
    assert classify_artifacts(_features()) == []


def test_artifact_classifier_reports_independent_failures() -> None:
    reasons = classify_artifacts(
        _features(
            silent=1.0,
            rms_dbfs=-60.0,
            clipped_sample_fraction=0.1,
            spectral_flatness=0.04,
            high_energy=0.8,
            whistle_score=0.5,
        )
    )
    assert set(reasons) == {
        "silent",
        "too_quiet",
        "severe_clipping",
        "excessive_noise",
        "persistent_high_tone",
    }
