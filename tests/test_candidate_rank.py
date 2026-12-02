import pytest

from vital_generator.candidate_rank import score_candidate


def _features(**updates: float) -> dict[str, float]:
    values = {
        "movement": 0.7,
        "spectral_bandwidth_hz": 1000.0,
        "sub_energy": 0.5,
        "bass_energy": 0.7,
        "stereo_width": 0.3,
        "dynamic_range_db": 20.0,
        "rms_dbfs": -15.0,
        "clipped_sample_fraction": 0.0,
        "spectral_flatness": 0.001,
        "high_energy": 0.1,
        "silent": 0.0,
    }
    values.update(updates)
    return values


def test_silent_candidate_is_rejected() -> None:
    result = score_candidate(_features(silent=1.0, rms_dbfs=-80.0), "neuro", 1.0)
    assert not result["eligible"]
    assert "silent" in result["rejection_reasons"]


def test_clipping_reduces_score() -> None:
    clean = score_candidate(_features(), "foghorn", 0.5)
    clipped = score_candidate(_features(clipped_sample_fraction=0.25), "foghorn", 0.5)
    assert clean["score"] > clipped["score"]


def test_semantics_are_secondary_signal() -> None:
    low = score_candidate(_features(), "reese", 0.0)
    high = score_candidate(_features(), "reese", 1.0)
    assert high["score"] - low["score"] == pytest.approx(0.1)


def test_noisy_candidate_is_rejected() -> None:
    result = score_candidate(
        _features(spectral_flatness=0.04, high_energy=0.8), "reese", 0.5
    )
    assert not result["eligible"]
    assert "excessive_noise" in result["rejection_reasons"]


def test_neuro_requires_spectral_complexity() -> None:
    result = score_candidate(_features(spectral_bandwidth_hz=1000.0), "neuro", 0.5)
    assert not result["eligible"]
    assert "insufficient_neuro_complexity" in result["rejection_reasons"]
