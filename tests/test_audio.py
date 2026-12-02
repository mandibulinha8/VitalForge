import math
import struct
import wave
from pathlib import Path

from vital_generator.audio import analyze_wav


def write_sine(path: Path, frequency: float, *, stereo: bool = False) -> None:
    sample_rate = 8000
    samples = [
        int(16000 * math.sin(2 * math.pi * frequency * i / sample_rate)) for i in range(sample_rate)
    ]
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2 if stereo else 1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        if stereo:
            wav.writeframes(b"".join(struct.pack("<hh", value, -value) for value in samples))
        else:
            wav.writeframes(b"".join(struct.pack("<h", value) for value in samples))


def test_low_sine_has_sub_energy_and_low_centroid(tmp_path: Path) -> None:
    path = tmp_path / "sub.wav"
    write_sine(path, 80.0)
    features = analyze_wav(path)
    assert features["sub_energy"] > 0.9
    assert 75.0 < features["spectral_centroid_hz"] < 85.0
    assert features["duration_seconds"] == 1.0
    assert features["silent"] == 0
    assert "clipped_sample_fraction" in features
    assert "spectral_rolloff_85_hz" in features
    assert features["whistle_score"] >= 0.0


def test_out_of_phase_stereo_is_wide(tmp_path: Path) -> None:
    path = tmp_path / "wide.wav"
    write_sine(path, 440.0, stereo=True)
    features = analyze_wav(path)
    assert features["stereo_width"] > 1000.0


def test_high_sine_has_strong_whistle_score(tmp_path: Path) -> None:
    path = tmp_path / "whistle.wav"
    write_sine(path, 3000.0)
    features = analyze_wav(path)
    assert features["whistle_score"] > 0.12
