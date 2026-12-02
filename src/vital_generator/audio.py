from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


class AudioError(ValueError):
    """The WAV cannot be analyzed."""


def read_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioError(f"WAV ilegible: {exc}") from exc

    if channels not in (1, 2):
        raise AudioError(f"solo se admite mono o estéreo, no {channels} canales")
    if sample_width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise AudioError(f"PCM de {sample_width * 8} bits no soportado")
    if not samples.size:
        raise AudioError("el WAV no contiene muestras")
    return samples.reshape(-1, channels), sample_rate


def analyze_wav(path: Path) -> dict[str, float | int]:
    samples, sample_rate = read_pcm_wav(path)
    mono = samples.mean(axis=1)
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono**2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-12)))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-12)))
    clipped_fraction = float(np.mean(np.max(np.abs(samples), axis=1) >= 0.999))

    n_fft = min(65536, len(mono))
    segment = mono[:n_fft]
    window = np.hanning(n_fft)
    power = np.abs(np.fft.rfft(segment * window)) ** 2
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    total_power = float(power.sum()) or 1.0
    centroid_hz = float((frequencies * power).sum() / total_power)
    bandwidth_hz = float(
        np.sqrt((((frequencies - centroid_hz) ** 2) * power).sum() / total_power)
    )
    cumulative = np.cumsum(power)
    rolloff_index = min(int(np.searchsorted(cumulative, total_power * 0.85)), len(frequencies) - 1)
    rolloff_hz = float(frequencies[rolloff_index])
    positive_power = power[power > 0]
    spectral_flatness = (
        float(
            np.exp(np.mean(np.log(positive_power + 1e-24)))
            / (np.mean(positive_power) + 1e-24)
        )
        if positive_power.size
        else 0.0
    )

    frame_size = max(1, int(sample_rate * 0.02))
    usable = len(mono) - len(mono) % frame_size
    framed = mono[:usable].reshape(-1, frame_size) if usable else mono.reshape(1, -1)
    frame_rms = np.sqrt(np.mean(framed**2, axis=1))
    max_frame = float(frame_rms.max()) or 1.0
    attack_frames = np.flatnonzero(frame_rms >= max_frame * 0.9)
    attack_seconds = float(
        (attack_frames[0] if attack_frames.size else 0) * frame_size / sample_rate
    )
    movement = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-12))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))
    dynamic_range_db = float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10))

    stft_size = min(4096, len(mono))
    stft_hop = max(1, stft_size // 4)
    starts = range(0, max(len(mono) - stft_size + 1, 1), stft_hop)
    spectra = []
    stft_window = np.hanning(stft_size)
    for start in starts:
        frame = mono[start : start + stft_size]
        if len(frame) < stft_size:
            frame = np.pad(frame, (0, stft_size - len(frame)))
        spectra.append(np.abs(np.fft.rfft(frame * stft_window)) ** 2)
    spectrogram = np.stack(spectra, axis=1)
    frame_energy = spectrogram.sum(axis=0)
    active_frames = frame_energy > max(float(frame_energy.max()) * 1e-4, 1e-20)
    stft_frequencies = np.fft.rfftfreq(stft_size, d=1.0 / sample_rate)
    high_mask = stft_frequencies >= 1000.0
    whistle_score = 0.0
    whistle_peak_hz = 0.0
    whistle_persistence = 0.0
    if active_frames.any() and high_mask.any():
        active_spectrum = spectrogram[:, active_frames]
        high_spectrum = active_spectrum[high_mask]
        high_totals = high_spectrum.sum(axis=0)
        valid_high = high_totals > 1e-20
        if valid_high.any():
            high_spectrum = high_spectrum[:, valid_high]
            high_totals = high_totals[valid_high]
            dominance = high_spectrum.max(axis=0) / high_totals
            peak_indices = high_spectrum.argmax(axis=0)
            counts = np.bincount(peak_indices, minlength=high_spectrum.shape[0])
            persistent_index = int(counts.argmax())
            whistle_persistence = float(counts[persistent_index] / len(peak_indices))
            high_frequencies = stft_frequencies[high_mask]
            whistle_peak_hz = float(high_frequencies[persistent_index])
            high_ratio = high_totals / active_spectrum[:, valid_high].sum(axis=0)
            whistle_score = float(
                np.percentile(dominance, 90)
                * np.sqrt(whistle_persistence)
                * np.sqrt(np.median(high_ratio))
            )

    stereo_width = 0.0
    if samples.shape[1] == 2:
        mid = (samples[:, 0] + samples[:, 1]) * 0.5
        side = (samples[:, 0] - samples[:, 1]) * 0.5
        stereo_width = float(np.sqrt(np.mean(side**2)) / (np.sqrt(np.mean(mid**2)) + 1e-12))
        left, right = samples[:, 0], samples[:, 1]
        denominator = float(np.sqrt(np.sum(left**2) * np.sum(right**2)))
        stereo_correlation = float(np.sum(left * right) / denominator) if denominator else 0.0
    else:
        stereo_correlation = 1.0

    band_ratio = lambda low, high: float(
        power[(frequencies >= low) & (frequencies < high)].sum() / total_power
    )
    return {
        "sample_rate": sample_rate,
        "duration_seconds": len(mono) / sample_rate,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "peak": peak,
        "peak_dbfs": peak_dbfs,
        "clipped_sample_fraction": clipped_fraction,
        "silent": int(rms < 1e-4),
        "crest_factor": peak / (rms + 1e-12),
        "spectral_centroid_hz": centroid_hz,
        "spectral_bandwidth_hz": bandwidth_hz,
        "spectral_rolloff_85_hz": rolloff_hz,
        "spectral_flatness": spectral_flatness,
        "brightness": centroid_hz / (sample_rate * 0.5),
        "sub_energy": band_ratio(20.0, 120.0),
        "bass_energy": band_ratio(20.0, 250.0),
        "high_energy": band_ratio(2000.0, sample_rate * 0.5 + 1.0),
        "attack_seconds": attack_seconds,
        "movement": movement,
        "dynamic_range_db": dynamic_range_db,
        "stereo_width": stereo_width,
        "stereo_correlation": stereo_correlation,
        "whistle_score": whistle_score,
        "whistle_peak_hz": whistle_peak_hz,
        "whistle_persistence": whistle_persistence,
    }
