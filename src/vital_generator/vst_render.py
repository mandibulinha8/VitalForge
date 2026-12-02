from __future__ import annotations

import json
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np


def vital_json_to_vstpreset(document: dict[str, Any], template: bytes) -> bytes:
    if template[:4] != b"VST3":
        raise ValueError("template is not a VST3 preset container")
    list_offset = struct.unpack_from("<q", template, 40)[0]
    if template[list_offset : list_offset + 4] != b"List":
        raise ValueError("VST3 preset has no chunk list")
    count = struct.unpack_from("<i", template, list_offset + 4)[0]
    chunks = {}
    for index in range(count):
        position = list_offset + 8 + index * 20
        chunk_id = template[position : position + 4]
        offset, size = struct.unpack_from("<qq", template, position + 4)
        chunks[chunk_id] = template[offset : offset + size]
    component = chunks.get(b"Comp")
    if component is None:
        raise ValueError("VST3 preset has no component state")
    json_start = component.find(b"{")
    if json_start < 176:
        raise ValueError("Vital JSON state was not found in the VST3 component")
    decoded = component[json_start:].decode("utf-8", errors="replace")
    _, character_end = json.JSONDecoder().raw_decode(decoded)
    byte_end = len(decoded[:character_end].encode("utf-8"))
    suffix = component[json_start + byte_end :]
    payload = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    prefix = bytearray(component[:json_start])
    new_component_size = len(prefix) + len(payload) + len(suffix)
    struct.pack_into(">I", prefix, 20, new_component_size - 24)
    struct.pack_into(">I", prefix, 172, len(payload) + len(suffix))
    new_component = bytes(prefix) + payload + suffix

    header = bytearray(template[:48])
    new_list_offset = 48 + len(new_component)
    struct.pack_into("<q", header, 40, new_list_offset)
    entries = [(b"Comp", 48, len(new_component)), (b"Cont", new_list_offset, 0)]
    chunk_list = b"List" + struct.pack("<i", len(entries))
    for chunk_id, offset, size in entries:
        chunk_list += chunk_id + struct.pack("<qq", offset, size)
    return bytes(header) + new_component + chunk_list


def render_preset(
    preset_path: Path,
    output_path: Path,
    plugin_path: Path,
    events: list[dict[str, Any]],
    *,
    sample_rate: int = 48000,
    tail_seconds: float = 2.0,
    target_peak_dbfs: float = -1.0,
) -> dict[str, Any]:
    try:
        from pedalboard import load_plugin
    except ImportError as exc:
        raise RuntimeError('rendering requires: pip install -e ".[audio]"') from exc
    plugin = load_plugin(str(plugin_path), initialization_timeout=30)
    if not plugin.is_instrument:
        raise RuntimeError(f"plugin is not an instrument: {plugin_path}")
    document = json.loads(preset_path.read_text(encoding="utf-8-sig"))
    return render_document(
        plugin,
        document,
        preset_path,
        output_path,
        events,
        sample_rate=sample_rate,
        tail_seconds=tail_seconds,
        target_peak_dbfs=target_peak_dbfs,
    )


def render_document(
    plugin: Any,
    document: dict[str, Any],
    preset_path: Path,
    output_path: Path,
    events: list[dict[str, Any]],
    *,
    sample_rate: int = 48000,
    tail_seconds: float = 2.0,
    target_peak_dbfs: float = -1.0,
    template_data: bytes | None = None,
) -> dict[str, Any]:
    plugin.preset_data = vital_json_to_vstpreset(
        document, template_data if template_data is not None else plugin.preset_data
    )
    midi = []
    end = 0.0
    for event in events:
        note = int(event["midi_note"])
        velocity = int(event["velocity"])
        start = float(event["start"])
        stop = start + float(event["duration"])
        midi.extend([([0x90, note, velocity], start), ([0x80, note, 0], stop)])
        end = max(end, stop)
    duration = end + tail_seconds
    audio = plugin(
        midi,
        duration=duration,
        sample_rate=sample_rate,
        num_channels=2,
        reset=True,
    )
    peak = float(np.max(np.abs(audio)))
    target_peak = float(10.0 ** (target_peak_dbfs / 20.0))
    gain = min(1.0, target_peak / peak) if peak > 0 else 1.0
    protected_audio = audio * gain
    pcm = np.clip(protected_audio.T, -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype("<i2")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())
    return {
        "preset": str(preset_path),
        "output_wav": str(output_path),
        "sample_rate": sample_rate,
        "duration_seconds": duration,
        "peak_before_pcm_clip": peak,
        "target_peak_dbfs": target_peak_dbfs,
        "applied_gain": gain,
        "attenuation_db": float(20.0 * np.log10(max(gain, 1e-12))),
    }


def render_plan(plan_path: Path, preset_root: Path, plugin_path: Path) -> list[dict[str, Any]]:
    plan = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines() if line]
    results = []
    for index, item in enumerate(plan, start=1):
        result = render_preset(
            preset_root / item["preset"],
            Path(item["output_wav"]),
            plugin_path,
            item["events"],
            sample_rate=int(item.get("sample_rate", 48000)),
            tail_seconds=float(item.get("tail_seconds", 2.0)),
        )
        results.append(result)
        print(f"[{index}/{len(plan)}] rendered: {item['preset']}")
    return results


def analyze_audio_folder(root: Path, output: Path) -> dict[str, Any]:
    from .audio import AudioError, analyze_wav

    results = []
    errors = []
    for path in sorted(root.rglob("*.wav")):
        try:
            results.append({"path": str(path), "features": analyze_wav(path)})
        except AudioError as exc:
            errors.append({"path": str(path), "error": str(exc)})
    report = {
        "root": str(root),
        "files": len(results) + len(errors),
        "analyzed": len(results),
        "errors": errors,
        "silent": sum(item["features"]["silent"] for item in results),
        "clipped": sum(item["features"]["clipped_sample_fraction"] > 0.001 for item in results),
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
