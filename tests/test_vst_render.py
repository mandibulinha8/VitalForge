import json
import struct
import wave
from pathlib import Path

import numpy as np

from vital_generator.vst_render import render_document, vital_json_to_vstpreset


def _template(document: dict[str, object]) -> bytes:
    payload = json.dumps(document, separators=(",", ":")).encode()
    prefix = bytearray(176)
    prefix[:4] = b"VstW"
    suffix = bytes(16) + b"JUCEPrivateData"
    size = len(prefix) + len(payload) + len(suffix)
    struct.pack_into(">I", prefix, 20, size - 24)
    struct.pack_into(">I", prefix, 172, len(payload) + len(suffix))
    component = bytes(prefix) + payload + suffix
    list_offset = 48 + len(component)
    header = bytearray(48)
    header[:4] = b"VST3"
    struct.pack_into("<q", header, 40, list_offset)
    chunks = b"List" + struct.pack("<i", 2)
    chunks += b"Comp" + struct.pack("<qq", 48, len(component))
    chunks += b"Cont" + struct.pack("<qq", list_offset, 0)
    return bytes(header) + component + chunks


def test_replaces_vital_json_and_updates_chunk_sizes() -> None:
    replacement = {"synth_version": "1.5.5", "preset_name": "Replacement", "settings": {}}
    output = vital_json_to_vstpreset(replacement, _template({"settings": {}}))
    list_offset = struct.unpack_from("<q", output, 40)[0]
    component_size = struct.unpack_from("<q", output, list_offset + 20)[0]
    component = output[48 : 48 + component_size]
    assert b'"preset_name":"Replacement"' in component
    assert struct.unpack_from(">I", component, 20)[0] == component_size - 24


class _FakePlugin:
    def __init__(self) -> None:
        self.preset_data = _template({"settings": {}})

    def __call__(self, _midi, **_kwargs):
        return np.full((2, 100), 2.0, dtype=np.float32)


def test_render_document_attenuates_without_hard_clipping(tmp_path: Path) -> None:
    output = tmp_path / "protected.wav"
    report = render_document(
        _FakePlugin(),
        {"synth_version": "1.5.5", "settings": {}},
        tmp_path / "source.vital",
        output,
        [{"midi_note": 36, "velocity": 100, "start": 0.0, "duration": 0.1}],
        sample_rate=1000,
        tail_seconds=0.0,
        target_peak_dbfs=-1.0,
    )

    with wave.open(str(output), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    assert report["peak_before_pcm_clip"] == 2.0
    assert report["applied_gain"] < 0.5
    assert np.max(np.abs(samples)) < 32767
