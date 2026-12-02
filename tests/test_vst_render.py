import json
import struct

from vital_generator.vst_render import vital_json_to_vstpreset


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
