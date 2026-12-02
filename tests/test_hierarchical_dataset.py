import json
from pathlib import Path

import pytest

from vital_generator.hierarchical_dataset import (
    decompose_document,
    export_hierarchical_dataset,
    reconstruct_document,
)
from vital_generator.preset import load_preset


def _document(name: str, cutoff: float = 50.0) -> dict:
    return {
        "author": "test",
        "preset_name": name,
        "synth_version": "1.5.5",
        "settings": {
            "polyphony": 8.0,
            "volume": 0.7,
            "osc_1_on": 1.0,
            "osc_1_level": 0.8,
            "filter_1_on": 1.0,
            "filter_1_cutoff": cutoff,
            "env_1_attack": 0.1,
            "lfo_1_sync": 1.0,
            "distortion_on": 1.0,
            "distortion_drive": 2.0,
            "modulation_1_amount": 0.4,
            "modulations": [{"source": "lfo_1", "destination": "filter_1_cutoff"}],
            "wavetables": [{"name": "Basic Shapes", "groups": []}],
            "sample": {"name": "", "length": 0},
            "custom_warps": [],
            "lfos": [{"name": "Triangle", "points": [0.0, 1.0]}],
            "random_values": [0.25],
        },
    }


def _write_preset(root: Path, relative: str, document: dict) -> dict:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    parsed = load_preset(path)
    return {
        "relative_path": relative,
        "preset_name": document["preset_name"],
        "content_hash": parsed.content_hash,
        "parameter_hash": parsed.parameter_hash,
        "description": f"A {document['preset_name']} bass.",
        "labels": {"category": "bass", "tags": []},
        "text_embedding": [0.1, 0.2],
    }


def test_hierarchy_is_lossless_and_assigns_blocks() -> None:
    document = _document("Neuro")
    hierarchy = decompose_document(document)

    assert reconstruct_document(hierarchy) == document
    blocks = hierarchy["blocks"]
    assert blocks["oscillators"]["indexed"]["osc_1_on"] == 1.0
    assert blocks["filters"]["continuous"]["filter_1_cutoff"] == 50.0
    assert blocks["movement"]["structured"]["lfos"][0]["name"] == "Triangle"
    assert blocks["modulation"]["routes"][0]["source"] == "lfo_1"
    assert blocks["resources"]["wavetables"][0]["name"] == "Basic Shapes"


def test_export_preserves_splits_and_builds_train_only_constraints(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    splits = tmp_path / "splits"
    output = tmp_path / "hierarchical"
    splits.mkdir()
    rows = {
        "train": [_write_preset(raw, "train.vital", _document("Train", 10.0))],
        "validation": [_write_preset(raw, "validation.vital", _document("Validation", 70.0))],
        "test": [_write_preset(raw, "test.vital", _document("Test", 90.0))],
    }
    for split, records in rows.items():
        (splits / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )

    manifest = export_hierarchical_dataset(splits, raw, output)

    assert manifest["rows"] == {"train": 1, "validation": 1, "test": 1}
    assert manifest["lossless_reconstructions"] == 3
    exported = json.loads((output / "validation.jsonl").read_text(encoding="utf-8"))
    assert exported["identity"]["split"] == "validation"
    constraints = json.loads((output / "train-constraints.json").read_text(encoding="utf-8"))
    cutoff = constraints["blocks"]["filters"]["continuous"]["filter_1_cutoff"]
    assert cutoff == {"min": 10.0, "max": 10.0, "count": 1}


def test_export_rejects_split_leakage(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    splits = tmp_path / "splits"
    splits.mkdir()
    shared = _write_preset(raw, "shared.vital", _document("Shared"))
    for split in ("train", "validation", "test"):
        (splits / f"{split}.jsonl").write_text(json.dumps(shared) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="split leakage"):
        export_hierarchical_dataset(splits, raw, tmp_path / "output")
