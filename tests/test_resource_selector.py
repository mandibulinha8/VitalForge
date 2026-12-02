import json
from pathlib import Path

import pytest

from vital_generator.resource_selector import (
    project_resource_query,
    train_resource_selector,
)


def test_train_and_project_resource_query(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    catalog = {
        "format_version": 2,
        "embedding_source": "test-encoder",
        "wavetables": [
            {"id": "wave-a", "embedding": [1.0, 0.0]},
            {"id": "wave-b", "embedding": [0.0, 1.0]},
        ],
        "lfos": [
            {"id": "lfo-a", "embedding": [1.0, 0.0]},
            {"id": "lfo-b", "embedding": [0.0, 1.0]},
        ],
        "examples": [
            {"embedding": [1.0, 0.0], "tags": ["neuro"], "wavetable_ids": ["wave-a"], "lfo_ids": ["lfo-a"]},
            {"embedding": [0.0, 1.0], "tags": ["sub"], "wavetable_ids": ["wave-b"], "lfo_ids": ["lfo-b"]},
        ],
    }
    catalog_path = tmp_path / "resources.json"
    checkpoint = tmp_path / "selector.pt"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")

    losses = train_resource_selector(catalog_path, checkpoint, epochs=2, seed=7)
    projected, source = project_resource_query([1.0, 0.0], checkpoint, "wavetables")

    assert checkpoint.is_file()
    assert len(losses) == 2
    assert len(projected) == 2
    assert source == "test-encoder"
