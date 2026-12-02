import numpy as np

from vital_generator.oracle_model import build_layout, substitute_blocks


def _row(cutoff: float, level: float) -> dict:
    blocks = {
        "global": {"indexed": {"polyphony": 8}, "continuous": {"volume": 0.7}},
        "oscillators": {
            "indexed": {"osc_1_on": 1},
            "continuous": {"osc_1_level": level},
        },
        "filters": {
            "indexed": {"filter_1_on": 1},
            "continuous": {"filter_1_cutoff": cutoff},
        },
        "movement": {"indexed": {}, "continuous": {}, "structured": {"lfos": []}},
        "modulation": {"indexed": {}, "continuous": {}, "routes": []},
        "effects": {"indexed": {}, "continuous": {}},
        "resources": {"wavetables": [], "sample": {}},
    }
    return {
        "conditioning": {"text_embedding": [0.1, 0.2]},
        "hierarchy": {
            "metadata": {"synth_version": "1.5.5", "preset_name": "Test"},
            "blocks": blocks,
        },
    }


def test_substitution_changes_only_selected_block_and_stays_in_train_range() -> None:
    train = [_row(10.0, 0.2), _row(90.0, 0.8)]
    layout = build_layout(train)
    predictions = {
        block: np.zeros(len(layout["continuous"][block]), dtype=np.float32)
        for block in ("oscillators", "filters", "movement", "modulation", "effects")
    }
    predictions["filters"][:] = 2.0

    document = substitute_blocks(train[0], layout, predictions, 0, {"filters"})

    assert document["settings"]["filter_1_cutoff"] == 90.0
    assert document["settings"]["osc_1_level"] == 0.2
    assert document["settings"]["filter_1_on"] == 1
