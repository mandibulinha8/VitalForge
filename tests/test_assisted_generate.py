from pathlib import Path

from vital_generator.assisted_generate import (
    assisted_row,
    choose_random_base,
    choose_random_bases,
)
from vital_generator.hierarchical_dataset import reconstruct_document


def test_assisted_row_wraps_arbitrary_prompt_and_lossless_base() -> None:
    document = {
        "synth_version": "1.5.5",
        "preset_name": "Base",
        "settings": {
            "osc_1_on": 1.0,
            "osc_1_level": 0.8,
            "filter_1_cutoff": 40.0,
            "modulations": [],
            "wavetables": [],
            "lfos": [],
            "sample": {},
            "custom_warps": [],
            "random_values": [],
        },
    }

    row = assisted_row(document, "dark metallic bass", [0.1, 0.2])

    assert row["conditioning"]["description"] == "dark metallic bass"
    assert row["conditioning"]["text_embedding"] == [0.1, 0.2]
    assert reconstruct_document(row["hierarchy"]) == document


def test_random_base_only_selects_bass_presets_and_is_reproducible(tmp_path: Path) -> None:
    for name in ("BASS_First.vital", "REESE_Second.vital", "PAD_Ignored.vital"):
        (tmp_path / name).write_text("{}", encoding="utf-8")

    first = choose_random_base(tmp_path, seed=7)
    second = choose_random_base(tmp_path, seed=7)

    assert first == second
    assert first.name in {"BASS_First.vital", "REESE_Second.vital"}

    selected = choose_random_bases(tmp_path, count=2, seed=7)
    assert len(selected) == 2
    assert len(set(selected)) == 2
