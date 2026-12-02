from vital_generator.assisted_generate import assisted_row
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
