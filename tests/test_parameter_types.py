from vital_generator.parameter_types import is_official_indexed, module_for_parameter


def test_official_indexed_parameter_groups() -> None:
    assert is_official_indexed("osc_1_transpose")
    assert is_official_indexed("filter_2_model")
    assert is_official_indexed("lfo_4_sync")
    assert is_official_indexed("distortion_type")
    assert not is_official_indexed("osc_1_level")
    assert not is_official_indexed("filter_1_cutoff")


def test_parameter_modules() -> None:
    assert module_for_parameter("osc_2_level") == "osc_2"
    assert module_for_parameter("filter_fx_cutoff") == "filter_fx"
    assert module_for_parameter("reverb_decay_time") == "effect_reverb"
