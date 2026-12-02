from __future__ import annotations

import re

# Names and group suffixes marked ValueDetails::kIndexed in Vital's official
# tools/synth_parameters.cpp. Group entries are expanded by Vital with prefixes
# such as osc_1_, filter_2_, lfo_3_ and modulation_12_.
INDEXED_GLOBAL = {
    "bypass",
    "chorus_on",
    "chorus_sync",
    "chorus_tempo",
    "chorus_voices",
    "compressor_enabled_bands",
    "compressor_low_band_unused",
    "compressor_on",
    "delay_aux_sync",
    "delay_aux_tempo",
    "delay_on",
    "delay_style",
    "delay_sync",
    "delay_tempo",
    "distortion_filter_order",
    "distortion_on",
    "distortion_type",
    "effect_chain_order",
    "eq_band_mode",
    "eq_high_mode",
    "eq_low_mode",
    "eq_on",
    "flanger_on",
    "flanger_sync",
    "flanger_tempo",
    "legato",
    "midi_track",
    "mpe_enabled",
    "oversampling",
    "phaser_on",
    "phaser_sync",
    "phaser_tempo",
    "pitch_bend_range",
    "polyphony",
    "portamento_force",
    "portamento_scale",
    "reverb_on",
    "sample_bounce",
    "sample_destination",
    "sample_keytrack",
    "sample_loop",
    "sample_on",
    "sample_random_phase",
    "sample_transpose",
    "sample_transpose_quantize",
    "stereo_mode",
    "sub_direct_out",
    "sub_on",
    "sub_transpose",
    "sub_transpose_quantize",
    "sub_waveform",
    "view_spectrogram",
    "voice_override",
    "voice_priority",
    "voice_transpose",
}

INDEXED_GROUP_SUFFIXES = {
    "bipolar",
    "destination",
    "filter_input",
    "keytrack_transpose",
    "model",
    "on",
    "osc1_input",
    "osc2_input",
    "osc3_input",
    "sample_input",
    "smooth_interpolation",
    "smooth_mode",
    "spectral_morph_type",
    "spectral_unison",
    "stack_style",
    "stereo",
    "style",
    "sync",
    "sync_type",
    "tempo",
    "transpose",
    "transpose_quantize",
    "unison_voices",
    "view_2d",
}

GROUP_PARAMETER = re.compile(
    r"^(?:env|lfo|random|osc|filter|modulation)_(?:\d+|fx)_(.+)$"
)


def is_official_indexed(name: str) -> bool:
    if name in INDEXED_GLOBAL:
        return True
    match = GROUP_PARAMETER.match(name)
    return bool(match and match.group(1) in INDEXED_GROUP_SUFFIXES)


def module_for_parameter(name: str) -> str:
    match = re.match(r"^(osc_[123]|filter_(?:1|2|fx)|env_[1-6]|lfo_[1-8]|random_[1-4])_", name)
    if match:
        return match.group(1)
    if name.startswith("sample_"):
        return "sample"
    if name.startswith("modulation_"):
        return "modulation"
    for module in (
        "chorus",
        "compressor",
        "delay",
        "distortion",
        "eq",
        "flanger",
        "phaser",
        "reverb",
    ):
        if name.startswith(f"{module}_"):
            return f"effect_{module}"
    return "global"


def is_slot_modulation_parameter(name: str) -> bool:
    return bool(re.match(r"^modulation_\d+_(?:amount|bipolar|bypass|power|stereo)$", name))
