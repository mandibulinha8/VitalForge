from __future__ import annotations

from typing import Any

TAG_PHRASES = {
    "reese": "Reese-style",
    "neuro": "neuro",
    "sub": "sub-focused",
    "growl": "growling",
    "foghorn": "foghorn-style",
    "dnb": "drum-and-bass",
    "wobble": "wobbling",
    "fm": "FM-influenced",
    "rave": "rave-oriented",
    "pluck": "plucky",
    "dark": "dark",
    "heavy": "heavy",
    "metallic": "metallic",
    "sci_fi": "sci-fi",
}

EFFECT_CONTROLS = {
    "chorus_on": "chorus",
    "compressor_on": "compression",
    "delay_on": "delay",
    "distortion_on": "distortion",
    "equalizer_on": "equalization",
    "filter_fx_on": "filter effects",
    "flanger_on": "flanging",
    "phaser_on": "phasing",
    "reverb_on": "reverb",
}


def _enabled(controls: dict[str, int | float], name: str) -> bool:
    return float(controls.get(name, 0.0)) > 0.5


def _join_words(words: list[str]) -> str:
    if not words:
        return ""
    if len(words) == 1:
        return words[0]
    return f"{', '.join(words[:-1])} and {words[-1]}"


def describe_preset(
    *,
    preset_name: str,
    labels: dict[str, Any],
    controls: dict[str, int | float],
    analysis: dict[str, Any],
) -> str:
    category = str(labels.get("category", "unknown")).lower()
    category_noun = {
        "bass": "bass preset",
        "lead": "lead preset",
        "pad": "pad preset",
        "keys": "keyboard preset",
        "pluck": "pluck preset",
        "sequence": "sequenced preset",
        "sfx": "sound-effect preset",
    }.get(category, "Vital preset")

    tags = [str(tag) for tag in labels.get("tags", [])]
    descriptors = [TAG_PHRASES[tag] for tag in tags if tag in TAG_PHRASES]
    descriptors = list(dict.fromkeys(descriptors))
    opening = f'"{preset_name}" is a'
    if descriptors:
        opening += f" {_join_words(descriptors)}"
    opening += f" {category_noun}."

    active_oscillators = sum(_enabled(controls, f"osc_{index}_on") for index in range(1, 4))
    active_modulations = int(analysis.get("active_modulation_count", 0))
    sample_active = bool(analysis.get("has_active_sample", False))
    sample_name = str(analysis.get("sample_name", "")).strip()

    architecture: list[str] = []
    if active_oscillators:
        architecture.append(
            f"{active_oscillators} active oscillator{'s' if active_oscillators != 1 else ''}"
        )
    if active_modulations:
        architecture.append(
            f"{active_modulations} active modulation route{'s' if active_modulations != 1 else ''}"
        )
    if sample_active:
        sample = (
            f'an active sample layer named "{sample_name}"'
            if sample_name
            else "an active sample layer"
        )
        architecture.append(sample)

    sentences = [opening]
    if architecture:
        sentences.append(f"It uses {_join_words(architecture)}.")

    effects = [effect for control, effect in EFFECT_CONTROLS.items() if _enabled(controls, control)]
    if effects:
        sentences.append(f"Enabled effects include {_join_words(effects)}.")

    return " ".join(sentences)
