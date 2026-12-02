from __future__ import annotations

import re
import unicodedata

TAG_ALIASES: dict[str, tuple[str, ...]] = {
    "bass": ("bass", "bs ", "bajo"),
    "reese": ("reese", "reeser"),
    "neuro": ("neuro", "neurofunk", "neurostep"),
    "sub": ("sub", "subbass"),
    "growl": ("growl", "growly"),
    "foghorn": ("foghorn", "fog horn"),
    "dnb": ("dnb", "drum n bass", "drum and bass", "jungle"),
    "wobble": ("wobble", "wub"),
    "fm": (" fm ", "fm-", "fm_"),
    "rave": ("rave",),
    "pluck": ("pluck", "pluck bass"),
    "lead": ("lead", "ld "),
    "pad": ("pad",),
    "keys": ("keys", "key "),
    "sequence": ("sequence", "seq "),
    "dark": ("dark", "doom"),
    "heavy": ("heavy", "powerful", "filth", "disgusting"),
    "metallic": ("metal", "metallic", "plate"),
    "sci_fi": ("sci-fi", "scifi", "laser", "lazer"),
}


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    value = re.sub(r"[_()\[\]{}./\\-]+", " ", value.lower())
    return " " + re.sub(r"\s+", " ", value).strip() + " "


def infer_labels(
    *, relative_path: str, preset_name: str, preset_style: str = "", comments: str = ""
) -> dict[str, object]:
    text = normalize_text(f"{relative_path} {preset_name} {preset_style} {comments}")
    tags = sorted(
        tag for tag, aliases in TAG_ALIASES.items() if any(alias in text for alias in aliases)
    )

    style = normalize_text(preset_style).strip()
    if style:
        category = style.lower()
        source = "preset_style"
    else:
        category = next(
            (tag for tag in ("bass", "lead", "pad", "keys", "pluck", "sequence") if tag in tags),
            "unknown",
        )
        source = "filename_heuristic" if category != "unknown" else "unknown"

    # Bass subtypes imply the broad category even when the word "bass" is absent.
    if category == "unknown" and set(tags) & {"reese", "neuro", "sub", "growl", "foghorn", "dnb"}:
        category = "bass"
        source = "filename_heuristic"
    return {"category": category, "tags": tags, "category_source": source}
