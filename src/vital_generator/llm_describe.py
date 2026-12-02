from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

CAPTION_VERSION = "sonic-v2"

SYSTEM_PROMPT = """You caption synthesizer sounds in concise, natural English, as a musician
describing what a preset sounds and feels like. Use the preset name as a semantic clue and use the
supplied category, tags, and measured audio qualities. Produce one short sentence suitable for a
text-conditioned generative model, such as: "A dark, aggressive neuro bass with a metallic growl
and animated movement."

Describe sonic character only: timbre, weight, brightness, texture, movement, space, mood, genre,
and musical use when supported. Never discuss oscillators, modulation routes, samples, effects,
parameters, architecture, signal chains, settings, filenames, JSON, confidence, or missing data.
Never count technical components. Do not infer one genre from another (DnB does not imply dubstep).
Do not claim that a feature is absent. Return JSON only with exactly one key named description."""

GROUNDED_TERMS = {
    "dubstep": "dubstep",
    "foghorn": "foghorn",
    "drum-and-bass": "dnb",
    "dnb": "dnb",
    "house": "house",
    "neuro": "neuro",
    "rave": "rave",
    "reese": "reese",
    "techno": "techno",
}

ABSENCE_PHRASES = (
    "does not include",
    "doesn't include",
    "no active",
    "no effects",
    "no modulation",
    "no sample",
    "without effects",
    "without modulation",
    "without sample",
)

TECHNICAL_PHRASES = (
    "active oscillator",
    "architecture",
    "effect chain",
    "modulation route",
    "sample layer",
    "signal chain",
)


def facts_for_description(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "preset_name": record.get("preset_name", ""),
        "category": record.get("labels", {}).get("category", "unknown"),
        "tags": record.get("labels", {}).get("tags", []),
        "audio_features": record.get("audio_features"),
    }


def sonic_fallback(record: dict[str, Any]) -> str:
    labels = record.get("labels", {})
    category = str(labels.get("category", "sound"))
    if category == "unknown":
        category = "synth sound"
    tags = [str(tag).replace("_", "-") for tag in labels.get("tags", []) if tag != category]
    qualities = ", ".join(tags)
    return f"A {qualities + ' ' if qualities else ''}{category} sound."


def describe_with_openai_compatible(
    record: dict[str, Any], *, base_url: str, model: str, timeout: float = 120.0
) -> str:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"
    endpoint += "/chat/completions"
    body = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(facts_for_description(record), ensure_ascii=False),
            },
        ],
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"local LLM request failed: {exc}") from exc
    try:
        content = payload["choices"][0]["message"]["content"]
        description = json.loads(content)["description"].strip()
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("local LLM returned an invalid response") from exc
    if not description:
        raise RuntimeError("local LLM returned an empty description")
    validate_grounding(description, record)
    return description


def validate_grounding(description: str, record: dict[str, Any]) -> None:
    tags = set(record.get("labels", {}).get("tags", []))
    lowered = description.lower()
    unsupported = sorted(
        term
        for term, required_tag in GROUNDED_TERMS.items()
        if term in lowered and required_tag not in tags
    )
    if unsupported:
        raise RuntimeError(f"local LLM invented unsupported terms: {', '.join(unsupported)}")
    forbidden_absence = sorted(phrase for phrase in ABSENCE_PHRASES if phrase in lowered)
    if forbidden_absence:
        raise RuntimeError(f"local LLM described absent features: {', '.join(forbidden_absence)}")
    technical = sorted(phrase for phrase in TECHNICAL_PHRASES if phrase in lowered)
    if technical:
        raise RuntimeError(f"local LLM used technical language: {', '.join(technical)}")


def describe_dataset(
    records: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    limit: int | None = None,
    match: str | None = None,
    cache_records: list[dict[str, Any]] | None = None,
    timeout: float = 120.0,
    on_progress: Callable[[list[dict[str, Any]], list[dict[str, str]]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    expected_source = f"local_llm:{CAPTION_VERSION}:{model}"
    cache = {
        record.get("content_hash"): record
        for record in (cache_records or [])
        if record.get("content_hash")
        and record.get("description")
        and record.get("description_source") == expected_source
    }
    selected = records
    if match:
        needle = match.casefold()
        selected = [
            record
            for record in selected
            if needle in str(record.get("preset_name", "")).casefold()
            or needle in str(record.get("relative_path", "")).casefold()
        ]
    if limit is not None:
        selected = selected[:limit]
    reused = 0
    for index, record in enumerate(selected, start=1):
        cached = cache.get(record.get("content_hash"))
        if cached is not None:
            record["description"] = cached["description"]
            record["description_source"] = cached["description_source"]
            reused += 1
            print(
                f"[{index}/{len(selected)}] cached: {record.get('preset_name', '')}"
                f" -> {record['description']}"
            )
            if on_progress is not None:
                on_progress(records, errors)
            continue
        try:
            record["description"] = describe_with_openai_compatible(
                record, base_url=base_url, model=model, timeout=timeout
            )
            record["description_source"] = expected_source
            print(
                f"[{index}/{len(selected)}] {record.get('preset_name', '')}"
                f" -> {record['description']}"
            )
        except RuntimeError as exc:
            errors.append({"path": record.get("relative_path", ""), "error": str(exc)})
            record["description"] = sonic_fallback(record)
            record["description_source"] = "template_fallback"
            print(
                f"[{index}/{len(selected)}] fallback: {record.get('preset_name', '')}"
                f" -> {record['description']}"
            )
        if on_progress is not None:
            on_progress(records, errors)
    if reused:
        print(f"reused {reused} cached descriptions")
    return records, errors
