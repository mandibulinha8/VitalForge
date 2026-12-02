from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .cvae import build_model, require_torch
from .embeddings import embed_text
from .ml_features import decode_features, prompt_condition
from .resource_selector import project_resource_query
from .resources import apply_structural_resources, select_resource_entries


def generate(
    prompt: str,
    checkpoint: Path,
    profile_path: Path,
    template_root: Path,
    output: Path,
    *,
    count: int,
    temperature: float,
    embedding_base_url: str,
    embedding_model: str,
    seed: int | None = None,
    guidance: float = 1.0,
    resources: Path | None = None,
    resource_selector: Path | None = None,
) -> list[Path]:
    torch = require_torch()
    if seed is not None:
        torch.manual_seed(seed)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if profile.get("format_version") != 4 or saved.get("model_version") not in {5, 6, 7, 8, 9}:
        raise RuntimeError(
            "This profile/checkpoint uses the old model format; run ml-prepare and ml-train again."
        )
    model = build_model(
        saved["feature_dim"],
        saved["condition_dim"],
        saved["latent_dim"],
        label_dim=saved.get("label_dim", 0),
        categorical_groups=[tuple(item) for item in saved["categorical_groups"]],
        module_sizes=list(saved["module_sizes"]),
        semantic_dim=saved.get("semantic_dim", 0),
        subtype_dim=saved.get("subtype_dim", 0),
    )
    model.load_state_dict(saved["state_dict"], strict=saved.get("model_version") in {6, 7, 8, 9})
    model.eval()
    embedding = embed_text(
        prompt, base_url=embedding_base_url, model=embedding_model
    )
    if profile.get("embedding_source") != f"embedding:{embedding_model}":
        raise RuntimeError("generation must use the same embedding model as ml-embed")
    condition = torch.from_numpy(prompt_condition(prompt, profile, embedding)).unsqueeze(0)
    wavetable_choices = None
    lfo_choices = None
    if resources is not None:
        catalog = json.loads(resources.read_text(encoding="utf-8"))
        if catalog.get("embedding_source") != f"embedding:{embedding_model}":
            raise RuntimeError("resource catalog uses a different embedding model")
        wavetable_query = embedding
        lfo_query = embedding
        if resource_selector is not None:
            wavetable_query, selector_source = project_resource_query(
                embedding, resource_selector, "wavetables"
            )
            lfo_query, lfo_source = project_resource_query(
                embedding, resource_selector, "lfos"
            )
            expected_source = f"embedding:{embedding_model}"
            if selector_source != expected_source or lfo_source != expected_source:
                raise RuntimeError("resource selector uses a different embedding model")
        wavetable_choices = select_resource_entries(
            catalog["wavetables"], wavetable_query, count=count * 3, seed=seed
        )
        lfo_choices = select_resource_entries(
            catalog["lfos"],
            lfo_query,
            count=count * 8,
            seed=None if seed is None else seed + 1,
        )
    with torch.no_grad():
        vectors = model.generate(condition, count, temperature, guidance).numpy()
    template = json.loads(
        (template_root / profile["template_relative_path"]).read_text(encoding="utf-8-sig")
    )
    outputs = []
    output.mkdir(parents=True, exist_ok=True)
    for index, vector in enumerate(vectors, start=1):
        controls, modulations = decode_features(np.asarray(vector), profile)
        route_documents = [
            {"source": item["source"], "destination": item["destination"]}
            for item in modulations
        ]
        route_documents.extend(
            {"source": "", "destination": ""} for _ in range(64 - len(route_documents))
        )
        document = json.loads(json.dumps(template))
        structured = {
            key: value
            for key, value in document["settings"].items()
            if not isinstance(value, (int, float))
        }
        settings = {**controls, **structured, "modulations": route_documents}
        for slot in range(1, 65):
            settings[f"modulation_{slot}_amount"] = (
                modulations[slot - 1]["amount"] if slot <= len(modulations) else 0.0
            )
        document["settings"] = settings
        if wavetable_choices is not None and lfo_choices is not None:
            wavetable_start = (index - 1) * 3
            lfo_start = (index - 1) * 8
            apply_structural_resources(
                document,
                wavetable_choices[wavetable_start : wavetable_start + 3],
                lfo_choices[lfo_start : lfo_start + 8],
                template_root,
            )
        document["preset_name"] = f"Generated {index}"
        document["comments"] = f"Generated from: {prompt}"
        path = output / f"generated-{index:03d}.vital"
        path.write_text(
            json.dumps(document, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        outputs.append(path)
    return outputs
