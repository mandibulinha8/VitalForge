from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import embed_text
from .labels import TAG_ALIASES, infer_labels, normalize_text
from .ml_features import BASS_SUBTYPES
from .pipeline import read_jsonl
from .splits import family_name


def _subtypes(record: dict[str, Any]) -> set[str]:
    tags = set(record.get("labels", {}).get("tags", []))
    text = normalize_text(str(record.get("description", "")))
    tags.update(
        subtype
        for subtype in BASS_SUBTYPES
        if any(normalize_text(alias).strip() in text for alias in TAG_ALIASES[subtype])
    )
    return tags & set(BASS_SUBTYPES)


def select_bases(
    records: list[dict[str, Any]],
    query_embedding: list[float] | np.ndarray,
    *,
    prompt: str,
    count: int = 5,
) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    query = np.asarray(query_embedding, dtype=np.float32)
    query /= max(float(np.linalg.norm(query)), 1e-12)
    requested = set(
        infer_labels(relative_path="", preset_name=prompt).get("tags", [])
    ) & set(BASS_SUBTYPES)
    candidates = []
    for record in records:
        embedding = np.asarray(record.get("text_embedding", []), dtype=np.float32)
        if embedding.shape != query.shape:
            continue
        similarity = float(np.dot(query, embedding) / max(float(np.linalg.norm(embedding)), 1e-12))
        subtypes = _subtypes(record)
        subtype_match = not requested or bool(requested & subtypes)
        candidates.append(
            {
                "record": record,
                "embedding": embedding,
                "semantic_similarity": similarity,
                "subtypes": sorted(subtypes),
                "subtype_match": subtype_match,
                "retrieval_score": similarity + (0.05 if subtype_match and requested else 0.0),
            }
        )
    matching = [item for item in candidates if item["subtype_match"]]
    pool = matching if len(matching) >= count else candidates
    pool.sort(key=lambda item: item["retrieval_score"], reverse=True)

    selected = []
    used_families: set[str] = set()
    used_content: set[str] = set()
    used_parameters: set[str] = set()
    while pool and len(selected) < count:
        best = None
        best_mmr = -float("inf")
        for item in pool:
            record = item["record"]
            family = family_name(record)
            content = str(record.get("content_hash", ""))
            parameters = str(record.get("parameter_hash", ""))
            if (
                family in used_families
                or (content and content in used_content)
                or (parameters and parameters in used_parameters)
            ):
                continue
            redundancy = max(
                (
                    float(np.dot(item["embedding"], other["embedding"]))
                    for other in selected
                ),
                default=0.0,
            )
            # After the strongest match, slightly favor novelty over redundancy.
            mmr = 0.45 * item["retrieval_score"] - 0.55 * redundancy
            if mmr > best_mmr:
                best, best_mmr = item, mmr
        if best is None:
            break
        best["mmr_score"] = best_mmr
        selected.append(best)
        record = best["record"]
        used_families.add(family_name(record))
        if record.get("content_hash"):
            used_content.add(str(record["content_hash"]))
        if record.get("parameter_hash"):
            used_parameters.add(str(record["parameter_hash"]))
        pool.remove(best)
    return selected


def retrieve_bases(
    prompt: str,
    dataset: Path,
    output: Path,
    *,
    count: int,
    embedding_base_url: str,
    embedding_model: str,
) -> dict[str, Any]:
    records = read_jsonl(dataset)
    query = embed_text(prompt, base_url=embedding_base_url, model=embedding_model)
    selected = select_bases(records, query, prompt=prompt, count=count)
    results = []
    for rank, item in enumerate(selected, start=1):
        record = item["record"]
        results.append(
            {
                "rank": rank,
                "relative_path": record["relative_path"],
                "preset_name": record["preset_name"],
                "description": record["description"],
                "family": family_name(record),
                "content_hash": record.get("content_hash"),
                "parameter_hash": record.get("parameter_hash"),
                "subtypes": item["subtypes"],
                "subtype_match": item["subtype_match"],
                "semantic_similarity": item["semantic_similarity"],
                "retrieval_score": item["retrieval_score"],
                "mmr_score": item["mmr_score"],
                "provenance": record.get("provenance", {}),
            }
        )
    report = {
        "format_version": 1,
        "prompt": prompt,
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "embedding_source": f"embedding:{embedding_model}",
        "requested": count,
        "returned": len(results),
        "deduplication": ["family", "content_hash", "parameter_hash"],
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
