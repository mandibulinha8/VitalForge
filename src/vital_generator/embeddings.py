from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import numpy as np


def embed_text(
    text: str, *, base_url: str, model: str, timeout: float = 120.0
) -> list[float]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"
    endpoint += "/embeddings"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps({"model": model, "input": text}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        values = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
    except (OSError, urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError) as exc:
        raise RuntimeError(f"embedding request failed: {exc}") from exc
    norm = float(np.linalg.norm(values))
    if not len(values) or not np.isfinite(values).all() or norm == 0:
        raise RuntimeError("embedding server returned an invalid vector")
    return (values / norm).tolist()


def embedding_cache(records: list[dict[str, Any]], model: str) -> dict[str, list[float]]:
    source = f"embedding:{model}"
    return {
        str(record["content_hash"]): list(record["text_embedding"])
        for record in records
        if record.get("content_hash")
        and record.get("embedding_source") == source
        and record.get("text_embedding")
    }
