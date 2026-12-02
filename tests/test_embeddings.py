import io
import json
from unittest.mock import patch

import numpy as np

from vital_generator.embeddings import embed_text, embedding_cache


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def test_embed_text_normalizes_openai_response() -> None:
    payload = json.dumps({"data": [{"embedding": [3.0, 4.0]}]}).encode()
    with patch("urllib.request.urlopen", return_value=Response(payload)):
        vector = embed_text("dark bass", base_url="http://localhost:8081", model="embed")
    assert np.allclose(vector, [0.6, 0.8])


def test_embedding_cache_requires_same_model() -> None:
    records = [
        {
            "content_hash": "a",
            "text_embedding": [1.0, 0.0],
            "embedding_source": "embedding:model-a",
        }
    ]
    assert embedding_cache(records, "model-a") == {"a": [1.0, 0.0]}
    assert embedding_cache(records, "model-b") == {}
