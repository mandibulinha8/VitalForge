from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def evaluate_similarity_matrix(
    similarities: np.ndarray, expected: list[int]
) -> dict[str, Any]:
    predictions = similarities.argmax(axis=1)
    rows = []
    margins = []
    for index, target in enumerate(expected):
        others = np.delete(similarities[index], target)
        margin = float(similarities[index, target] - others.max())
        margins.append(margin)
        rows.append(
            {
                "expected": int(target),
                "predicted": int(predictions[index]),
                "score": float(similarities[index, target]),
                "margin": margin,
            }
        )
    return {
        "top1_accuracy": float(np.mean(predictions == np.asarray(expected))),
        "mean_margin": float(np.mean(margins)),
        "positive_margins": sum(margin > 0 for margin in margins),
        "rows": rows,
    }


def evaluate_clap(
    audio_root: Path,
    benchmark_path: Path,
    output: Path,
    *,
    model_name: str = "laion/clap-htsat-unfused",
) -> dict[str, Any]:
    try:
        import librosa
        import torch
        from transformers import AutoProcessor, ClapModel
    except ImportError as exc:
        raise RuntimeError('CLAP evaluation requires: pip install -e ".[audio-eval]"') from exc
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    subtype_names = list(benchmark["prompts"])
    prompts = [benchmark["prompts"][name] for name in subtype_names]
    audio_arrays = []
    manifest = benchmark["manifest"]
    for item in manifest:
        preset_path = Path(item["path"])
        relative = Path(*preset_path.parts[1:]).with_suffix(".wav")
        audio, _ = librosa.load(audio_root / relative, sr=48000, mono=True)
        audio_arrays.append(audio)
    processor = AutoProcessor.from_pretrained(model_name)
    model = ClapModel.from_pretrained(model_name)
    model.eval()
    with torch.no_grad():
        audio_inputs = processor(
            audio=audio_arrays, sampling_rate=48000, return_tensors="pt", padding=True
        )
        text_inputs = processor(text=prompts, return_tensors="pt", padding=True)
        audio_embeddings = model.get_audio_features(**audio_inputs)
        text_embeddings = model.get_text_features(**text_inputs)
        audio_embeddings = torch.nn.functional.normalize(audio_embeddings, dim=1)
        text_embeddings = torch.nn.functional.normalize(text_embeddings, dim=1)
        similarities = (audio_embeddings @ text_embeddings.T).cpu().numpy()
    expected = [subtype_names.index(item["subtype"]) for item in manifest]
    metrics = evaluate_similarity_matrix(similarities, expected)
    for row, item in zip(metrics["rows"], manifest):
        row.update(
            {
                "path": item["path"],
                "subtype": item["subtype"],
                "predicted_subtype": subtype_names[row["predicted"]],
            }
        )
    report = {
        "model": model_name,
        "subtypes": subtype_names,
        **metrics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
