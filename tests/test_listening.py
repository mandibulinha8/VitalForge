from __future__ import annotations

import json
from pathlib import Path

from vital_generator.listening import create_blind_listening_pack, summarize_listening


def test_create_blind_listening_pack_separates_answers(tmp_path: Path) -> None:
    benchmark = {
        "manifest": [
            {
                "path": "benchmark/sub/seed-42/example.vital",
                "subtype": "sub",
                "prompt": "a clean deep sub bass",
                "seed": 42,
            }
        ]
    }
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
    source_audio = tmp_path / "audio" / "sub" / "seed-42" / "example.wav"
    source_audio.parent.mkdir(parents=True)
    source_audio.write_bytes(b"wav fixture")

    result = create_blind_listening_pack(
        tmp_path / "audio", benchmark_path, tmp_path / "listening", seed=7
    )

    sheet = (tmp_path / "listening" / "LISTENING.md").read_text(encoding="utf-8")
    answers = json.loads(
        (tmp_path / "listening" / "answer-key.json").read_text(encoding="utf-8")
    )
    assert result["samples"] == 1
    assert "a clean deep sub bass" not in sheet
    assert "sub/seed-42" not in sheet
    assert (tmp_path / "listening" / "audio" / "S001.wav").exists()
    assert answers[0]["prompt"] == "a clean deep sub bass"
    assert answers[0]["subtype"] == "sub"


def test_summarize_listening_compares_human_and_clap(tmp_path: Path) -> None:
    sheet = tmp_path / "LISTENING.md"
    sheet.write_text(
        "| ID | Audio | Bass | Quality | Prompt match | Predicted subtype | Notes |\n"
        "|---|---|---:|---:|---:|---|---|\n"
        "| S001 | WAV | 4 | 3 | 2 | sub | ok |\n",
        encoding="utf-8",
    )
    answers = [{"id": "S001", "audio": "x.wav", "subtype": "sub", "prompt": "sub", "seed": 42}]
    clap = {
        "rows": [
            {
                "path": "benchmark/sub/seed-42/generated.vital",
                "subtype": "sub",
                "predicted_subtype": "neuro",
                "score": 0.2,
                "margin": -0.1,
            }
        ]
    }
    answer_path = tmp_path / "answers.json"
    clap_path = tmp_path / "clap.json"
    answer_path.write_text(json.dumps(answers), encoding="utf-8")
    clap_path.write_text(json.dumps(clap), encoding="utf-8")

    report = summarize_listening(sheet, answer_path, clap_path, tmp_path / "report.json")

    assert report["human_subtype_accuracy"] == 1.0
    assert report["clap_subtype_accuracy"] == 0.0
    assert report["mean_quality"] == 3.0
