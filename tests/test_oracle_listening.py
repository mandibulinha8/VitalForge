import json
from pathlib import Path

from vital_generator.oracle_listening import score_oracle_listening


def test_score_oracle_listening_uses_absolute_criteria(tmp_path: Path) -> None:
    keys = [
        {"id": f"clip-{index:03d}", "condition": "filters"} for index in range(1, 21)
    ]
    (tmp_path / "answer-key.json").write_text(json.dumps(keys), encoding="utf-8")
    rows = [
        "| ID | Prompt | Audio | Quality | Prompt match | Silence | Severe clipping | Noise/whistle | Notes |",
        "|---|---|---|---:|---:|:---:|:---:|:---:|---|",
    ]
    rows.extend(
        f"| clip-{index:03d} | dark bass | listen | 7 | 7 |  |  |  | ok |"
        for index in range(1, 21)
    )
    (tmp_path / "LISTENING-01.md").write_text("\n".join(rows), encoding="utf-8")

    report = score_oracle_listening(tmp_path, tmp_path / "report.json")

    assert report["complete"] is True
    assert report["conditions"]["filters"]["passed"] is True
