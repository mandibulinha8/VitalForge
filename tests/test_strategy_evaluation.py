import json
from pathlib import Path

from vital_generator.strategy_evaluation import prepare_strategy_comparison


def test_strategy_pack_uses_clean_best_mutations(tmp_path: Path) -> None:
    source = tmp_path / "source.vital"
    source.write_text("{}", encoding="utf-8")
    candidates = []
    for intensity in ("soft", "medium", "strong"):
        for index, quality in enumerate((0.2, 0.9, 0.5), start=1):
            path = tmp_path / intensity / f"{index}.vital"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
            candidates.append(
                {
                    "preset": str(path),
                    "quality_score": quality,
                    "novelty_distance": quality / 100,
                    "rejection_reasons": [],
                }
            )
    mutation_report = tmp_path / "mutations.json"
    mutation_report.write_text(json.dumps({"candidates": candidates}), encoding="utf-8")
    cvae_root = tmp_path / "cvae"
    cvae_root.mkdir()
    for index in range(2):
        (cvae_root / f"{index}.vital").write_text("{}", encoding="utf-8")

    result = prepare_strategy_comparison(
        source,
        mutation_report,
        cvae_root,
        tmp_path / "output",
        prompt="neuro bass",
        per_strategy=2,
    )

    assert result["samples"] == 9
    comparison = json.loads(Path(result["comparison"]).read_text(encoding="utf-8"))
    assert {item["method"] for item in comparison["manifest"]} == {
        "original",
        "soft",
        "medium",
        "strong",
        "cvae",
    }
