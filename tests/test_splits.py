import json
from pathlib import Path

from vital_generator.pipeline import read_jsonl
from vital_generator.splits import create_split, family_name


def _record(name: str, hash_value: str, tags: list[str]) -> dict[str, object]:
    return {
        "preset_name": name,
        "relative_path": f"{name}.vital",
        "content_hash": hash_value,
        "parameter_hash": f"parameters-{hash_value}",
        "description_source": "local_llm:sonic-v2:test",
        "labels": {"category": "bass", "tags": tags},
    }


def test_split_keeps_families_and_duplicates_together(tmp_path: Path) -> None:
    records = []
    for index in range(18):
        tag = ["sub", "reese", "neuro"][index % 3]
        records.append(_record(f"Family {index} v1", f"hash-{index}", [tag]))
        records.append(_record(f"Family {index} v2", f"variant-{index}", [tag]))
    records.append(_record("Different name", "hash-0", ["sub"]))
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")

    manifest = create_split(dataset, tmp_path / "splits", seed=7)
    split_families = {
        name: {family_name(item) for item in read_jsonl(tmp_path / "splits" / f"{name}.jsonl")}
        for name in ("train", "validation", "test")
    }
    assert manifest["rows"] == len(records)
    assert all(value == 0 for value in manifest["family_intersections"].values())
    assert all(
        value == 0
        for intersections in manifest["hash_intersections"].values()
        for value in intersections.values()
    )
    assert not (split_families["train"] & split_families["validation"])
    assert not (split_families["train"] & split_families["test"])
