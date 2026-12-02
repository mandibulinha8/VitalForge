from vital_generator.retrieval import select_bases


def _record(name: str, embedding: list[float], subtype: str, family_hash: str) -> dict:
    return {
        "preset_name": name,
        "description": f"A {subtype} bass",
        "labels": {"tags": [subtype]},
        "text_embedding": embedding,
        "content_hash": family_hash,
        "parameter_hash": f"params-{family_hash}",
    }


def test_retrieval_filters_subtype_and_deduplicates_family() -> None:
    records = [
        _record("Alpha 1", [1.0, 0.0], "neuro", "a"),
        _record("Alpha 2", [0.99, 0.01], "neuro", "b"),
        _record("Beta", [0.9, 0.1], "neuro", "c"),
        _record("Sub", [1.0, 0.0], "sub", "d"),
    ]
    selected = select_bases(records, [1.0, 0.0], prompt="metallic neuro bass", count=2)
    assert [item["record"]["preset_name"] for item in selected] == ["Alpha 1", "Beta"]
    assert all(item["subtype_match"] for item in selected)


def test_retrieval_is_diverse_when_relevance_is_close() -> None:
    records = [
        _record("A", [1.0, 0.0], "reese", "a"),
        _record("B", [0.999, 0.001], "reese", "b"),
        _record("C", [0.8, 0.6], "reese", "c"),
    ]
    selected = select_bases(records, [1.0, 0.0], prompt="wide reese bass", count=2)
    assert selected[0]["record"]["preset_name"] == "A"
    assert selected[1]["record"]["preset_name"] == "C"
