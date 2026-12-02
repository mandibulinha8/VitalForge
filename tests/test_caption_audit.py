from vital_generator.caption_audit import select_caption_audit


def test_caption_audit_is_stratified_and_unique() -> None:
    records = []
    for subtype in ("sub", "reese", "neuro", "growl", "wobble", "foghorn"):
        for index in range(2):
            records.append(
                {
                    "description": f"{subtype} caption {index}",
                    "labels": {"tags": [subtype]},
                    "content_hash": f"{subtype}-{index}",
                }
            )
    selected = select_caption_audit(records, per_subtype=2, seed=9)
    assert len(selected) == 12
    assert len({record["content_hash"] for _, record in selected}) == 12
    assert {subtype for subtype, _ in selected} == {
        "sub",
        "reese",
        "neuro",
        "growl",
        "wobble",
        "foghorn",
    }
