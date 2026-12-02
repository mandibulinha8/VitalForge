import json
from pathlib import Path

from vital_generator.resources import apply_structural_resources, select_resource_entries


def test_resource_selection_and_application(tmp_path: Path) -> None:
    entries = []
    for index in range(4):
        path = tmp_path / f"source-{index}.vital"
        path.write_text(
            json.dumps(
                {
                    "settings": {
                        "wavetables": [{"name": f"wave-{index}-{slot}"} for slot in range(3)],
                        "lfos": [{"name": f"lfo-{index}"}],
                    }
                }
            ),
            encoding="utf-8",
        )
        entries.append({"relative_path": path.name, "slot": 0, "embedding": [1.0, 0.0]})
    selected = select_resource_entries(
        entries, [1.0, 0.0], count=4, seed=42
    )
    target = {"settings": {"wavetables": [{}, {}, {}], "lfos": []}}
    apply_structural_resources(target, selected[:3], selected, tmp_path)
    assert all(item.get("name", "").startswith("wave-") for item in target["settings"]["wavetables"])
    assert target["settings"]["lfos"][0]["name"].startswith("lfo-")
