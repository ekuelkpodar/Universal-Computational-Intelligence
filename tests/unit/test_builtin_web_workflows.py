"""The workbench's built-in study workflow mirrors examples/workflows/structural_change_study.json."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_builtin_study_matches_example_json():
    ex = json.loads((ROOT / "examples" / "workflows" / "structural_change_study.json").read_text())
    ts = (ROOT / "apps" / "web" / "src" / "lib" / "workflow.ts").read_text()
    block = ts[ts.index("builtinStudies"):]
    node = ex["nodes"][0]
    assert f"engine_id: '{node['engine_id']}'" in block and f"algorithm_id: '{node['algorithm_id']}'" in block
    assert ex["name"] in block
    for k, v in node["parameters"].items():
        assert re.search(rf"{k}: {re.escape(json.dumps(v).replace(', ', ', '))}", block), k
