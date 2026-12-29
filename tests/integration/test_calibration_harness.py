"""The calibration harness runs end to end and computes its intervals correctly (fast families only)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("calib", ROOT / "experiments" / "discovery_calibration" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_interval_formulas():
    m = _load()
    lo, hi = m.wilson(0, 8)
    assert lo == 0.0 and hi == pytest.approx(0.3244, abs=1e-4)
    lo, hi = m.clopper_pearson(0, 8)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 8), rel=1e-9)
    lo, hi = m.clopper_pearson(8, 8)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 8), rel=1e-9)


def test_harness_writes_every_run_and_a_generated_report(tmp_path):
    m = _load()
    assert m.main(["--seeds", "1", "--families", "rel_null_noise", "rel_linear", "--out", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "results.json").read_text())
    assert len(data["runs"]) == 2 and {r["status"] for r in data["runs"]} == {"succeeded"}
    s = {x["family"]: x for x in data["summary"]}
    assert s["rel_null_noise"]["k"] == 0 and s["rel_linear"]["k"] == 1
    assert "do not edit by hand" in (tmp_path / "REPORT.md").read_text()
