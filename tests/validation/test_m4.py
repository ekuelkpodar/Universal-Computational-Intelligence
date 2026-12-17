"""External validation of the forecasting engine against the M4 competition (Makridakis, Spiliotis &
Assimakopoulos 2018, 2020). The organisers' files state no licence and are not in the repository; run
``python scripts/fetch_m4.py`` to cache them. Tests that need them skip otherwise, and the ones that read the
organisers' forecasts (RAR archives) also need ``bsdtar``.

The full-data and full-sample runs are in docs/EXTERNAL_VALIDATION.md; here the two smallest frequencies run on
all of their series and one frequency on a small sample, to keep the suite fast.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "m4.py"
_spec = importlib.util.spec_from_file_location("m4", _PATH)
M = importlib.util.module_from_spec(_spec)
sys.modules["m4"] = M
_spec.loader.exec_module(M)

FETCHED = M.missing_or_changed() == {}
needs_file = pytest.mark.skipif(not FETCHED, reason="M4 files not cached: python scripts/fetch_m4.py")
needs_rar = pytest.mark.skipif(not (FETCHED and M.bsdtar_available()), reason="M4 files or bsdtar missing")


def test_manifest_records_source_commit_and_hash():
    man = json.loads((M.ROOT / "MANIFEST.json").read_text())
    assert man["source"] == "https://github.com/Mcompetitions/M4-methods"
    assert man["commit"][:12] in man["license"] and "Not stored in this repository" in man["license"]
    assert all(len(f["sha256"]) == 64 for f in man["files"].values())
    assert {f"Dataset/Train/{q}-train.csv" for q in M.FREQS} <= set(man["files"])


def test_metric_definitions_on_a_hand_case():
    y, f = np.array([10.0, 20.0]), np.array([12.0, 20.0])
    assert M.smape(y, f).mean() == pytest.approx(100 * (2 / 11) / 2)
    assert M.mase_scale(np.array([1.0, 2.0, 4.0, 8.0]), 2) == pytest.approx(4.5)


def test_seasonal_adjustment_leaves_non_seasonal_series_alone():
    x = np.arange(1.0, 41.0)
    des, si = M.deseasonalise(x, 4, 8)
    assert np.array_equal(des, x) and np.all(si == 1)


@needs_file
def test_published_table_has_the_benchmarks():
    p = M.published()
    assert set(p) == set(M.BENCHMARKS)
    assert p["Naive2"]["sMAPE"]["Total"] == pytest.approx(13.564, abs=1e-3)
    assert set(p["ETS"]) == {"MSIS", "ACD"}


@needs_file
@pytest.mark.parametrize("freq", ["Weekly", "Hourly"])
def test_naive_and_seasonal_naive_reproduce_the_published_scores(registry, freq):
    p = M.published()
    r = M.run_naive(registry, freq)
    assert r["failed"] == [] and r["n"] == M.COUNTS[freq]
    for k in ("Naive", "sNaive"):
        assert round(r["sMAPE"][k], 3) == p[k]["sMAPE"][freq]
        assert round(r["MASE"][k], 3) == p[k]["MASE"][freq]
    assert round(r["naive_MSIS"], 3) == p["Naive"]["MSIS"][freq]
    assert round(abs(0.95 - r["naive_coverage"]), 3) == pytest.approx(p["Naive"]["ACD"][freq], abs=1e-9)
    assert r["metric_vs_definition"] < 1e-10
    if M.bsdtar_available():
        assert r["max_rel_diff_official"] < 1e-8


@pytest.fixture(scope="module")
def quarterly(registry):
    if not (FETCHED and M.bsdtar_available()):
        pytest.skip("M4 files or bsdtar missing")
    off = M.load_official(("Naive2", "SES", "Holt", "Damped", "Com", "ETS", "ARIMA"))
    return M.run_sample(registry, "Quarterly", off, k=60, k_arima=5)


@needs_rar
def test_seasonal_adjustment_port_reproduces_the_official_naive2(quarterly):
    assert quarterly["seasonal_series"] > 30
    assert quarterly["naive2_max_rel_diff"] < 1e-8
    n2 = quarterly["methods"]["Naive2"]
    assert n2["sMAPE_engine"] == pytest.approx(n2["sMAPE_official"], abs=1e-9)


@needs_rar
def test_exponential_smoothing_agrees_with_the_official_benchmarks(quarterly):
    assert quarterly["failures"] == {}
    m = quarterly["methods"]
    assert m["SES"]["share_within_1pct"] >= 0.95
    assert m["Damped"]["share_within_1pct"] >= 0.8
    assert m["Holt"]["share_within_1pct"] >= 0.6
    for k in ("SES", "Holt", "Damped", "Com"):
        assert m[k]["sMAPE_engine"] == pytest.approx(m[k]["sMAPE_official"], rel=0.05)
    assert m["ARIMA"]["n"] == 5
