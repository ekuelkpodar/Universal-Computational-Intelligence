"""External validation of causal.estimate_ate against the NSW experimental benchmark (LaLonde 1986; Dehejia & Wahba
1999; restated by Imbens & Xu 2025). The data are CC BY-NC and not in the repository; run
``python scripts/fetch_nsw.py`` to cache them. Tests that need them skip otherwise.

The observational point estimates are deterministic; bounds sit around the values in docs/EXTERNAL_VALIDATION.md.
They test the code, not the claim that adjustment recovers the experimental effect (that needs unconfoundedness).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "nsw.py"
_spec = importlib.util.spec_from_file_location("nsw", _PATH)
N = importlib.util.module_from_spec(_spec)
sys.modules["nsw"] = N
_spec.loader.exec_module(N)

FETCHED = N.missing_or_changed() == {}
needs_file = pytest.mark.skipif(not FETCHED, reason="NSW files not cached: python scripts/fetch_nsw.py")
pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")


def test_manifest_records_source_licence_and_hash():
    man = json.loads((N.ROOT / "MANIFEST.json").read_text())
    assert "CC by NC" in man["license"] and "Not stored in this repository" in man["license"]
    assert set(man["files"]) == set(N.SIZES)
    assert all(len(m["sha256"]) == 64 for m in man["files"].values())


@needs_file
def test_data_reproduce_the_published_experimental_benchmarks():
    b = N.experimental_benchmarks()
    assert round(b["ldw_experimental"]) == N.PUBLISHED["ldw_experimental"]
    assert round(b["lalonde_experimental"]) == N.PUBLISHED["lalonde_experimental"]


@pytest.fixture(scope="module")
def rows(registry):
    if not FETCHED:
        pytest.skip("NSW files not cached")
    return {(s, e): N.run(registry, s, e, n_bootstrap=50) for s in N.SAMPLES for e in ("att", "ate")}


@needs_file
@pytest.mark.parametrize("sample", N.SAMPLES)
def test_att_estimators_match_an_independent_computation(rows, sample):
    ref = N.independent_att(sample)
    got = rows[(sample, "att")]["estimates"]
    for k, v in ref.items():
        assert abs(got[k] - v) <= 1e-6 * max(1.0, abs(v)), (k, got[k], v)


@needs_file
def test_experimental_sample(rows):
    r = rows[("ldw_experimental", "att")]
    assert abs(r["naive"] - N.experimental_benchmarks()["ldw_experimental"]) < 1e-6
    # randomised: covariate adjustment moves the estimate by well under one standard error (about $700)
    assert all(abs(v - N.PUBLISHED["ldw_experimental"]) < 200 for v in r["estimates"].values()), r["estimates"]
    assert all(r["checks"].values()), r["checks"]


@needs_file
def test_observational_samples(rows):
    b = N.PUBLISHED["ldw_experimental"]
    cps, psid = rows[("ldw_cps1", "att")], rows[("ldw_psid1", "att")]
    assert 1000 < cps["estimates"]["aipw"] < 2000 and 2000 < psid["estimates"]["aipw"] < 4000
    assert cps["naive"] < -8000 and psid["naive"] < -15000  # unadjusted comparisons get the sign wrong
    assert cps["ci"]["aipw"][0] < b < cps["ci"]["aipw"][1]
    assert not psid["checks"]["estimators_agree"]  # the spread across estimators is flagged
    for s in ("ldw_cps1", "ldw_psid1"):
        ate = rows[(s, "ate")]
        assert max(ate["estimates"].values()) < 0 and not ate["checks"]["overlap_adequate"]  # wrong estimand, flagged
    for r in rows.values():
        assert r["propensity_model"]["converged"] and r["seconds"] < 60
