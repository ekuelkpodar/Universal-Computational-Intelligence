"""External validation of sensitivity_analysis against the exact Sobol' indices of the Ishigami function and the
Sobol' G-function (closed forms, cross-checked here by quadrature). Nothing is downloaded, so these always run.
Bounds sit above the values measured over 20 seeds in docs/EXTERNAL_VALIDATION.md; the tests use 5 seeds.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "sensitivity_refs.py"
_spec = importlib.util.spec_from_file_location("sensitivity_refs", _PATH)
S = importlib.util.module_from_spec(_spec)
sys.modules["sensitivity_refs"] = S
_spec.loader.exec_module(S)

SEEDS = (1, 2, 3, 4, 5)
pytest.importorskip("SALib")


def test_closed_forms_match_quadrature():
    errs = S.quadrature_check()
    assert max(errs.values()) < 1e-9, errs


def test_closed_forms_published_values():
    ref = S.ishigami_exact()
    # the commonly quoted rounded values for a = 7, b = 0.1
    assert [round(v, 3) for v in ref["S1"]] == [0.314, 0.442, 0.0]
    assert [round(v, 3) for v in ref["ST"]] == [0.558, 0.442, 0.244]
    g = S.g_exact(S.G_CRESTAUX)
    assert all(g["ST"] > g["S1"]) and list(g["ST"]) == sorted(g["ST"], reverse=True)  # importance falls as a_i grows


@pytest.mark.parametrize("case", sorted(S.CASES))
def test_sobol_recovers_exact_indices(registry, case):
    r = S.run(registry, case, "sobol", SEEDS)
    assert r["succeeded"] == len(SEEDS), r["rows"]
    assert r["max_err_S1"] <= 0.07 and r["max_err_ST"] <= 0.07, (r["max_err_S1"], r["max_err_ST"])
    assert r.get("max_err_S2", 0) <= 0.1
    assert r["coverage"] >= 0.85  # bootstrap intervals cover the exact value about as often as stated (95%)


def test_fast_accurate_and_unflagged_on_ishigami(registry):
    r = S.run(registry, "ishigami", "fast", SEEDS)
    assert r["max_err_S1"] <= 0.015 and r["max_err_ST"] <= 0.04, (r["max_err_S1"], r["max_err_ST"])
    assert r["flagged"] == 0


@pytest.mark.parametrize("case", ["g_crestaux", "g_type_b"])
def test_fast_flags_its_own_failure_on_g_function(registry, case):
    r = S.run(registry, case, "fast", SEEDS)
    assert r["max_err_S1"] > 0.02  # FAST is genuinely off here; if this starts passing, revisit the docs
    assert r["flagged"] == len(SEEDS), [x["spread"] for x in r["rows"]]


def test_morris_ranks_like_exact_total_indices(registry):
    r = S.morris_ranking(registry, SEEDS)
    assert r["min_spearman"] >= 0.95 and r["top3_exact"] == len(SEEDS), r


def test_local_gradient_matches_analytic(registry):
    assert S.local_gradient(registry)["max_rel_err"] < 1e-6
