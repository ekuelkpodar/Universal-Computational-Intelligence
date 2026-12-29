"""Acceptance tests for the experimentation engine: frozen plans, planned comparisons and a reproducible trial ledger."""

import numpy as np
import pytest
from scipy import stats
from ucip.core.serialization import stable_hash

E = "experimentation"
LIN = "3 + 2*A - 1.5*B + 0.5*A*B"
NOISE = 0.5


def _truth(a, b):
    return 3 + 2 * a - 1.5 * b + 0.5 * a * b


def _exp(expression=LIN, **kw):
    base = {"name": "acceptance ledger", "engine_id": E, "algorithm_id": "response_surface",
            "factors": {"values.A": [-1, 1], "values.B": [-1, 1]},
            "fixed_parameters": {"expression": expression, "noise_std": NOISE},
            "metrics": ["outputs.y"], "design": "factorial", "repetitions": 4, "seed": 7}
    base.update(kw)
    return base


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="every ledger row re-executed independently with its recorded seed; noise regenerated "
                                  "with numpy default_rng(seed); summaries recomputed with scipy.stats t intervals")
def test_full_trial_ledger_is_reproducible_row_by_row(run):
    res = run(E, "run_experiment", experiment=_exp(), report=False)
    o = res.outputs
    runs = o["runs"]
    # full ledger: 4 configurations x 4 repetitions, each (config, repetition) cell exactly once
    assert o["n_runs"] == 16 and o["n_failed"] == 0
    assert sorted((r["config"], r["repetition"]) for r in runs) == [(c, k) for c in range(4) for k in range(4)]
    # with common random numbers the repetition seed is shared by every configuration
    for k in range(4):
        assert len({r["seed"] for r in runs if r["repetition"] == k}) == 1
    for r in runs:
        a, b = r["values.A"], r["values.B"]
        # independent reconstruction of the observation: closed-form response + N(0, NOISE^2) from the recorded seed
        noise = float(np.random.default_rng(r["seed"]).normal(0, NOISE))
        assert r["outputs.y"] == pytest.approx(_truth(a, b) + noise, abs=1e-12)
        # independent re-execution of the trial reproduces the outputs and the recorded hash
        again = run(E, "response_surface", seed=r["seed"], expression=LIN, values={"A": a, "B": b}, noise_std=NOISE)
        assert again.outputs["y"] == r["outputs.y"]
        assert stable_hash(again.outputs) == r["result_hash"]
    # per-configuration summaries agree with a t interval computed from the ledger
    for s in o["summary"]:
        ys = np.array([r["outputs.y"] for r in runs if r["config"] == s["config"]])
        lo, hi = stats.t.interval(0.95, len(ys) - 1, loc=ys.mean(), scale=stats.sem(ys))
        st = s["outputs.y"]
        assert st["n"] == 4 and st["mean"] == pytest.approx(ys.mean(), abs=1e-12)
        assert st["std"] == pytest.approx(ys.std(ddof=1), abs=1e-12)
        assert st["ci_low"] == pytest.approx(lo, abs=1e-10) and st["ci_high"] == pytest.approx(hi, abs=1e-10)
    # the experiment hash is the hash of the ledger without execution ids, and a full rerun reproduces it
    assert o["experiment_hash"] == stable_hash([{k: v for k, v in r.items() if k != "execution_id"} for r in runs])
    rerun = run(E, "run_experiment", experiment=_exp(), report=False).outputs
    assert rerun["experiment_hash"] == o["experiment_hash"]
    assert o["reproducibility"]["identical"]


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="plan (configurations, seeds) is invariant to the response; planned baseline comparisons "
                                  "match scipy Wilcoxon + statsmodels Holm on the ledger")
def test_plan_frozen_before_outcomes_and_planned_comparisons(run):
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    plan = run(E, "design_experiment", factors={"values.A": [-1, 1], "values.B": [-1, 1]}, design="full_factorial").outputs
    a = run(E, "run_experiment", experiment=_exp(repetitions=8), baseline_index=0, report=False).outputs
    # a different response surface must not change the frozen plan: same configurations and same seeds per cell
    b = run(E, "run_experiment", experiment=_exp(expression="10 - A*B", repetitions=8), baseline_index=0, report=False).outputs
    assert a["configurations"] == plan["configurations"] == b["configurations"]
    key = ("config", "repetition", "seed", "values.A", "values.B")
    assert [tuple(r[k] for k in key) for r in a["runs"]] == [tuple(r[k] for k in key) for r in b["runs"]]
    assert a["experiment_hash"] != b["experiment_hash"]  # outcomes differ, plan does not
    # planned family: every non-baseline configuration against the baseline, Holm-adjusted together
    comps = a["comparisons"]
    assert sorted(c["config"] for c in comps) == [1, 2, 3] and all(c["baseline"] == 0 for c in comps)
    base = {r["repetition"]: r["outputs.y"] for r in a["runs"] if r["config"] == 0}
    raw = []
    for c in comps:
        d = np.array([r["outputs.y"] - base[r["repetition"]] for r in sorted(a["runs"], key=lambda r: r["repetition"])
                      if r["config"] == c["config"]])
        assert c["n_pairs"] == 8 and c["mean_difference"] == pytest.approx(d.mean(), abs=1e-12)
        assert c["wilcoxon_p"] == pytest.approx(stats.wilcoxon(d).pvalue, rel=1e-12)
        raw.append(c["wilcoxon_p"])
    holm = multipletests(raw, method="holm")[1]
    assert [c["p_holm"] for c in comps] == pytest.approx(list(holm), rel=1e-12)
    # with common random numbers the paired difference is noise-free: the true cell-mean contrast exactly
    cfg = a["configurations"]
    for c in comps:
        k = cfg[c["config"]]
        expect = _truth(k["values.A"], k["values.B"]) - _truth(cfg[0]["values.A"], cfg[0]["values.B"])
        assert c["mean_difference"] == pytest.approx(expect, abs=1e-12)


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="documented validation errors and warnings: baseline out of range, run cap, "
                                  "pairing without common random numbers, exhausted time budget")
def test_invalid_plans_and_degraded_ledgers_are_flagged(run):
    r = run(E, "run_experiment", expect_success=False, experiment=_exp(), baseline_index=4, report=False)
    assert r.status.value == "failed" and "baseline_index out of range" in r.errors[0]
    r = run(E, "run_experiment", expect_success=False, experiment=_exp(repetitions=10), max_runs=39, report=False)
    assert r.status.value == "failed" and "4 configurations × 10 repetitions = 40 runs > max_runs 39" in r.errors[0]
    r = run(E, "run_experiment", experiment=_exp(), baseline_index=0, common_random_numbers=False, report=False)
    assert any("without common random numbers" in w for w in r.warnings)
    assert len({x["seed"] for x in r.outputs["runs"]}) == 16  # independent seeds per cell
    tested = [c for c in r.outputs["comparisons"] if c["wilcoxon_p"] is not None]
    assert len(tested) == 3 and all("fewer than 6 pairs" in c["note"] for c in tested)
    # a time budget that is exhausted immediately truncates the ledger and says so
    r = run(E, "run_experiment", experiment=_exp(), time_budget_s=1e-9, report=False)
    assert r.outputs["n_runs"] < 16
    assert any("time budget" in w and f"after {r.outputs['n_runs']} of 16 runs" in w for w in r.warnings)
