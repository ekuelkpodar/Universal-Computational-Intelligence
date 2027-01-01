"""Acceptance tests for simulation.queue_simulation: stable queues against queueing theory computed in the test
(Erlang C for M/M/c, Pollaczek-Khinchine for M/D/1), coverage of replication confidence intervals, warm-up bias
measured with common random numbers, and overloaded / critical queues that have no steady state.

Monte Carlo tolerances are 4 standard errors, where the standard error of a replication mean is the reported CI
half-width divided by the Student-t quantile, and the standard error of an empirical coverage is
sqrt(0.95 * 0.05 / groups).
"""

import math

import numpy as np
import pytest
from scipy import stats


def _erlang_c(lam, mu, c):
    """M/M/c steady state by the textbook Erlang C formula (Kleinrock 1975, eq. 3.40)."""
    a, rho = lam / mu, lam / (c * mu)
    tail = a**c / math.factorial(c) / (1 - rho)
    p_wait = tail / (sum(a**k / math.factorial(k) for k in range(c)) + tail)
    lq = p_wait * rho / (1 - rho)
    return {"Lq": lq, "Wq": lq / lam, "W": lq / lam + 1 / mu, "L": lq + a, "utilization": rho}


def _md1(lam, mu):
    """M/D/1 by Pollaczek-Khinchine with service variance 0: Lq = rho^2 / (2 (1 - rho))."""
    rho = lam / mu
    lq = rho**2 / (2 * (1 - rho))
    return {"Lq": lq, "Wq": lq / lam, "W": lq / lam + 1 / mu, "L": lq + rho, "utilization": rho}


def _se(summary_row, R, level=0.95):
    return (summary_row["ci_upper"] - summary_row["ci_lower"]) / 2 / stats.t.ppf(0.5 + level / 2, R - 1)


@pytest.mark.acceptance(engine="simulation", kind="reference",
                        reference="Erlang C (M/M/2, rho 0.8) and Pollaczek-Khinchine (M/D/1, rho 0.7) computed in the "
                                  "test; replication CIs recomputed as Student-t intervals from the replications")
def test_stable_queues_match_theory_and_report_replication_cis(run):
    R = 10
    cases = [(dict(arrival_rate=1.6, service_rate=1.0, servers=2), _erlang_c(1.6, 1.0, 2)),
             (dict(arrival_rate=0.7, service_rate=1.0, servers=1, service_distribution="deterministic"), _md1(0.7, 1.0))]
    for kw, theory in cases:
        r = run("simulation", "queue_simulation", seed=5, horizon=5000, warmup=500, replications=R,
                record_event_log=False, **kw)
        o = r.outputs
        assert not any("Unstable" in w for w in r.warnings)
        for key, val in theory.items():
            row = o["summary"][key]
            reps = np.array([x[key] for x in o["replications"]])
            h = stats.t.ppf(0.975, R - 1) * reps.std(ddof=1) / np.sqrt(R)
            assert row["mean"] == pytest.approx(reps.mean(), rel=1e-12)
            assert row["ci_lower"] == pytest.approx(reps.mean() - h, rel=1e-12)
            assert row["ci_upper"] == pytest.approx(reps.mean() + h, rel=1e-12)
            assert abs(row["mean"] - val) <= 4 * _se(row, R), (kw, key, row, val)
        if kw.get("service_distribution") is None:
            for key in ("L", "Lq", "W", "Wq"):
                assert o["theory_mmc"][key] == pytest.approx(theory[key], rel=1e-12)
        else:
            assert o["theory_mmc"] is None  # no M/M/c theory for deterministic service; P-K used here instead
        lw = o["littles_law_check"]
        assert abs(lw["L"] - lw["lambda_W"]) <= 0.05 * lw["L"]


@pytest.mark.acceptance(engine="simulation", kind="reference",
                        reference="M/M/1 rho 0.5 (L = rho / (1 - rho) = 1): 400 independent replications; empirical "
                                  "coverage of 5-replication t intervals within 4 MC s.e. of 0.95 and no residual bias")
def test_replication_interval_coverage(run, record_property):
    rho, R, group = 0.5, 400, 5
    o = run("simulation", "queue_simulation", seed=7, arrival_rate=rho, service_rate=1.0, horizon=1000, warmup=100,
            replications=R, record_event_log=False).outputs
    L = np.array([x["L"] for x in o["replications"]])
    truth = rho / (1 - rho)
    se_all = L.std(ddof=1) / np.sqrt(R)
    assert abs(L.mean() - truth) <= 4 * se_all, (L.mean(), se_all)  # warm-up of 100 >> relaxation time ~12
    g = L.reshape(-1, group)
    half = stats.t.ppf(0.975, group - 1) * g.std(axis=1, ddof=1) / np.sqrt(group)
    coverage = float(np.mean(np.abs(g.mean(axis=1) - truth) <= half))
    mc_se = math.sqrt(0.95 * 0.05 / len(g))
    record_property("coverage", {"empirical": coverage, "mc_se": mc_se, "groups": len(g)})
    assert abs(coverage - 0.95) <= 4 * mc_se, (coverage, mc_se)


@pytest.mark.acceptance(engine="simulation", kind="metamorphic",
                        reference="same seed with and without warm-up deletion gives the same sample paths (common "
                                  "random numbers); starting empty biases L low, so the paired difference is > 0")
def test_warmup_bias_with_common_random_numbers(run, record_property):
    lam, R, H, W = 0.9, 300, 400.0, 200.0
    kw = dict(seed=5, arrival_rate=lam, service_rate=1.0, horizon=H, replications=R, record_event_log=False)
    cold = run("simulation", "queue_simulation", warmup=0.0, **kw).outputs
    warm = run("simulation", "queue_simulation", warmup=W, **kw).outputs
    # identical arrival streams: the only difference is the statistics window
    assert [x["arrivals"] for x in cold["replications"]] == [x["arrivals"] for x in warm["replications"]]
    d = np.array([w["L"] - c["L"] for c, w in zip(cold["replications"], warm["replications"], strict=True)])
    se = d.std(ddof=1) / np.sqrt(R)
    truth = lam / (1 - lam)
    bias = {"cold_minus_theory": cold["summary"]["L"]["mean"] - truth,
            "warm_minus_theory": warm["summary"]["L"]["mean"] - truth, "paired_difference": d.mean(), "se": se}
    record_property("warmup_bias", bias)
    assert d.mean() > 4 * se, bias
    assert bias["cold_minus_theory"] < 0  # empty start: under-estimates the steady-state L = 9


@pytest.mark.acceptance(engine="simulation", kind="edge",
                        reference="overloaded M/M/1 (rho 1.2): no steady state, warned; mean number in system over "
                                  "[0, T] lies in [(lam-mu) T/2, (lam-mu) T/2 + mu/(lam-mu)] (expected total idle "
                                  "time 1/(lam-mu)); critical rho = 1 also warned")
def test_overloaded_and_critical_queues(run):
    lam, mu, R = 1.2, 1.0, 10
    means = {}
    for T in (1000.0, 2000.0):
        r = run("simulation", "queue_simulation", seed=5, arrival_rate=lam, service_rate=mu, horizon=T, warmup=0.0,
                replications=R, record_event_log=False)
        o = r.outputs
        assert o["theory_mmc"] == {"rho": pytest.approx(1.2), "stable": False}
        assert any("Unstable queue" in w and "no steady state" in w for w in r.warnings)
        assert not any(c["name"].endswith("_consistent_with_theory") for c in r.validation.checks)
        row = o["summary"]["L"]
        lo, hi = (lam - mu) * T / 2, (lam - mu) * T / 2 + mu / (lam - mu)
        assert lo - 4 * _se(row, R) <= row["mean"] <= hi + 4 * _se(row, R), (T, row)
        assert o["summary"]["utilization"]["mean"] > 0.98
        means[T] = row["mean"]
    assert 1.6 < means[2000.0] / means[1000.0] < 2.4  # grows with the horizon instead of converging
    crit = run("simulation", "queue_simulation", seed=5, arrival_rate=1.0, service_rate=1.0, horizon=500, warmup=0.0,
               replications=3, record_event_log=False)
    assert crit.outputs["theory_mmc"]["stable"] is False
    assert any("rho=1.000" in w for w in crit.warnings)
    bad = run("simulation", "queue_simulation", expect_success=False, horizon=100, warmup=100)
    assert bad.status.value == "failed" and "warmup must be < horizon" in bad.errors[0]


@pytest.mark.acceptance(engine="simulation", kind="reference",
                        reference="Pollaczek-Khinchine for M/G/1 with lognormal service, cv 2, rho 0.6: Wq = lambda "
                                  "(1 + cv^2) / (2 mu^2 (1 - rho)) = 3.75; M/D/1 at rho 0.7 matches the closed form")
def test_mg1_matches_pollaczek_khinchine(run):
    lam, cv = 0.6, 2.0
    r = run("simulation", "queue_simulation", seed=11, arrival_rate=lam, service_rate=1.0, service_distribution="lognormal",
            service_cv=cv, horizon=40_000, warmup=2000, replications=12, record_event_log=False)
    th = r.outputs["theory_mg1"]
    assert th["Wq"] == pytest.approx(lam * (1 + cv**2) / (2 * (1 - lam))) and th["Wq"] == pytest.approx(3.75)
    assert r.outputs["theory_mmc"] is None
    checks = {c["name"]: c for c in r.validation.checks}
    for k in ("L", "Lq", "W", "Wq", "utilization"):
        assert f"{k}_consistent_with_theory" in checks
        row = r.outputs["summary"][k]
        assert abs(row["mean"] - th[k]) <= 4 * _se(row, 12) + 1e-9, (k, row, th[k])
    md1 = run("simulation", "queue_simulation", seed=3, arrival_rate=0.7, service_distribution="deterministic",
              horizon=2000, warmup=200, replications=3, record_event_log=False).outputs["theory_mg1"]
    assert md1["Lq"] == pytest.approx(_md1(0.7, 1.0)["Lq"]) and md1["service_cv2"] == 0.0
    # no exact M/G/c formula for c > 1: none is claimed
    assert run("simulation", "queue_simulation", seed=3, servers=2, arrival_rate=1.2, service_distribution="deterministic",
               horizon=500, warmup=50, replications=2, record_event_log=False).outputs["theory_mg1"] is None


@pytest.mark.acceptance(engine="simulation", kind="edge",
                        reference="an overloaded M/D/1 (rho 1.2) has no steady state whatever the service "
                                  "distribution: warned, stable_queue fails, intervals labelled finite-horizon")
def test_overload_is_flagged_for_every_service_distribution(run):
    for dist in ("deterministic", "lognormal"):
        r = run("simulation", "queue_simulation", seed=5, arrival_rate=1.2, service_distribution=dist, horizon=500,
                warmup=0.0, replications=3, record_event_log=False)
        assert any("Unstable queue" in w for w in r.warnings), dist
        assert {c["name"]: c["passed"] for c in r.validation.checks}["stable_queue"] is False
        assert all(v["estimand"] == "finite_horizon_mean" for v in r.outputs["summary"].values())
        assert all("no steady-state mean" in u.interpretation for u in r.uncertainty)
        assert r.outputs["theory_mg1"]["stable"] is False and "Wq" not in r.outputs["theory_mg1"]
