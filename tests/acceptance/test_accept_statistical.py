"""Acceptance tests for the statistical engine: empirical coverage of regression confidence intervals under
heteroscedastic and clustered errors, with Monte Carlo error reported, plus degenerate designs.

Coverage studies use R seeded replications. The Monte Carlo standard error of an empirical coverage p_hat is
sqrt(p (1 - p) / R) with p the nominal level; "4 standard errors" bounds a false alarm at about 6e-5 per comparison.
"""

import numpy as np
import pytest

NOMINAL = 0.95


def _mc_se(R: int, p: float = NOMINAL) -> float:
    return float(np.sqrt(p * (1 - p) / R))


def _covers(o, name, truth) -> bool:
    lo, hi = o["coefficients"][name]["ci"]
    return lo <= truth <= hi


@pytest.mark.acceptance(engine="statistical", kind="reference",
                        reference="Monte Carlo coverage of the slope CI with known true slope under error sd "
                                  "0.1 + 2 x^2; HC3 must be within 4 MC s.e. of 0.95, classical SE must under-cover")
def test_coverage_under_heteroscedasticity(run, record_property):
    rng = np.random.default_rng(2024)
    n, R, beta = 60, 400, (1.0, 2.0)
    x = np.sort(rng.uniform(-1, 1, n))  # fixed design; heteroscedasticity grows towards both ends
    sd = 0.1 + 2 * x**2
    hits = {"none": 0, "HC3": 0}
    for _ in range(R):
        y = beta[0] + beta[1] * x + sd * rng.standard_normal(n)
        for cov in hits:
            o = run("statistical", "regression", X={"x": x.tolist()}, y=y.tolist(), robust_se=cov).outputs
            assert o["covariance_type"] == cov
            hits[cov] += _covers(o, "x", beta[1])
    se = _mc_se(R)
    cov = {k: v / R for k, v in hits.items()}
    # Asymptotic prediction for the classical interval: ratio of the classical to the true sampling sd of the slope.
    xc = x - x.mean()
    sxx = float(xc @ xc)
    true_sd = np.sqrt(float(np.sum(xc**2 * sd**2)) / sxx**2)
    h = 1 / n + xc**2 / sxx
    classical_sd = np.sqrt(float(np.sum(sd**2 * (1 - h))) / (n - 2) / sxx)
    from scipy import stats

    predicted_classical = 2 * stats.norm.cdf(1.96 * classical_sd / true_sd) - 1
    record_property("coverage", {**cov, "mc_se": se, "predicted_classical": predicted_classical})
    assert abs(cov["HC3"] - NOMINAL) <= 4 * se, (cov, se)
    assert cov["none"] < NOMINAL - 4 * se, (cov, se)
    assert predicted_classical < NOMINAL - 4 * se  # the theory agrees that the classical interval under-covers


@pytest.mark.acceptance(engine="statistical", kind="reference",
                        reference="clustered errors (30 clusters x 10, ICC 0.5, cluster-level regressor): "
                                  "cluster-mean OLS is exact t inference (coverage 0.95 +- 4 MC s.e.); "
                                  "observation-level HC3 under-covers (design effect sqrt(1 + 9 * 0.5) = 2.35)")
def test_coverage_under_clustered_observations(run, record_property):
    rng = np.random.default_rng(7)
    G, m, R, beta = 30, 10, 300, 1.5
    xg = rng.uniform(-1, 1, G)  # regressor constant within each cluster
    x_obs = np.repeat(xg, m)
    hits = {"observation_HC3": 0, "cluster_means_OLS": 0}
    for _ in range(R):
        u = rng.standard_normal(G)  # cluster effect, var 1
        e = rng.standard_normal(G * m)  # idiosyncratic, var 1  -> ICC = 0.5
        y = beta * x_obs + np.repeat(u, m) + e
        o = run("statistical", "regression", X={"x": x_obs.tolist()}, y=y.tolist(), robust_se="HC3").outputs
        hits["observation_HC3"] += _covers(o, "x", beta)
        ybar = y.reshape(G, m).mean(axis=1)  # balanced: iid N(0, 1 + 1/m) errors -> exact t interval
        o = run("statistical", "regression", X={"x": xg.tolist()}, y=ybar.tolist()).outputs
        hits["cluster_means_OLS"] += _covers(o, "x", beta)
    se = _mc_se(R)
    cov = {k: v / R for k, v in hits.items()}
    record_property("coverage", {**cov, "mc_se": se})
    assert abs(cov["cluster_means_OLS"] - NOMINAL) <= 4 * se, (cov, se)
    # Normal approximation with the design effect: 2 Phi(1.96 / 2.35) - 1 = 0.60, far below nominal
    assert cov["observation_HC3"] < NOMINAL - 4 * se, (cov, se)


@pytest.mark.acceptance(engine="statistical", kind="edge",
                        reference="n <= p must be refused; an exactly collinear design must expose undefined "
                                  "standard errors, a huge condition number and a multicollinearity warning")
def test_degenerate_designs(run):
    few = run("statistical", "regression", expect_success=False, X={"a": [1.0, 2.0]}, y=[1.0, 3.0])
    assert few.status.value == "failed" and "more observations than parameters" in few.errors[0]
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    r = run("statistical", "regression", X={"a": x, "b": [2 * v for v in x]}, y=[1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
    o = r.outputs
    assert o["condition_number"] > 1e12
    assert any("multicollinearity" in w for w in r.warnings)
    for k in ("a", "b"):  # the individual coefficients are not identifiable: no standard error or interval
        assert o["coefficients"][k]["std_error"] is None and o["coefficients"][k]["ci"] == [None, None]
    # the null space of [1, x, 2x] is (0, 2, -1): the intercept stays identifiable, on every numpy/LAPACK build
    assert o["coefficients"]["const"]["std_error"] is not None and o["coefficients"]["const"]["std_error"] > 0
    mismatch = run("statistical", "regression", expect_success=False, X={"a": x}, y=x[:-1])
    assert mismatch.status.value == "failed" and "equal length" in mismatch.errors[0]


@pytest.mark.acceptance(engine="statistical", kind="edge",
                        reference="HC3 divides each squared residual by (1 - h_ii)^2; with a leverage-one point "
                                  "(h_ii = 1, residual 0) the slope variance is not estimable")
def test_hc3_leverage_one_point_is_flagged(run):
    r = run("statistical", "regression", X={"a": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}, y=[1.0, 2.0, 1.5, 1.2, 0.8, 5.0],
            robust_se="HC3")
    se = r.outputs["coefficients"]["a"]["std_error"]
    flagged = any("leverage" in w.lower() for w in r.warnings) or any(
        not c["passed"] and "leverage" in c["name"] for c in r.validation.checks)
    assert flagged or se is None or not np.isfinite(se)


@pytest.mark.acceptance(engine="statistical", kind="reference",
                        reference="Cohen's d with pooled SD, Hedges' J = 1 - 3/(4N - 9), Glass's delta with the control "
                                  "SD, P(X > Y) + P(X = Y)/2 by pair counting; eta^2 = SS_between / SS_total and "
                                  "omega^2 from the one-way ANOVA table, all from their definitions; shift invariance")
def test_effect_sizes_match_their_definitions(run):
    x, y = np.array([2.0, 4.0, 6.0, 8.0, 9.5]), np.array([1.0, 2.0, 3.0, 4.0])
    o = run("statistical", "effect_size", x=x.tolist(), y=y.tolist()).outputs
    nx_, ny_ = x.size, y.size
    sp_ = np.sqrt(((nx_ - 1) * np.var(x, ddof=1) + (ny_ - 1) * np.var(y, ddof=1)) / (nx_ + ny_ - 2))
    d = (x.mean() - y.mean()) / sp_
    assert o["cohen_d"] == pytest.approx(d, rel=1e-12)
    assert o["hedges_g"] == pytest.approx(d * (1 - 3 / (4 * (nx_ + ny_) - 9)), rel=1e-12)
    assert o["glass_delta"] == pytest.approx((x.mean() - y.mean()) / np.std(y, ddof=1), rel=1e-12)
    pairs = [(a > b) + 0.5 * (a == b) for a in x for b in y]
    assert o["common_language_effect_size"] == pytest.approx(np.mean(pairs), abs=1e-12)
    assert o["magnitude"] == "large" and o["n"] == [5, 4]

    groups = [[4.1, 5.0, 5.9, 6.3], [7.2, 6.8, 8.1], [5.5, 6.0, 4.9, 5.2, 6.1]]
    g = run("statistical", "effect_size", groups=groups).outputs
    allv = np.concatenate([np.array(v) for v in groups])
    gm = allv.mean()
    ss_b = sum(len(v) * (np.mean(v) - gm) ** 2 for v in groups)
    ss_t = np.sum((allv - gm) ** 2)
    k, N = len(groups), allv.size
    ms_w = (ss_t - ss_b) / (N - k)
    assert g["eta_squared"] == pytest.approx(ss_b / ss_t, rel=1e-12)
    assert g["omega_squared"] == pytest.approx((ss_b - (k - 1) * ms_w) / (ss_t + ms_w), rel=1e-12)
    assert g["cohen_f"] == pytest.approx(np.sqrt(ss_b / ss_t / (1 - ss_b / ss_t)), rel=1e-12)
    # a common offset of 1e9: the engine shifts by the first value before summing squares, so it keeps the accuracy
    # of exact rational arithmetic on the offset values actually sent (which differ from the originals by ~6e-8)
    from fractions import Fraction

    far_groups = [[v + 1e9 for v in grp] for grp in groups]
    far = run("statistical", "effect_size", groups=far_groups).outputs
    fv = [[Fraction(v) for v in grp] for grp in far_groups]
    fall = [v for grp in fv for v in grp]
    fgm = sum(fall) / len(fall)
    f_ss_b = sum(len(grp) * (sum(grp) / len(grp) - fgm) ** 2 for grp in fv)
    f_ss_t = sum((v - fgm) ** 2 for v in fall)
    assert far["eta_squared"] == pytest.approx(float(f_ss_b / f_ss_t), rel=1e-9)
    bad = run("statistical", "effect_size", expect_success=False, groups=[[1.0, 2.0]])
    assert bad.status.value == "failed"
