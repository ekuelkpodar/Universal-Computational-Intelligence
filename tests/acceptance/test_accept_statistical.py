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
        assert o["coefficients"][k]["identifiable"] is False
    assert o["coefficients"]["const"]["identifiable"] is True and o["design_rank"] == 2
    assert any("not identifiable" in w and "'a'" in w and "'b'" in w for w in r.warnings)
    assert any(c["name"] == "full_rank_design" and not c["passed"] for c in r.validation.checks)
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


@pytest.mark.acceptance(engine="statistical", kind="reference",
                        reference="CR1 cluster sandwich computed directly: V = c (X'X)^-1 [sum_g X_g' e_g e_g' X_g] "
                                  "(X'X)^-1, c = G/(G-1) (N-1)/(N-K); t intervals and p-values with G - 1 df; one "
                                  "observation per cluster reduces to HC1 = N/(N-K) HC0; invariant to cluster relabelling")
def test_cluster_robust_standard_errors_match_the_sandwich(run):
    from scipy import stats as st

    rng = np.random.default_rng(4)
    G, per = 12, 6
    g = np.repeat(np.arange(G), per)
    x = rng.normal(size=G * per) + 0.8 * rng.normal(size=G)[g]
    y = 1.0 + 0.5 * x + rng.normal(size=G)[g] + 0.5 * rng.normal(size=G * per)  # errors correlated within clusters
    X = np.column_stack([np.ones_like(x), x])
    N, K = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b

    def sandwich(groups, c):
        meat = sum(np.outer(X[groups == k].T @ e[groups == k], X[groups == k].T @ e[groups == k]) for k in np.unique(groups))
        return c * XtXi @ meat @ XtXi

    V = sandwich(g, G / (G - 1) * (N - 1) / (N - K))
    r = run("statistical", "regression", X={"x": x.tolist()}, y=y.tolist(), robust_se="cluster",
            clusters=[f"c{k}" for k in g])
    o = r.outputs
    assert (o["n_clusters"], o["inference_df"]) == (G, G - 1)
    tq = st.t.ppf(0.975, G - 1)
    for i, name in enumerate(("const", "x")):
        c = o["coefficients"][name]
        se = np.sqrt(V[i, i])
        assert c["estimate"] == pytest.approx(b[i], rel=1e-10) and c["std_error"] == pytest.approx(se, rel=1e-8)
        assert c["ci"] == pytest.approx([b[i] - tq * se, b[i] + tq * se], rel=1e-8)
        assert c["p_value"] == pytest.approx(2 * st.t.sf(abs(b[i] / se), G - 1), rel=1e-6)
    assert any("only 12 clusters" in w for w in r.warnings)
    # relabelling the clusters changes nothing
    perm = rng.permutation(G)
    o2 = run("statistical", "regression", X={"x": x.tolist()}, y=y.tolist(), robust_se="cluster",
             clusters=[int(perm[k]) for k in g]).outputs
    assert o2["coefficients"]["x"]["std_error"] == pytest.approx(o["coefficients"]["x"]["std_error"], rel=1e-12)
    # one observation per cluster: CR1 = HC1
    hc1 = sandwich(np.arange(N), N / (N - K))
    o3 = run("statistical", "regression", X={"x": x.tolist()}, y=y.tolist(), robust_se="cluster",
             clusters=list(range(N))).outputs
    assert o3["coefficients"]["x"]["std_error"] == pytest.approx(np.sqrt(hc1[1, 1]), rel=1e-8)
    # ignoring the clustering understates the slope's uncertainty here
    naive = run("statistical", "regression", X={"x": x.tolist()}, y=y.tolist()).outputs
    assert naive["coefficients"]["x"]["std_error"] < o["coefficients"]["x"]["std_error"]
    for bad in ({"robust_se": "cluster"}, {"robust_se": "cluster", "clusters": [0] * N},
                {"robust_se": "cluster", "clusters": [0, 1]}, {"clusters": list(range(N))}):
        assert run("statistical", "regression", expect_success=False, X={"x": x.tolist()}, y=y.tolist(),
                   **bad).status.value == "failed", bad


@pytest.mark.acceptance(engine="statistical", kind="reference",
                        reference="sandwich (X'X)^-1 X' Omega X (X'X)^-1 written out in numpy: HC0 Omega = diag(e^2), "
                                  "HC1 = HC0 * n/(n-k), HC2 diag(e^2/(1-h)), HC3 diag(e^2/(1-h)^2); Newey-West meat "
                                  "S0 + sum_l (1 - l/(L+1)) (S_l + S_l'), S_l = sum_t e_t e_{t-l} x_t x_{t-l}'")
def test_heteroskedasticity_and_hac_sandwiches_match_closed_forms(run):
    rng = np.random.default_rng(12)
    n = 80
    x1, x2 = rng.normal(size=n), rng.uniform(-2, 2, n)
    u = np.zeros(n)
    for t in range(1, n):  # AR(1) errors with heteroskedastic innovations
        u[t] = 0.6 * u[t - 1] + rng.normal() * (0.5 + abs(x2[t]))
    y = 1 + 2 * x1 - x2 + u
    X = np.column_stack([np.ones(n), x1, x2])
    k = X.shape[1]
    bread = np.linalg.inv(X.T @ X)
    e = y - X @ (bread @ X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, bread, X)

    def sandwich(meat):
        return np.sqrt(np.diag(bread @ meat @ bread))

    def hc(w):
        return sandwich((X * (w * e ** 2)[:, None]).T @ X)

    lags = 3
    meat = (X * (e ** 2)[:, None]).T @ X
    for lag in range(1, lags + 1):
        s_l = (X[lag:] * (e[lag:] * e[:-lag])[:, None]).T @ X[:-lag]
        meat += (1 - lag / (lags + 1)) * (s_l + s_l.T)
    ref = {"HC0": hc(np.ones(n)), "HC1": hc(np.full(n, n / (n - k))), "HC2": hc(1 / (1 - h)),
           "HC3": hc(1 / (1 - h) ** 2), "HAC": sandwich(meat)}
    names = ["const", "x1", "x2"]
    for cov, se_ref in ref.items():
        extra = {"hac_maxlags": lags} if cov == "HAC" else {}
        o = run("statistical", "regression", X={"x1": x1.tolist(), "x2": x2.tolist()}, y=y.tolist(), robust_se=cov,
                **extra).outputs
        se = np.array([o["coefficients"][nm]["std_error"] for nm in names])
        np.testing.assert_allclose(se, se_ref, rtol=1e-10, err_msg=cov)
        assert o["covariance_type"] == cov
    assert ref["HC0"][1] < ref["HC1"][1] and ref["HC2"][1] < ref["HC3"][1]  # the corrections are ordered
    default = run("statistical", "regression", X={"x1": x1.tolist()}, y=y.tolist(), robust_se="HAC").outputs
    assert default["hac_maxlags"] == int(np.floor(4 * (n / 100) ** (2 / 9)))  # Newey-West (1994) rule: 3 at n = 80
    bad = run("statistical", "regression", expect_success=False, X={"x1": x1.tolist()}, y=y.tolist(), hac_maxlags=2)
    assert "only used with robust_se='HAC'" in bad.errors[0]
