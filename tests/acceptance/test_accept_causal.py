"""Acceptance tests for the causal engine: ATE vs ATT separation, recorded identification assumptions, overlap failure,
negative controls and latent-confounding simulations."""

import numpy as np
import pytest
from scipy import optimize

ESTIMATORS = ("regression_adjustment", "ipw", "aipw")


def _logit_mle(X, t):
    """Unpenalised logistic regression by direct likelihood maximisation (independent of the engine's Newton fit)."""
    Z = np.column_stack([np.ones(len(t)), X])

    def nll(b):
        eta = Z @ b
        return float(np.sum(np.logaddexp(0, eta) - t * eta))

    def grad(b):
        return Z.T @ (1 / (1 + np.exp(-(Z @ b))) - t)

    b = optimize.minimize(nll, np.zeros(Z.shape[1]), jac=grad, method="BFGS", options={"gtol": 1e-10}).x
    return 1 / (1 + np.exp(-(Z @ b)))


def _arm_fit(X, y, mask):
    Z = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(Z[mask], y[mask], rcond=None)[0]
    return Z @ beta, beta


@pytest.mark.acceptance(engine="causal", kind="reference",
                        reference="ATE and ATT recomputed independently (numpy per-arm OLS, scipy logistic MLE, Hajek IPW, "
                                  "AIPW); algebraic identity ATT_RA - ATE_RA = (b1 - b0)'(xbar_treated - xbar)")
def test_ate_and_att_match_independent_computation(run):
    rng = np.random.default_rng(21)
    n = 1500
    z = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    y = z + t * (1 + 2 * z) + rng.normal(0, 0.5, n)
    data = {"t": t.tolist(), "y": y.tolist(), "z": z.tolist()}
    X = z[:, None]
    tr = t == 1
    mu0, b0 = _arm_fit(X, y, ~tr)
    mu1, b1 = _arm_fit(X, y, tr)
    e = _logit_mle(X, t)
    assert 0.01 < e.min() and e.max() < 0.99  # no clipping is active, so the references need none
    w1, w0 = t / e, (1 - t) / (1 - e)
    ref_ate = {"regression_adjustment": np.mean(mu1 - mu0),
               "ipw": (w1 @ y) / w1.sum() - (w0 @ y) / w0.sum(),
               "aipw": np.mean(mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e))}
    w = np.where(tr, 0.0, e / (1 - e))
    w_hat = w * tr.sum() / w.sum()
    r = y - mu0
    ref_att = {"regression_adjustment": np.mean(y[tr] - mu0[tr]),
               "ipw": y[tr].mean() - (w_hat @ y) / tr.sum(),
               "aipw": (r[tr].sum() - w_hat @ r) / tr.sum()}
    ate = run("causal", "estimate_ate", data=data, treatment="t", outcome="y", covariates=["z"], n_bootstrap=0).outputs
    att = run("causal", "estimate_ate", data=data, treatment="t", outcome="y", covariates=["z"], estimand="att",
              n_bootstrap=0).outputs
    assert ate["estimand"] == "ate" and att["estimand"] == "att"
    for k in ESTIMATORS:
        assert ate["estimates"][k] == pytest.approx(ref_ate[k], abs=1e-6), k
        assert att["estimates"][k] == pytest.approx(ref_att[k], abs=1e-6), k
    gap = att["estimates"]["regression_adjustment"] - ate["estimates"]["regression_adjustment"]
    assert gap == pytest.approx((b1[1] - b0[1]) * (z[tr].mean() - z.mean()), abs=1e-9)
    assert gap > 0.5  # treated have larger z and the effect grows with z: ATT and ATE are distinct estimands
    for o in (ate, att):
        joined = " ".join(o["identification_assumptions"]).lower()
        assert "exchangeability" in joined and "positivity" in joined and "sutva" in joined
        assert o["algorithm_family"] == "estimation"


@pytest.mark.acceptance(engine="causal", kind="metamorphic",
                        reference="latent-confounder simulation: omitting U biases the estimate, adjusting for U removes "
                                  "the bias; a negative-control outcome flags the residual confounding; graphical "
                                  "identification with the latent edge refuses backdoor adjustment")
def test_latent_confounding_and_negative_control(run):
    rng = np.random.default_rng(4)
    n = 3000
    u, x = rng.normal(size=n), rng.normal(size=n)
    t = (0.9 * u + 0.5 * x + rng.normal(size=n) > 0).astype(float)
    y = 2.0 * t + 1.5 * u + x + rng.normal(size=n)
    nco = u + rng.normal(size=n)  # negative-control outcome: caused by U, not by T
    data = {"t": t.tolist(), "y": y.tolist(), "x": x.tolist(), "u": u.tolist(), "w": nco.tolist()}

    def aipw(outcome, covs):
        o = run("causal", "estimate_ate", data=data, treatment="t", outcome=outcome, covariates=covs, method="aipw",
                n_bootstrap=0).outputs
        return o["estimates"]["aipw"], o["aipw_influence_function_se"]

    # Tolerances use 4 influence-function standard errors: a correctly specified estimator lands outside with
    # probability ~6e-5; the latent bias here is ~1.5 * E[U | T] contrast (~1.6), i.e. > 20 SE.
    est, se = aipw("y", ["x"])
    assert est - 2.0 > 4 * se
    est_u, se_u = aipw("y", ["x", "u"])
    assert abs(est_u - 2.0) < 4 * se_u
    nc, nc_se = aipw("w", ["x"])
    assert abs(nc) > 4 * nc_se  # negative control detects the unmeasured confounder
    nc_u, nc_u_se = aipw("w", ["x", "u"])
    assert abs(nc_u) < 4 * nc_u_se  # and is null once U is adjusted for

    ident = run("causal", "identify_effect", edges=[["x", "t"], ["x", "y"], ["t", "y"]], bidirected=[["t", "y"]],
                treatment=["t"], outcome=["y"]).outputs
    assert ident["backdoor_identifiable"] is False and ident["minimal_adjustment_sets"] == []
    ident_u = run("causal", "identify_effect", edges=[["x", "t"], ["x", "y"], ["t", "y"], ["u", "t"], ["u", "y"]],
                  treatment=["t"], outcome=["y"]).outputs
    assert ident_u["minimal_adjustment_sets"] == [["u", "x"]]
    ident_hidden = run("causal", "identify_effect", edges=[["x", "t"], ["x", "y"], ["t", "y"], ["u", "t"], ["u", "y"]],
                       treatment=["t"], outcome=["y"], unobserved=["u"]).outputs
    assert ident_hidden["backdoor_identifiable"] is False

    # Documented limitation: refutations cannot detect unmeasured confounding. The placebo test passes even though
    # the X-only estimate is biased by > 20 SE.
    rf = run("causal", "refute_estimate", data=data, treatment="t", outcome="y", covariates=["x"], n_simulations=10)
    assert rf.outputs["tests"]["placebo_treatment"]["passed"]
    assert any("unmeasured" in s for s in rf.outputs["confounding_risks"])


@pytest.mark.acceptance(engine="causal", kind="edge",
                        reference="near-deterministic treatment assignment (overlap failure) must be flagged by the "
                                  "overlap check; a single treatment arm is rejected")
def test_overlap_failure_is_flagged(run):
    rng = np.random.default_rng(8)
    n = 1000
    z = rng.normal(size=n)
    t = (z + 0.05 * rng.normal(size=n) > 0).astype(float)
    y = t + z + rng.normal(size=n)
    data = {"t": t.tolist(), "y": y.tolist(), "z": z.tolist()}
    for estimand in ("ate", "att"):
        r = run("causal", "estimate_ate", data=data, treatment="t", outcome="y", covariates=["z"], estimand=estimand,
                n_bootstrap=0)
        ov = r.outputs["overlap"]
        chk = {c["name"]: c for c in r.validation.checks}["overlap_adequate"]
        assert ov["share_clipped"] >= 0.05 and chk["passed"] is False and chk["severity"] == "warning"
        assert r.validation.state.value == "warning"
        # The fitted propensities reach the clip bound 1 - 0.01 (both ends for the ATE, upper end only for the ATT).
        assert ov["propensity_max"] == pytest.approx(0.99, abs=1e-12)
        if estimand == "ate":
            assert ov["propensity_min"] == pytest.approx(0.01, abs=1e-12)
    # Good overlap on the same covariate: the check passes.
    t2 = (rng.random(n) < 1 / (1 + np.exp(-0.5 * z))).astype(float)
    good = run("causal", "estimate_ate", data={"t": t2.tolist(), "y": (t2 + z).tolist(), "z": z.tolist()}, treatment="t",
               outcome="y", covariates=["z"], n_bootstrap=0)
    assert {c["name"]: c["passed"] for c in good.validation.checks}["overlap_adequate"]

    one_arm = run("causal", "estimate_ate", expect_success=False, data={"t": [1.0] * 5, "y": [1, 2, 3, 4, 5]},
                  treatment="t", outcome="y")
    assert one_arm.status.value == "failed" and any("both arms" in e for e in one_arm.errors)


@pytest.mark.acceptance(engine="causal", kind="validation",
                        reference="100 simulated observational datasets (n 300, logistic confounding by x, true ATE 2, "
                                  "outcome linear in x): the percentile-bootstrap 95% intervals of regression "
                                  "adjustment, IPW and AIPW must cover the true ATE in at least 85 of 100 (expected "
                                  "about 93: measured 0.92-0.947 over 300 datasets, a mild undercoverage)")
def test_bootstrap_interval_coverage(run, record_property):
    rng = np.random.default_rng(1)
    truth, R, n = 2.0, 100, 300
    cover = {"regression_adjustment": 0, "ipw": 0, "aipw": 0}
    for i in range(R):
        x = rng.normal(size=n)
        t = (rng.uniform(size=n) < 1 / (1 + np.exp(-0.8 * x))).astype(float)
        y = 1 + truth * t + 1.5 * x + rng.normal(size=n)
        o = run("causal", "estimate_ate", seed=i, data={"t": t.tolist(), "y": y.tolist(), "x": x.tolist()},
                treatment="t", outcome="y", covariates=["x"], n_bootstrap=200).outputs
        for k, (lo, hi) in o["bootstrap_ci"].items():
            cover[k] += lo <= truth <= hi
    record_property("bootstrap_coverage", {k: v / R for k, v in cover.items()})
    assert all(v >= 85 for v in cover.values()), cover


@pytest.mark.acceptance(engine="causal", kind="reference",
                        reference="Crump et al. (2009) trimming changes the estimand: with tau(x) = 1 + x^2 and "
                                  "propensity logistic(3x), the ATE is E[1 + x^2] = 2 while the effect among units with "
                                  "0.1 <= e <= 0.9 (|x| <= ln 9 / 3) is ~1.17; trimmed intervals must cover the "
                                  "trimmed-population truth and exclude 2, untrimmed ones must cover 2; trimming "
                                  "removes the clipped propensities and raises the effective sample size")
def test_propensity_trimming_targets_the_overlap_population(run):
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    e = 1 / (1 + np.exp(-3.0 * x))
    t = (rng.uniform(size=n) < e).astype(float)
    tau = 1 + x**2
    y = 2 * x + tau * t + rng.normal(size=n)
    data = {"t": t.tolist(), "y": y.tolist(), "x": x.tolist(), "x2": (x**2).tolist()}
    trimmed_truth = float(tau[(e >= 0.1) & (e <= 0.9)].mean())
    common = dict(data=data, treatment="t", outcome="y", covariates=["x", "x2"], n_bootstrap=200)
    full = run("causal", "estimate_ate", seed=0, **common)
    trim = run("causal", "estimate_ate", seed=0, trim_propensity=0.1, **common)
    for k in ("regression_adjustment", "ipw", "aipw"):
        lo, hi = full.outputs["bootstrap_ci"][k]
        assert lo <= 2.0 <= hi, (k, lo, hi)
        lo, hi = trim.outputs["bootstrap_ci"][k]
        assert lo <= trimmed_truth <= hi and hi < 2.0, (k, lo, hi, trimmed_truth)
    tr = trim.outputs["trimming"]
    assert tr["n_before"] == n and tr["n_after"] == trim.outputs["n"] < n
    assert tr["n_dropped_treated"] > 0 and tr["n_dropped_control"] > 0
    assert full.outputs["overlap"]["share_clipped"] > 0.05 and trim.outputs["overlap"]["share_clipped"] == 0.0
    ess_full, ess_trim = full.outputs["overlap"]["effective_sample_size"], trim.outputs["overlap"]["effective_sample_size"]
    assert ess_trim["treated"] > ess_full["treated"] and ess_trim["control"] > ess_full["control"]
    assert any("trimmed population" in w for w in trim.warnings)
    no_cov = run("causal", "estimate_ate", expect_success=False, data=data, treatment="t", outcome="y",
                 trim_propensity=0.1)
    assert no_cov.status.value == "failed" and "needs covariates" in no_cov.errors[0]
