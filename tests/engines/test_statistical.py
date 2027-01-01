import numpy as np
import pytest
from scipy import stats


def test_ols_recovers_known_coefficients(run):
    rng = np.random.default_rng(0)
    n = 500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = 1 + 2 * x1 - 3 * x2 + rng.normal(0, 0.5, n)
    r = run("statistical", "regression", X={"x1": x1.tolist(), "x2": x2.tolist()}, y=y.tolist())
    c = r.outputs["coefficients"]
    for name, true in [("const", 1), ("x1", 2), ("x2", -3)]:
        lo, hi = c[name]["ci"]
        assert lo <= true <= hi and abs(c[name]["estimate"] - true) < 0.1
    assert r.outputs["r_squared"] > 0.95
    assert "breusch_pagan" in r.outputs["diagnostics"] and "vif" in r.outputs["diagnostics"]
    assert len(r.uncertainty) == 3


def test_logistic_and_glm(run):
    rng = np.random.default_rng(1)
    x = rng.normal(size=800)
    yb = (rng.random(800) < 1 / (1 + np.exp(-(0.5 + 1.5 * x)))).astype(float)
    lo = run("statistical", "regression", X={"x": x.tolist()}, y=yb.tolist(), model="logistic").outputs
    assert abs(lo["coefficients"]["x"]["estimate"] - 1.5) < 0.35
    yc = rng.poisson(np.exp(0.3 + 0.7 * x)).astype(float)
    po = run("statistical", "regression", X={"x": x.tolist()}, y=yc.tolist(), model="glm", family="poisson").outputs
    assert abs(po["coefficients"]["x"]["estimate"] - 0.7) < 0.1


def test_hypothesis_tests(run):
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 60), rng.normal(0.8, 1, 60)
    w = run("statistical", "hypothesis_test", test="welch", x=a.tolist(), y=b.tolist()).outputs
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert abs(w["p_value"] - ref.pvalue) < 1e-12 and w["reject_null"]
    assert w["effect_size"]["cohen_d"] < 0
    an = run("statistical", "hypothesis_test", test="anova_oneway", groups=[a.tolist(), b.tolist(), (a + 0.1).tolist()]).outputs
    assert 0 < an["effect_size"]["eta_squared"] < 1
    chi = run("statistical", "hypothesis_test", test="chi_square", table=[[30, 10], [10, 30]]).outputs
    assert chi["p_value"] < 0.001 and chi["effect_size"]["cramers_v"] > 0.4
    mw = run("statistical", "hypothesis_test", test="mann_whitney", x=a.tolist(), y=[None, *b.tolist()]).outputs
    assert mw["n"] == [60, 60]


def test_kaplan_meier_without_censoring_is_empirical(run):
    t = [1, 2, 2, 3, 5, 8, 8, 9]
    r = run("statistical", "kaplan_meier", times=t, events=[1] * 8)
    c = r.outputs["curves"]["all"]
    emp = [np.mean(np.array(t) > u) for u in c["time"]]
    assert np.allclose(c["survival"], emp)
    assert c["median_survival"] == 3
    g = run("statistical", "kaplan_meier", times=t + [10, 12, 14, 15, 16, 18, 20, 22], events=[1] * 16,
            groups=["a"] * 8 + ["b"] * 8).outputs
    assert g["log_rank_test"]["p_value"] < 0.01


def test_power_bootstrap_multiple_testing_fit(run):
    pw = run("statistical", "power_analysis", effect_size=0.5, power=0.8, nobs=None).outputs
    assert pw["nobs_ceil"] == 64
    x = np.random.default_rng(3).normal(5, 2, 200)
    b = run("statistical", "bootstrap_ci", x=x.tolist(), n_resamples=2000).outputs
    assert b["ci"][0] < x.mean() < b["ci"][1]
    mt = run("statistical", "multiple_testing", p_values=[0.01, 0.04, 0.03, 0.005], method="bh").outputs
    assert np.allclose(mt["adjusted_p_values"], [0.02, 0.04, 0.04, 0.02])
    holm = run("statistical", "multiple_testing", p_values=[0.01, 0.04, 0.03, 0.005], method="holm").outputs
    assert np.allclose(holm["adjusted_p_values"], [0.03, 0.06, 0.06, 0.02])
    fit = run("statistical", "distribution_fit", x=np.random.default_rng(4).lognormal(0, 0.5, 400).tolist()).outputs
    assert fit["best"] == "lognorm"


def test_descriptive_missing_and_invalid(run):
    d = run("statistical", "descriptive", data={"a": [1, 2, 3, None, 5], "b": [2, 4, 6, 8, 10]}).outputs
    assert d["columns"]["a"]["n"] == 4 and d["columns"]["a"]["missing"] == 1
    m = run("statistical", "missing_data", data={"a": [1, None, 3], "b": [None, None, 1]}).outputs
    assert m["missing_count"] == {"a": 1, "b": 2} and m["complete_rows"] == 1
    bad = run("statistical", "hypothesis_test", expect_success=False, test="welch", x=[1, 2, 3])
    assert bad.status.value == "failed" and "requires 'y'" in bad.errors[0]
    bad2 = run("statistical", "multiple_testing", expect_success=False, p_values=[0.5, 1.5])
    assert bad2.status.value == "failed"


def test_nonlinear_regression_inputs_are_checked(run):
    x = np.linspace(0, 5, 30)
    y = 2.0 * np.exp(-0.7 * x)
    ok = run("statistical", "nonlinear_regression", model="a*exp(-k*x)", X={"x": x.tolist()}, y=y.tolist(),
             start={"a": 1, "k": 0.1}).outputs
    assert ok["coefficients"]["a"]["estimate"] == pytest.approx(2.0, rel=1e-10)
    assert ok["coefficients"]["k"]["estimate"] == pytest.approx(0.7, rel=1e-10) and ok["converged"]
    for model, start, msg in [("__import__('os').system('x')", {"a": 1}, "Unsafe"),
                              ("a*exp(-k*x)", {"a": 1, "k": 1, "c": 2}, "not in the model"),
                              ("a*x", {"a": 1, "x": 2}, "both as predictor and parameter")]:
        r = run("statistical", "nonlinear_regression", expect_success=False, model=model, X={"x": x.tolist()},
                y=y.tolist(), start=start)
        assert msg in r.errors[0], r.errors


def test_nonlinear_regression_parameter_correlation_on_an_exact_fit(run):
    """Noise-free data gives residual variance 0; the parameter correlation does not depend on it (it cancels)
    and must equal the correlation computed from noisy data's (J^T J)^-1, not 0/0 = NaN."""
    import numpy as np

    x = np.linspace(0, 5, 30)
    exact = run("statistical", "nonlinear_regression", model="a*exp(-k*x)", X={"x": x.tolist()},
                y=(2 * np.exp(-0.7 * x)).tolist(), start={"a": 1, "k": 0.1})
    C = np.array(exact.outputs["parameter_correlation"], float)
    assert np.allclose(np.diag(C), 1) and -1 < C[0, 1] < 1
    J = np.column_stack([np.exp(-0.7 * x), -2 * x * np.exp(-0.7 * x)])  # d/da, d/dk at the true parameters
    inv = np.linalg.inv(J.T @ J)
    assert abs(C[0, 1] - inv[0, 1] / np.sqrt(inv[0, 0] * inv[1, 1])) < 1e-6
    assert not any(c["name"] == "finite_outputs" for c in exact.validation.checks)
