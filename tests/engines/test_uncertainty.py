import numpy as np

LIN = {"x1": {"type": "normal", "mean": 1.0, "std": 0.5}, "x2": {"type": "normal", "mean": 2.0, "std": 0.2}}
VAR_LIN = 4 * 0.25 + 9 * 0.04  # 1.36
VAR_PROD = 1**2 * 0.04 + 2**2 * 0.25 + 0.25 * 0.04  # 1.05


def test_mc_matches_analytic_variance(run):
    r = run("uncertainty", "monte_carlo_propagation", expression="2*x1 + 3*x2", inputs=LIN, n_samples=200_000)
    o = r.outputs
    assert abs(o["mean"] - 8.0) < 0.01 and abs(o["variance"] - VAR_LIN) / VAR_LIN < 0.02
    assert {u.kind for u in r.uncertainty} == {"prediction_interval", "confidence_interval"}
    prod = run("uncertainty", "monte_carlo_propagation", expression="x1*x2", inputs=LIN, n_samples=200_000).outputs
    assert abs(prod["mean"] - 2.0) < 0.01 and abs(prod["variance"] - VAR_PROD) / VAR_PROD < 0.03


def test_correlated_inputs(run):
    rho = 0.5
    o = run("uncertainty", "monte_carlo_propagation", expression="x1 + x2", inputs=LIN, correlation=[[1, rho], [rho, 1]],
            n_samples=200_000).outputs
    exact = 0.25 + 0.04 + 2 * rho * 0.5 * 0.2
    assert abs(o["variance"] - exact) / exact < 0.02
    lin = run("uncertainty", "linear_propagation", expression="x1 + x2", means={"x1": 1, "x2": 2},
              covariance=[[0.25, rho * 0.1], [rho * 0.1, 0.04]]).outputs
    assert abs(lin["variance"] - exact) < 1e-12


def test_linear_and_uncertainties_backend(run):
    lin = run("uncertainty", "linear_propagation", expression="2*x1 + 3*x2", means={"x1": 1, "x2": 2},
              std={"x1": 0.5, "x2": 0.2}).outputs
    assert abs(lin["variance"] - VAR_LIN) < 1e-12
    prod = run("uncertainty", "linear_propagation", expression="x1*x2", means={"x1": 1, "x2": 2}, std={"x1": 0.5, "x2": 0.2}).outputs
    assert abs(prod["variance"] - (VAR_PROD - 0.01)) < 1e-12  # first order drops s1^2 s2^2
    u = run("uncertainty", "uncertainties_propagation", expression="x1*x2 + sin(x1)", means={"x1": 1, "x2": 2},
            std={"x1": 0.5, "x2": 0.2}).outputs
    d = run("uncertainty", "linear_propagation", expression="x1*x2 + sin(x1)", means={"x1": 1, "x2": 2},
            std={"x1": 0.5, "x2": 0.2}).outputs
    assert abs(u["std"] - d["std"]) < 1e-12


def test_polynomial_chaos(run):
    r = run("uncertainty", "polynomial_chaos", expression="x1*x2", inputs=LIN, degree=2).outputs
    assert abs(r["mean"] - 2.0) < 1e-8 and abs(r["variance"] - VAR_PROD) < 1e-8
    lin = run("uncertainty", "polynomial_chaos", expression="2*x1 + 3*x2", inputs=LIN, degree=1).outputs
    assert abs(lin["first_order_sobol"]["x1"] - 1.0 / VAR_LIN) < 1e-8
    unif = {"a": {"type": "uniform", "low": -1, "high": 1}, "b": {"type": "uniform", "low": 0, "high": 2}}
    u = run("uncertainty", "polynomial_chaos", expression="a^2 + b", inputs=unif, degree=2).outputs
    # Var(a^2) = 4/45, Var(b) = 1/3
    assert abs(u["variance"] - (4 / 45 + 1 / 3)) < 1e-8


def test_reliability_nested_ensemble_bootstrap(run):
    rel = run("uncertainty", "reliability", limit_state="3 - x", inputs={"x": {"type": "normal", "mean": 0, "std": 1}},
              n_samples=400_000).outputs
    assert rel["ci"][0] < 0.0013499 < rel["ci"][1]
    nest = run("uncertainty", "aleatoric_epistemic", expression="m + e",
               epistemic={"m": {"type": "normal", "mean": 0, "std": 2}}, aleatoric={"e": {"type": "normal", "mean": 0, "std": 1}},
               n_outer=400, n_inner=400).outputs
    assert abs(nest["aleatoric_variance"] - 1) < 0.1 and abs(nest["epistemic_variance"] - 4) < 0.8
    ens = run("uncertainty", "ensemble_uncertainty", predictions=[[1, 2], [3, 2], [2, 2]], member_variances=[[1, 1], [1, 1], [1, 1]]).outputs
    assert np.allclose(ens["epistemic_variance"], [1, 0]) and np.allclose(ens["total_variance"], [2, 1])
    b = run("uncertainty", "bootstrap_interval", data=list(np.random.default_rng(0).normal(10, 1, 100))).outputs
    assert b["percentile_interval"][0] < 10 < b["percentile_interval"][1]


def test_invalid_inputs(run):
    bad = run("uncertainty", "monte_carlo_propagation", expect_success=False, expression="x1 + y", inputs=LIN)
    assert bad.status.value == "failed"
    bad2 = run("uncertainty", "polynomial_chaos", expect_success=False, expression="x",
               inputs={"x": {"type": "gamma", "shape": 2, "scale": 1}})
    assert "normal and uniform" in bad2.errors[0]
