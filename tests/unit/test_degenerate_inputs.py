"""Degenerate but well-formed data (constant series, all-zero matrices, a single unit or group, edgeless graphs,
astronomically large numbers) must fail with a message that names the problem, not with an internal error from a
numerical library, a hang, or silently non-finite output. Each case was one of those before; found by fuzzing."""

import numpy as np
import pytest
from ucip.core.registry import get_registry
from ucip.core.schemas import EngineRequest

RNG = np.random.default_rng(0)
NOISE = RNG.normal(size=60).tolist()
CONST = [5.0] * 60
LOOPS = {"edges": [[0, 0], [0, 0], [0, 0]]}

CASES = [
    ("numerical", "quad", dict(expression="exp(-x)", lower=0, upper=1e300), "larger than 1e+100 in magnitude"),
    ("uncertainty", "linear_propagation", dict(expression="x1 + x2", means={"x1": 1, "x2": 2},
                                               std={"x1": 1e300, "x2": 1}), "larger than 1e+100 in magnitude"),
    ("forecasting", "var", dict(series={"a": CONST, "b": NOISE}), "constant series cannot enter a VAR"),
    ("causal", "discovery_granger", dict(data={"x": CONST, "y": NOISE}), "is constant: Granger tests"),
    ("causal", "estimate_did", dict(data={"unit": [1] * 4, "time": [0, 1, 0, 1], "y": [1.0, 2.0, 1.5, 3.0],
                                          "treated": [0, 0, 1, 1]}, treatment_start=1), "at least two units"),
    ("anomaly_detection", "ensemble_outliers", dict(data=[[1.0, float(i % 7)] for i in range(40)]),
     "a feature is constant"),
    ("complexity_analysis", "scaling_law_fit", dict(x=[10.0] * 20, y=[float(i + 1) for i in range(20)]),
     "at least 3 distinct x values"),
    ("graph", "community_detection", dict(graph=LOOPS), "no edges between distinct nodes"),
    ("resilience", "stress_test", dict(graph=LOOPS, scenarios=[{"name": "s", "remove_nodes": [0]}]),
     "no edges between distinct nodes"),
    ("inverse_problems", "truncated_svd", dict(A=[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], b=[1.0, 2.0, 3.0]),
     "numerical rank 0"),
    ("scientific_discovery", "dmd", dict(snapshots=[[0.0, 0.0]] * 10), "snapshots are all zero"),
    ("forecasting", "arima", dict(y=NOISE, horizon=4, order=[1, 0, 0], seasonal_order=[1, 0, 0, 0]),
     "seasonal model needs a period s >= 2"),
    ("machine_learning", "supervised", dict(X=[[1.0, 2.0]] * 40, y=[float(i) for i in range(40)], task="regression",
                                            model="linear"), "all rows fall in one group"),
    # a repeated state name made the CTL checker index past its state table (IndexError)
    ("formal_verification", "ctl_check", dict(states=["a", "b", "a"], initial=["a"], transitions=[["a", "b"], ["b", "a"]],
                                              labels={"p": ["a"]}, formula="AG p"), "duplicate state names: ['a']"),
    ("formal_verification", "dtmc_reachability", dict(states=["a", "b", "b"], transitions=[["a", "b", 1.0], ["b", "b", 1.0]],
                                                      initial="a", target=["b"]), "duplicate state names: ['b']"),
]


@pytest.mark.parametrize("case", range(len(CASES)), ids=[f"{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_degenerate_input_fails_with_a_clear_message(case):
    engine, algo, inputs, message = CASES[case]
    r = get_registry().get(engine).execute(EngineRequest(engine_id=engine, algorithm_id=algo, inputs=inputs, seed=0))
    assert r.status.value == "failed", r.outputs
    assert r.errors[0].startswith("InputValidationError"), r.errors
    assert message in r.errors[0], r.errors


def test_infinity_still_means_an_infinite_limit():
    r = get_registry().get("numerical").execute(EngineRequest(
        engine_id="numerical", algorithm_id="quad", inputs=dict(expression="exp(-x)", lower=0, upper=float("inf"))))
    assert r.status.value == "succeeded" and abs(r.outputs["value"] - 1) < 1e-8


TENTHS = [0.1] * 20  # np.std(TENTHS) is ~1.4e-17, not 0
GRID = [[i // 5, i % 5] for i in range(20)]


@pytest.mark.parametrize(("engine", "algo", "inputs", "message"), [
    ("visualization", "correlation_heatmap", dict(data={"a": NOISE[:20], "b": TENTHS, "c": NOISE[20:40]}),
     "constant columns have undefined correlation: ['b']"),
    ("complexity_analysis", "entropy_measures", dict(series=[0.1] * 100), "constant series"),
    ("spatial", "spatial_autocorrelation", dict(values=TENTHS, coordinates=GRID), "values are constant"),
])
def test_constant_data_is_detected_exactly(engine, algo, inputs, message):
    """np.std([0.1] * n) is ~1e-17, not 0, so a `std == 0` guard let constant data through to fail later (a
    LinAlgError in hierarchical clustering, for the heatmap). The guards now test the range exactly."""
    assert np.std(TENTHS) != 0 and np.std([0.1] * 100) != 0  # the floating-point fact the old guards missed
    r = get_registry().get(engine).execute(EngineRequest(engine_id=engine, algorithm_id=algo, inputs=inputs, seed=0))
    assert r.status.value == "failed" and r.errors[0].startswith("InputValidationError") and message in r.errors[0], \
        r.errors


def test_non_finite_numbers_in_a_result_are_flagged():
    """The safety net in Engine.execute: a result holding inf/NaN carries a failed finite_outputs check."""
    from ucip.core.engine import non_finite_paths

    assert non_finite_paths({"a": [1.0, float("inf")], "b": np.array([[0.0, np.nan]])}) == ["outputs.a[1]",
                                                                                           "outputs.b[0][1]"]
    assert non_finite_paths({"a": [1.0, 2.0], "n": 3, "s": "inf"}) == []
    # KL divergence between distributions with disjoint support is +inf: legitimate, but flagged as non-finite
    r = get_registry().get("information_theory").execute(EngineRequest(
        engine_id="information_theory", algorithm_id="divergence", inputs=dict(p=[1.0, 0.0], q=[0.0, 1.0])))
    assert r.status.value == "succeeded", r.errors
    flagged = [c for c in r.validation.checks if c["name"] == "finite_outputs"]
    assert flagged and not flagged[0]["passed"] and any("non-finite" in w for w in r.warnings)


@pytest.mark.parametrize(("algo", "extra"), [
    ("supervised", dict(params={"n_neighbors": 0})),
    ("hyperparameter_search", dict(param_grid={"n_neighbors": [3, -2]})),
])
def test_out_of_range_hyperparameters_are_input_errors(algo, extra):
    """scikit-learn's own constraints run when the estimator is built, not deep inside fit or a CV loop."""
    X = RNG.normal(size=(60, 2))
    inputs = dict(X=X.tolist(), y=(X @ [1.0, 2.0]).tolist(), task="regression", model="knn", **extra)
    r = get_registry().get("machine_learning").execute(EngineRequest(
        engine_id="machine_learning", algorithm_id=algo, inputs=inputs, seed=0))
    assert r.status.value == "failed" and r.errors[0].startswith("InputValidationError"), r.errors
    assert "invalid hyperparameter for 'knn'" in r.errors[0] and "n_neighbors" in r.errors[0]


def test_an_open_mcmc_bound_is_null_not_a_huge_number():
    """JSON has no infinity, so a one-sided support such as sigma > 0 is written [0, null]. A huge finite stand-in
    (1e300) is rejected by the magnitude cap with a message that says so."""
    y = (5 + RNG.normal(size=40)).tolist()
    base = dict(parameters=["mu", "sigma"], log_likelihood="-log(sigma) - (y - mu)^2 / (2*sigma^2)",
                log_prior="-log(sigma)", data={"y": y}, initial={"mu": 5.0, "sigma": 1.0}, n_steps=2000, burn_in=500)
    eng = get_registry().get("probability")
    ok = eng.execute(EngineRequest(engine_id="probability", algorithm_id="metropolis_hastings", seed=1,
                                   inputs={**base, "bounds": {"sigma": [0.0, None]}}))
    assert ok.status.value == "succeeded", ok.errors
    assert abs(ok.outputs["parameters"]["mu"]["mean"] - np.mean(y)) < 0.2
    huge = eng.execute(EngineRequest(engine_id="probability", algorithm_id="metropolis_hastings", seed=1,
                                     inputs={**base, "bounds": {"sigma": [0.0, 1e300]}}))
    assert huge.status.value == "failed" and "for an open bound use null" in huge.errors[0]
