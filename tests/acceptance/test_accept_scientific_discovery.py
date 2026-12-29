"""Acceptance tests for scientific_discovery: known equations, noise-only data and out-of-family systems evaluated on
unseen trajectories, with structure (support) and prediction (independent re-simulation) scored separately."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

E = "scientific_discovery"
T = np.linspace(0, 20, 2001)
A_OSC = np.array([[0.0, 1.0], [-1.0, -0.1]])  # damped oscillator x' = y, y' = -x - 0.1 y


def _osc(x0):
    return np.array([expm(A_OSC * t) @ np.asarray(x0, float) for t in T])


def _pend(x0):
    s = solve_ivp(lambda _t, z: [z[1], -np.sin(z[0])], (T[0], T[-1]), x0, t_eval=T, rtol=1e-10, atol=1e-12)
    return s.y.T


def _support(o, var):
    return {k for k, c in o["coefficients"][var].items() if c != 0}


def _nrmse(Y, Yhat):
    return float(np.sqrt(np.mean((Y - Yhat) ** 2)) / np.std(Y))


@pytest.mark.acceptance(engine="scientific_discovery", kind="reference",
                        reference="known linear ODE: training and unseen trajectories from the matrix exponential; "
                                  "support compared with the true sparsity, prediction re-simulated by scipy from a third "
                                  "unseen initial condition")
def test_known_equation_structure_and_unseen_prediction(run):
    r = run(E, "sindy", t=T.tolist(), X=_osc([2.0, 0.0]).tolist(), variables=["x", "y"], threshold=0.05,
            t_validation=T.tolist(), X_validation=_osc([-1.0, 1.5]).tolist())
    o = r.outputs
    # structure, evaluated on its own
    assert _support(o, "x") == {"y"} and _support(o, "y") == {"x", "y"}
    assert o["coefficients"]["x"]["y"] == pytest.approx(1.0, rel=0.01)
    assert o["coefficients"]["y"]["x"] == pytest.approx(-1.0, rel=0.01)
    assert o["coefficients"]["y"]["y"] == pytest.approx(-0.1, rel=0.02)
    assert o["validation"]["data"] == "independent trajectory" and o["validation"]["passed"]
    # prediction, evaluated independently of the engine's own simulator: integrate the discovered linear part
    c = o["coefficients"]
    A_hat = np.array([[c["x"].get("x", 0.0), c["x"].get("y", 0.0)], [c["y"].get("x", 0.0), c["y"].get("y", 0.0)]])
    x0 = [0.5, -2.0]
    pred = solve_ivp(lambda _t, z: A_hat @ z, (T[0], T[-1]), x0, t_eval=T, rtol=1e-10, atol=1e-12).y.T
    assert _nrmse(_osc(x0), pred) < 0.01


@pytest.mark.acceptance(engine="scientific_discovery", kind="edge",
                        reference="noise-only inputs (white noise, a random walk, i.i.d. regression noise) must not yield "
                                  "a validated law: held-out validation fails and the result is flagged")
def test_noise_only_does_not_yield_a_confident_law(run):
    rng = np.random.default_rng(5)
    walk = np.cumsum(rng.normal(0, 0.1, (T.size, 2)), axis=0)  # smooth-looking but no deterministic dynamics
    r = run(E, "sindy", t=T.tolist(), X=walk.tolist(), variables=["x", "y"])
    assert r.outputs["strong_model"] is False and not r.outputs["validation"]["passed"]
    assert r.outputs["validation"]["min_derivative_r2"] < 0.2
    assert r.validation.state.value == "warning" and any("unsupported" in w for w in r.warnings)

    w = run(E, "weak_sindy", t=T.tolist(), X=rng.normal(size=(T.size, 2)).tolist(), variables=["x", "y"])
    assert w.outputs["strong_model"] is False and w.outputs["validation"]["min_weak_r2"] < 0.2
    assert w.validation.state.value == "warning"

    s = run(E, "symbolic_regression", X=rng.normal(size=(300, 2)).tolist(), y=rng.normal(size=300).tolist(),
            variables=["a", "b"])
    # BIC selects the intercept-only model and the hold-out check fails: no law is claimed
    assert s.outputs["complexity"] == 0 and not s.outputs["validation"]["passed"]
    assert s.validation.state.value == "warning"


@pytest.mark.acceptance(engine="scientific_discovery", kind="metamorphic",
                        reference="out-of-family pendulum y' = -sin x: a degree-2 polynomial library passes in-sample "
                                  "hold-out but fails on an unseen large-amplitude trajectory; adding the trig library "
                                  "(bringing the system in-family) recovers -sin(x) and passes the same unseen test")
def test_out_of_family_system_flagged_on_unseen_trajectory(run):
    train, unseen = _pend([1.0, 0.0]), _pend([2.8, 0.0])
    poly = run(E, "sindy", t=T.tolist(), X=train.tolist(), variables=["x", "y"], threshold=0.05,
               t_validation=T.tolist(), X_validation=unseen.tolist())
    v = poly.outputs["validation"]
    assert not v["passed"] and v["min_derivative_r2"] < 0.0 and v["simulation_nrmse"] > 0.5
    assert poly.validation.state.value == "warning"
    assert "sin(x)" not in poly.outputs["coefficients"]["y"]  # the true term is outside this library
    # documented limitation: the default hold-out (last 25% of the *training* trajectory, same amplitude) does not
    # detect the out-of-family model (derivative R^2 ~ 0.998); only an unseen trajectory outside the training range does
    insample = run(E, "sindy", t=T.tolist(), X=train.tolist(), variables=["x", "y"], threshold=0.05).outputs
    assert insample["validation"]["passed"] and insample["validation"]["min_derivative_r2"] > 0.99

    trig = run(E, "sindy", t=T.tolist(), X=train.tolist(), variables=["x", "y"], threshold=0.05, include_trig=True,
               t_validation=T.tolist(), X_validation=unseen.tolist()).outputs
    assert _support(trig, "x") == {"y"} and _support(trig, "y") == {"sin(x)"}
    assert trig["coefficients"]["y"]["sin(x)"] == pytest.approx(-1.0, rel=0.01)
    assert trig["validation"]["passed"] and trig["validation"]["simulation_nrmse"] < 0.01
