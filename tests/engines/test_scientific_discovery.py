import numpy as np
import pytest
from scipy.integrate import solve_ivp
from ucip.engines.scientific_discovery import lotka_volterra_data, polynomial_library, stlsq

E = "scientific_discovery"
T = np.linspace(0, 20, 2001)
LV = lotka_volterra_data(T)


def _coef(o, var, term):
    return o["coefficients"][var].get(term, 0.0)


def test_benchmark_lotka_volterra_clean(run):
    r = run(E, "sindy", t=T.tolist(), X=LV.tolist(), variables=["x", "y"], threshold=0.05)
    o = r.outputs
    truth = {("x", "x"): 1.0, ("x", "x*y"): -0.5, ("y", "y"): -1.0, ("y", "x*y"): 0.2}
    for (v, term), val in truth.items():
        assert abs(_coef(o, v, term) - val) < 0.05 * abs(val)
    assert o["n_active_terms"] == 4 and o["label"] == "candidate"
    assert o["validation"]["passed"] and o["validation"]["simulation_nrmse"] < 1e-2
    assert o["cross_check"]["same_support"] and o["cross_check"]["max_coefficient_difference"] < 1e-8
    assert "\\dot{x}" in o["latex"]["x"]


def test_benchmark_lotka_volterra_noisy_support(run):
    rng = np.random.default_rng(0)
    Xn = LV + 0.01 * LV.std(0) * rng.normal(size=LV.shape)
    o = run(E, "sindy", t=T.tolist(), X=Xn.tolist(), variables=["x", "y"], threshold=0.05,
            differentiation="savgol", savgol_window=31).outputs
    support = {v: {k for k, c in o["coefficients"][v].items() if c != 0} for v in ("x", "y")}
    assert support == {"x": {"x", "x*y"}, "y": {"y", "x*y"}}
    assert o["validation"]["passed"]


def test_benchmark_lorenz_support(run):
    s = solve_ivp(lambda t, z: [10 * (z[1] - z[0]), z[0] * (28 - z[2]) - z[1], z[0] * z[1] - 8 / 3 * z[2]], (0, 10),
                  [-8, 7, 27], t_eval=np.arange(0, 10, 0.002), rtol=1e-10, atol=1e-10)
    o = run(E, "sindy", t=s.t.tolist(), X=s.y.T.tolist(), variables=["x", "y", "z"], threshold=0.5, backend="numpy").outputs
    support = {v: {k for k, c in o["coefficients"][v].items() if c != 0} for v in ("x", "y", "z")}
    assert support == {"x": {"x", "y"}, "y": {"x", "y", "x*z"}, "z": {"z", "x*y"}}
    assert abs(_coef(o, "x", "y") - 10) < 0.2 and abs(_coef(o, "y", "x") - 28) < 0.5 and abs(_coef(o, "z", "z") + 8 / 3) < 0.05


def test_benchmark_failure_on_pure_noise(run):
    rng = np.random.default_rng(1)
    r = run(E, "sindy", t=np.linspace(0, 10, 1000).tolist(), X=rng.normal(size=(1000, 2)).tolist(), variables=["x", "y"])
    o = r.outputs
    assert o["strong_model"] is False and not o["validation"]["passed"]
    assert o["validation"]["min_derivative_r2"] < 0.2
    assert r.validation.state.value == "warning"


def test_benchmark_buckingham_pendulum(run):
    o = run(E, "buckingham_pi", variables={"T": "T", "L": "L", "g": "L/T^2", "m": "M"}, target="T").outputs
    assert o["n_groups"] == 1
    g = o["groups"][0]["exponents"]
    assert g == {"T": "1", "g": "1/2", "L": "-1/2"} and o["groups"][0]["expression"] == "T*sqrt(g)/sqrt(L)"
    d = run(E, "buckingham_pi", variables={"F": {"M": 1, "L": 1, "T": -2}, "rho": "M/L^3", "v": "L/T", "D": "L",
                                           "mu": "M/(L*T)"}, target="F").outputs
    assert d["n_groups"] == 2 and d["validation"]["groups_dimensionless"]


def test_stlsq_and_library():
    lib = polynomial_library(["x", "y"], 2)
    assert lib.names == ["1", "x", "y", "x^2", "x*y", "y^2"]
    rng = np.random.default_rng(0)
    Xs = rng.normal(size=(200, 2))
    dX = (3 * Xs[:, 0] - 2 * Xs[:, 0] * Xs[:, 1])[:, None]
    xi = stlsq(lib(Xs), dX, 0.1)[:, 0]
    assert np.allclose(xi, [0, 3, 0, 0, -2, 0], atol=1e-10)


def test_symbolic_regression_pareto(run):
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 3, size=(300, 2))
    y = 2.5 * X[:, 0] ** 2 - 1.3 * np.sin(X[:, 1]) + 0.7 + 0.01 * rng.normal(size=300)
    o = run(E, "symbolic_regression", X=X.tolist(), y=y.tolist(), variables=["a", "b"], unary=["sin", "cos", "exp"], max_terms=3).outputs
    assert set(o["terms"]) == {"1", "a^2", "sin(b)"} and o["validation"]["passed"]
    assert [f["complexity"] for f in o["pareto_front"]][:3] == [0, 1, 2]
    reg = run(E, "pysr_regression", expect_success=False, X=X.tolist(), y=y.tolist(), variables=["a", "b"])
    assert "requires missing packages" in reg.errors[0]


def test_conservation_law_harmonic_oscillator(run):
    def ho(x0):
        t = np.linspace(0, 10, 2001)
        s = solve_ivp(lambda t, z: [z[1], -z[0]], (0, 10), x0, t_eval=t, rtol=1e-11, atol=1e-12)
        return {"t": t.tolist(), "X": s.y.T.tolist()}

    o = run(E, "conservation_laws", trajectories=[ho([1, 0]), ho([0.5, 1.2])], variables=["x", "v"],
            validation_trajectories=[ho([2, -1])]).outputs
    c = o["candidates"][0]["coefficients"]
    assert o["n_candidates"] == 1 and abs(c["x^2"] - 1) < 1e-6 and abs(c["v^2"] - 1) < 1e-6 and c["x*v"] == 0
    assert o["candidates"][0]["validated"] and o["validation"]["passed"]


def test_dmd_and_edmd(run):
    x = np.linspace(0, 1, 64)
    t = np.arange(400) * 0.02
    S = np.outer(np.cos(2 * t) * np.exp(-0.1 * t), np.sin(np.pi * x)) + np.outer(np.sin(2 * t) * np.exp(-0.1 * t), np.cos(np.pi * x))
    o = run(E, "dmd", snapshots=S.tolist(), dt=0.02).outputs
    assert o["rank"] == 2 and np.allclose(o["growth_rates"], -0.1, atol=1e-8)
    assert np.allclose(sorted(np.abs(o["frequencies"])), [1 / np.pi, 1 / np.pi], atol=1e-8)
    assert o["validation"]["passed"] and o["cross_check"]["max_eigenvalue_mismatch"] < 1e-8
    lam, mu = -0.3, -1.0
    tt = np.arange(0, 10, 0.01)
    s = solve_ivp(lambda _t, z: [lam * z[0], mu * (z[1] - z[0] ** 2)], (0, 10), [1.0, 0.5], t_eval=tt, rtol=1e-12, atol=1e-12)
    k = run(E, "koopman_edmd", t=tt.tolist(), X=s.y.T.tolist(), variables=["x", "y"], degree=2).outputs
    ev = np.array(k["continuous_eigenvalues"]["real"])
    for target in (0.0, lam, 2 * lam, mu):
        assert np.min(np.abs(ev - target)) < 1e-6
    assert k["validation"]["passed"]


def test_scaling_latent_hidden(run):
    rng = np.random.default_rng(0)
    L, g = rng.uniform(0.1, 10, 200), rng.uniform(1, 20, 200)
    Tp = 2 * np.pi * np.sqrt(L / g) * np.exp(0.01 * rng.normal(size=200))
    o = run(E, "scaling_law", X=np.c_[L, g].tolist(), y=Tp.tolist(), variables=["L", "g"],
            expected_exponents={"L": 0.5, "g": -0.5}).outputs
    assert all(v["within_ci"] for v in o["expected_comparison"].values()) and abs(o["prefactor"] - 2 * np.pi) < 0.1
    W = rng.normal(size=(2, 30))
    tt = np.linspace(0, 20, 1001)
    lat = run(E, "latent_sindy", t=tt.tolist(), X=(lotka_volterra_data(tt) @ W).tolist(), n_components=2).outputs
    assert lat["projection_error"] < 1e-10 and lat["validation"]["passed"]
    t = np.linspace(0, 30, 3001)
    s = solve_ivp(lambda _t, z: [z[1], -z[0]], (0, 30), [1, 0], t_eval=t, rtol=1e-10)
    h1 = run(E, "hidden_variable_test", t=t.tolist(), X=s.y[:1].T.tolist(), variables=["x"], delay=20).outputs
    h2 = run(E, "hidden_variable_test", t=t.tolist(), X=s.y.T.tolist(), variables=["x", "v"], delay=20).outputs
    assert h1["hidden_state_indicated"] and not h2["hidden_state_indicated"] and h1["label"] == "heuristic"


def test_model_comparison_and_hypotheses(run):
    rng = np.random.default_rng(2)
    X = LV[::4] * (1 + 0.01 * rng.normal(size=LV[::4].shape))
    o = run(E, "model_comparison", t=T[::4].tolist(), X=X.tolist(), variables=["x", "y"], differentiation="savgol", savgol_window=11,
            models=[{"name": "LV", "equations": {"x": "a*x-b*x*y", "y": "-c*y+d*x*y"}, "parameters": {"a": 0.8, "b": 0.4, "c": 1.2, "d": 0.1}},
                    {"name": "linear", "equations": {"x": "a*x+b*y", "y": "c*x+d*y"}, "parameters": {"a": 0.1, "b": 0.1, "c": 0.1, "d": 0.1}}]).outputs
    assert o["best_by_bic"] == "LV" and o["best_by_validation"] == "LV"
    lv = next(m for m in o["models"] if m["name"] == "LV")
    assert abs(lv["parameters"]["b"] - 0.5) < 0.03
    h = run(E, "generate_hypotheses", equations={"x": "x - 0.5*x*y"}, invariants=["x^2 + v^2"],
            scaling_laws=[{"target": "T", "exponents": {"L": 0.5}}]).outputs
    assert h["n_hypotheses"] == 4 and all(x["status"] == "proposed" and x["falsification_criteria"] for x in h["hypotheses"])


@pytest.mark.parametrize("bad", [{"variables": ["x", "sin"]}, {"variables": ["x"]}])
def test_invalid_inputs(run, bad):
    r = run(E, "sindy", expect_success=False, t=T.tolist(), X=LV.tolist(), **bad)
    assert r.status.value == "failed"


def test_unsafe_dimension_string(run):
    r = run(E, "buckingham_pi", expect_success=False, variables={"a": "__import__('os')", "b": "L"})
    assert r.status.value == "failed"
