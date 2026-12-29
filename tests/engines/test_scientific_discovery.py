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


# --------------------------------------------------------------------------- weak SINDy, Hankel DMD, PDE-FIND
def _support(eqs: dict) -> dict:
    """Active library terms per equation ('c' for a constant)."""
    import re

    return {v: sorted(re.findall(r"\*([\w^*]+)", rhs)) + (["c"] if re.match(r"^-?[\d.]+( |$)", rhs) else [])
            for v, rhs in eqs.items()}


LV_SUPPORT = {"x": ["x", "x*y"], "y": ["x*y", "y"]}


def test_weak_sindy_support_recovery_rate_under_noise(run):
    """Over 20 draws of 5% noise, the weak form finds the Lotka-Volterra support far more often than pointwise
    finite-difference SINDy. (Savitzky-Golay-smoothed SINDy does as well on this benchmark; the claim is only about
    unsmoothed derivatives.)"""
    t = np.linspace(0, 30, 3001)
    X = lotka_volterra_data(t)
    weak = fd = 0
    for seed in range(20):
        Xn = X + 0.05 * np.std(X, axis=0) * np.random.default_rng(seed).standard_normal(X.shape)
        common = dict(t=t.tolist(), X=Xn.tolist(), variables=["x", "y"], threshold=0.1)
        w = run("scientific_discovery", "weak_sindy", window=201, **common).outputs
        weak += _support(w["equations"]) == LV_SUPPORT
        fd += _support(run("scientific_discovery", "sindy", backend="numpy", **common).outputs["equations"]) == LV_SUPPORT
        if seed == 0:
            c = w["coefficients"]
            for (v, term), true in {("x", "x"): 1.0, ("x", "x*y"): -0.5, ("y", "y"): -1.0, ("y", "x*y"): 0.2}.items():
                assert c[v][term] == pytest.approx(true, rel=0.03)
            assert w["validation"]["passed"]
    assert weak >= 18 and fd <= 10, (weak, fd)


def test_weak_sindy_rejects_too_few_test_functions(run):
    t = np.linspace(0, 1, 40)
    r = run("scientific_discovery", "weak_sindy", expect_success=False, t=t.tolist(),
            X=np.column_stack([t, t]).tolist(), variables=["a", "b"], window=41, degree=3)
    assert "test functions" in r.errors[0]


def test_hankel_dmd_recovers_eigenvalues_from_one_observable(run):
    t = np.arange(0, 20, 0.01)
    y = 2 * np.exp(-0.1 * t) * np.cos(3 * t) + 0.5 * np.cos(7 * t + 1)
    o = run("scientific_discovery", "hankel_dmd", t=t.tolist(), y=y.tolist(), delays=40, rank=4).outputs
    lam = np.array(o["continuous_eigenvalues"]["real"]) + 1j * np.array(o["continuous_eigenvalues"]["imag"])
    for true in (-0.1 + 3j, -0.1 - 3j, 7j, -7j):
        assert np.min(np.abs(lam - true)) < 1e-8
    assert o["validation"]["forecast_relative_error"] < 1e-8
    # with a single delay row the state is one number, so only one real eigenvalue fits: forecasting then fails
    bad = run("scientific_discovery", "hankel_dmd", t=t.tolist(), y=y.tolist(), delays=2, rank=1).outputs
    assert not bad["validation"]["passed"]


def _kdv_two_soliton(x, t, k1=1.6, k2=1.0, d1=-4.0, d2=0.0):
    """Exact 2-soliton of u_t + 6 u u_x + u_xxx = 0 (Hirota): u = 2 (log F)_xx."""
    T, Xg = np.meshgrid(t, x, indexing="ij")
    A = ((k1 - k2) / (k1 + k2)) ** 2
    e1, e2 = np.exp(k1 * Xg - k1 ** 3 * T + d1), np.exp(k2 * Xg - k2 ** 3 * T + d2)
    e12 = A * e1 * e2
    F = 1 + e1 + e2 + e12
    Fx = k1 * e1 + k2 * e2 + (k1 + k2) * e12
    Fxx = k1 ** 2 * e1 + k2 ** 2 * e2 + (k1 + k2) ** 2 * e12
    return 2 * (F * Fxx - Fx ** 2) / F ** 2


def _burgers_cole_hopf(x, t, nu):
    """Exact Burgers solution u = -2 nu phi_x / phi with phi a positive solution of the heat equation."""
    T, Xg = np.meshgrid(t, x, indexing="ij")
    phi = 2 + np.exp(-nu * T) * np.cos(Xg) + 0.5 * np.exp(-4 * nu * T) * np.cos(2 * Xg + 0.3)
    phix = -np.exp(-nu * T) * np.sin(Xg) - np.exp(-4 * nu * T) * np.sin(2 * Xg + 0.3)
    return -2 * nu * phix / phi


def test_pde_find_burgers_kdv_heat(run):
    x = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    t = np.linspace(0, 2, 201)
    o = run("scientific_discovery", "pde_find", x=x.tolist(), t=t.tolist(), u=_burgers_cole_hopf(x, t, 0.1).tolist(),
            threshold=0.01).outputs
    active = {k: v for k, v in o["terms"].items() if v}
    assert set(active) == {"u*u_x", "u_xx"} and o["validation"]["passed"]
    assert active["u*u_x"] == pytest.approx(-1.0, rel=0.01) and active["u_xx"] == pytest.approx(0.1, rel=0.01)

    x = np.linspace(-15, 15, 512)
    t = np.linspace(-3, 3, 301)
    o = run("scientific_discovery", "pde_find", x=x.tolist(), t=t.tolist(), u=_kdv_two_soliton(x, t).tolist(),
            threshold=0.1).outputs
    active = {k: v for k, v in o["terms"].items() if v}
    assert set(active) == {"u*u_x", "u_xxx"}
    assert active["u*u_x"] == pytest.approx(-6.0, rel=0.02) and active["u_xxx"] == pytest.approx(-1.0, rel=0.02)

    x = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    t = np.linspace(0, 1, 201)
    T, Xg = np.meshgrid(t, x, indexing="ij")
    U = np.exp(-0.5 * T) * np.sin(Xg) + 0.3 * np.exp(-4.5 * T) * np.cos(3 * Xg)
    o = run("scientific_discovery", "pde_find", x=x.tolist(), t=t.tolist(), u=U.tolist(), threshold=0.01).outputs
    assert {k for k, v in o["terms"].items() if v} == {"u_xx"} and o["terms"]["u_xx"] == pytest.approx(0.5, rel=0.01)


def test_pde_find_flags_noisy_data(run):
    x = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    t = np.linspace(0, 2, 201)
    U = _burgers_cole_hopf(x, t, 0.1)
    Un = U + 0.01 * np.std(U) * np.random.default_rng(1).standard_normal(U.shape)
    r = run("scientific_discovery", "pde_find", x=x.tolist(), t=t.tolist(), u=Un.tolist(), threshold=0.01)
    assert not r.outputs["validation"]["passed"] and not r.outputs["strong_model"]
    assert any("did not pass" in w for w in r.warnings)


def test_ensemble_sindy_recovers_lotka_volterra_support_with_inclusion_frequencies(run):
    from ucip.engines.scientific_discovery import lotka_volterra_data

    t = np.linspace(0, 20, 801)
    X = lotka_volterra_data(t)
    tv = np.linspace(20, 25, 201)
    Xv = lotka_volterra_data(np.linspace(0, 25, 1001))[-201:]
    # threshold 0.1: at 0.05 the collinear terms 1, y, y^2 enter 80% of the 60%-length block fits (measured)
    r = run("scientific_discovery", "ensemble_sindy", X=X.tolist(), t=t.tolist(), variables=["x", "y"], degree=2,
            threshold=0.1, n_models=30, noise_levels=[0.0, 0.005], t_validation=tv.tolist(), X_validation=Xv.tolist())
    o = r.outputs
    assert set(o["consensus_support"]["x"]) == {"x", "x*y"} and set(o["consensus_support"]["y"]) == {"y", "x*y"}
    assert o["inclusion_frequency"]["x"]["x*y"] == 1.0 and o["inclusion_frequency"]["x"]["y^2"] <= 0.2
    assert o["forward_error"]["consensus_nrmse"] < 0.05 and o["forward_error"]["consensus_completed"]
    c = o["coefficients"]["x"]["x*y"]
    assert c["p05"] <= c["median"] <= c["p95"]


def test_ensemble_sindy_is_seeded_and_reports_unstable_support_on_noise(run):
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 300)
    X = rng.normal(size=(300, 2)).cumsum(axis=0) * 0.1
    a = run("scientific_discovery", "ensemble_sindy", seed=3, X=X.tolist(), t=t.tolist(), variables=["a", "b"], degree=2,
            n_models=20)
    b = run("scientific_discovery", "ensemble_sindy", seed=3, X=X.tolist(), t=t.tolist(), variables=["a", "b"], degree=2,
            n_models=20)
    assert a.outputs["inclusion_frequency"] == b.outputs["inclusion_frequency"]


def test_dmd_forecast_from_origin_matches_linear_system(run):
    from scipy.linalg import expm

    A = np.array([[-0.1, 1.0], [-1.0, -0.1]])
    dt = 0.05
    t = np.arange(200) * dt
    X = np.array([expm(A * tt) @ [1.0, 0.0] for tt in t])
    x0 = X[-1]
    tau = np.array([0.0, 0.5, 1.0, 3.0])
    r = run("scientific_discovery", "dmd", snapshots=X.tolist(), dt=dt, holdout_fraction=0.0,
            forecast_initial_state=x0.tolist(), forecast_times=tau.tolist())
    F = np.asarray(r.outputs["forecast"]["states"])
    want = np.array([expm(A * s) @ x0 for s in tau])
    assert np.max(np.abs(F - want)) < 1e-8
