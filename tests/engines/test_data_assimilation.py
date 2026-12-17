import math

import numpy as np
import pytest

DT = 1.0
F_CV = [[1, DT], [0, 1]]
H_POS = [[1, 0]]


def _cv_sim(T=200, q=0.01, r=1.0, seed=0):
    rng = np.random.default_rng(seed)
    F = np.array(F_CV, float)
    Q = q * np.array([[DT ** 3 / 3, DT ** 2 / 2], [DT ** 2 / 2, DT]])
    x = np.array([0.0, 1.0]) + rng.normal(0, 1.0, 2)  # truth drawn from the prior N(x0, P0)
    xs, ys = [], []
    for _ in range(T):
        xs.append(x.copy())
        ys.append([x[0] + rng.normal(0, math.sqrt(r))])
        x = F @ x + rng.multivariate_normal(np.zeros(2), Q)
    return np.array(xs), np.array(ys), Q


def _cv_inputs(T=200, seed=0):
    xt, ys, Q = _cv_sim(T, seed=seed)
    return dict(state_vars=["pos", "vel"], transition_matrix=F_CV, observation_matrix=H_POS, Q=Q.tolist(), R=1.0,
                x0=[0.0, 1.0], P0=[1.0, 1.0], observations=ys.tolist(), x_true=xt.tolist())


def test_kalman_constant_velocity_benchmark(run):
    r = run("data_assimilation", "kalman_filter", **_cv_inputs())
    o = r.outputs
    fm = o["filter_vs_measurement"]["pos"]
    assert fm["filter_rmse"] < fm["measurement_rmse"]
    assert o["smoother_error"]["total_rmse"] <= o["filter_error"]["total_rmse"]
    assert o["consistency"]["nees_consistent"] and o["consistency"]["nis_consistent"]
    assert o["filterpy_max_abs_difference"] < 1e-8
    assert np.isfinite(o["log_likelihood"]) and r.validation.state.value == "passed"


def test_kalman_missing_observations_and_misspecified_R(run):
    inp = _cv_inputs()
    obs = [row if k % 3 else [None] for k, row in enumerate(inp["observations"])]
    r = run("data_assimilation", "kalman_filter", **{**inp, "observations": obs})
    assert r.outputs.get("filterpy_max_abs_difference") is None
    assert r.outputs["filter_error"]["total_rmse"] < 2
    bad = run("data_assimilation", "kalman_filter", **{**inp, "R": 0.01})
    assert not bad.outputs["consistency"]["nis_consistent"] and bad.warnings


def test_enkf_converges_to_kf(run):
    inp = _cv_inputs(T=60)
    kf = run("data_assimilation", "kalman_filter", **inp)
    en = run("data_assimilation", "ensemble_kalman_filter", n_ensemble=4000, **inp)
    diff = np.abs(np.array(en.outputs["filtered_mean"]) - np.array(kf.outputs["filtered_mean"])).max()
    assert diff < 0.15
    sd_ratio = np.array(en.outputs["ensemble_spread"])[-1] / np.array(kf.outputs["filtered_std"])[-1]
    assert np.all(np.abs(sd_ratio - 1) < 0.1)
    small = run("data_assimilation", "ensemble_kalman_filter", n_ensemble=10, **inp)
    assert any("ensemble size" in w for w in small.warnings)
    again = run("data_assimilation", "ensemble_kalman_filter", n_ensemble=10, **inp)
    assert again.outputs["filtered_mean"] == small.outputs["filtered_mean"]


def _pendulum(T=150, dt=0.05, seed=1):
    rng = np.random.default_rng(seed)
    g = 9.81
    x = np.array([1.2, 0.0])
    xs, ys = [], []

    def f(x):
        return np.array([x[1], -g * math.sin(x[0])])

    for _ in range(T):
        xs.append(x.copy())
        ys.append([math.sin(x[0]) + rng.normal(0, 0.1)])
        for _ in range(5):  # RK4 truth with substeps
            h = dt / 5
            k1 = f(x)
            k2 = f(x + h / 2 * k1)
            k3 = f(x + h / 2 * k2)
            k4 = f(x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return dict(state_vars=["theta", "omega"], transition={"theta": "omega", "omega": "-g*sin(theta)"}, continuous=True,
                dt=dt, substeps=5, parameters={"g": g}, observation={"y": "sin(theta)"}, Q=[1e-6, 1e-4], R=0.01,
                x0=[1.0, 0.0], P0=[0.1, 0.1], observations=ys, x_true=np.array(xs).tolist())


@pytest.mark.parametrize("alg", ["extended_kalman_filter", "unscented_kalman_filter"])
def test_nonlinear_filters_pendulum(run, alg):
    inp = _pendulum()
    r = run("data_assimilation", alg, **inp)
    err = r.outputs["filter_error"]["state_rmse"]
    assert err[0] < 0.08 and err[1] < 0.3
    assert np.isfinite(r.outputs["log_likelihood"])


def test_particle_filter_growth_model(run):
    # univariate nonstationary growth model (discrete, bimodal posteriors)
    rng = np.random.default_rng(4)
    T = 50
    x = 0.1
    xs, ys = [], []
    for _k in range(T):
        xs.append([x])
        ys.append([x ** 2 / 20 + rng.normal(0, 1)])
        x = x / 2 + 25 * x / (1 + x ** 2) + rng.normal(0, math.sqrt(10))
    inp = dict(state_vars=["x"], transition={"x": "x/2 + 25*x/(1 + x**2)"}, observation={"y": "x**2/20"}, Q=10.0, R=1.0,
               x0=[0.0], P0=5.0, observations=ys, x_true=xs)
    pf = run("data_assimilation", "particle_filter", n_particles=3000, **inp)
    ekf = run("data_assimilation", "extended_kalman_filter", expect_success=False, **inp)
    o = pf.outputs
    assert o["filter_error"]["total_rmse"] < 8 and o["n_resamples"] > 0 and np.isfinite(o["log_likelihood"])
    if ekf.status.value == "succeeded":
        assert o["filter_error"]["total_rmse"] < ekf.outputs["filter_error"]["total_rmse"]
    again = run("data_assimilation", "particle_filter", n_particles=3000, **inp)
    assert again.outputs["filtered_mean"] == o["filtered_mean"]


def test_sensor_fusion(run):
    r = run("data_assimilation", "sensor_fusion", measurements=[
        {"value": [10.0], "covariance": 4.0, "name": "a"}, {"value": [12.0], "covariance": 1.0, "name": "b"}])
    assert abs(r.outputs["fused_mean"][0] - (10 / 4 + 12) / (1 / 4 + 1)) < 1e-12
    assert abs(r.outputs["fused_std"][0] - math.sqrt(0.8)) < 1e-12 and not r.outputs["inconsistent_sensors"]
    bad = run("data_assimilation", "sensor_fusion", measurements=[
        {"value": [10.0], "covariance": 0.01, "name": "a"}, {"value": [10.1], "covariance": 0.01, "name": "b"},
        {"value": [15.0], "covariance": 0.01, "name": "c"}])
    assert "c" in bad.outputs["inconsistent_sensors"]
    # partial sensors (one sees x, one sees x+y, one sees y) and covariance intersection
    part = run("data_assimilation", "sensor_fusion", measurements=[
        {"value": [1.0], "covariance": 1.0, "observation_matrix": [[1, 0]]},
        {"value": [3.0], "covariance": 1.0, "observation_matrix": [[1, 1]]},
        {"value": [2.0], "covariance": 1.0, "observation_matrix": [[0, 1]]}])
    assert np.allclose(part.outputs["fused_mean"], [1.0, 2.0])
    ci = run("data_assimilation", "sensor_fusion", method="covariance_intersection", measurements=[
        {"value": [0.0, 0.0], "covariance": [[1, 0], [0, 4]]}, {"value": [0.5, 0.5], "covariance": [[4, 0], [0, 1]]}])
    assert abs(sum(ci.outputs["ci_weights"]) - 1) < 1e-9 and np.all(np.array(ci.outputs["fused_std"]) < 2)


def test_3dvar_linear_equals_kalman_and_nonlinear(run):
    r = run("data_assimilation", "variational_3dvar", state_vars=["a", "b", "c"], background=[1.0, 2.0, 3.0],
            B=[[1, 0.5, 0], [0.5, 1, 0.2], [0, 0.2, 1]], observations=[1.5, None], R=[0.25, 0.25],
            observation_matrix=[[1, 1, 0], [0, 0, 1]])
    assert r.outputs["kalman_update_difference"] < 1e-6 and r.validation.state.value in ("passed", "warning")
    nl = run("data_assimilation", "variational_3dvar", state_vars=["x", "y"], background=[1.0, 1.0], B=1.0,
             observations=[math.sqrt(2.0 ** 2 + 0.5 ** 2)], R=1e-4, observation={"rng": "sqrt(x**2 + y**2)"},
             x_true=[2.0, 0.5])
    xa = nl.outputs["analysis"]
    assert abs(math.hypot(*xa) - math.hypot(2.0, 0.5)) < 1e-2 and nl.outputs["converged"]


def test_4dvar_equals_smoother_with_q0_and_lorenz(run):
    xt, ys, _ = _cv_sim(T=30, q=0.0)
    base = dict(state_vars=["pos", "vel"], transition_matrix=F_CV, observation_matrix=H_POS, R=1.0, x0=[0.0, 0.5],
                P0=[4.0, 1.0], observations=ys.tolist(), x_true=xt.tolist())
    v = run("data_assimilation", "variational_4dvar", Q=0.0, **base)
    k = run("data_assimilation", "kalman_filter", Q=0.0, **base)
    assert np.allclose(v.outputs["analysis_initial_state"], k.outputs["smoothed_mean"][0], atol=1e-4)
    assert v.outputs["gradient_check_relative_error"] < 1e-4
    # Lorenz-63, observe x and z every step
    rng = np.random.default_rng(0)
    sig, rho, beta, dt = 10.0, 28.0, 8 / 3, 0.01

    def f(x):
        return np.array([sig * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]])

    x = np.array([1.0, 1.0, 20.0])
    xs = []
    for _ in range(80):
        xs.append(x.copy())
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    xs = np.array(xs)
    obs = (xs[:, [0, 2]] + rng.normal(0, 0.5, (80, 2))).tolist()
    lz = run("data_assimilation", "variational_4dvar", state_vars=["x", "y", "z"], continuous=True, dt=dt,
             transition={"x": "s*(y - x)", "y": "x*(r - z) - y", "z": "x*y - b*z"}, parameters={"s": sig, "r": rho, "b": beta},
             observation={"ox": "x", "oz": "z"}, Q=0.0, R=0.25, x0=[2.0, 3.0, 18.0], P0=4.0, observations=obs,
             x_true=xs.tolist())
    o = lz.outputs
    assert o["analysis_error"]["total_rmse"] < 0.5 * o["background_error"]["total_rmse"]
    assert np.allclose(o["analysis_initial_state"], [1, 1, 20], atol=0.5)
    assert o["gradient_check_relative_error"] < 1e-4


def test_ode_sequential_assimilation_with_parameter(run):
    rng = np.random.default_rng(7)
    r_true, K = 0.6, 50.0
    t = np.linspace(0.5, 15, 30)
    N = K / (1 + (K / 2.0 - 1) * np.exp(-r_true * t))
    y = N + rng.normal(0, 1.0, t.size)
    res = run("data_assimilation", "ode_sequential_assimilation", equations={"N": "r*N*(1 - N/K)"}, state_vars=["N"],
              parameters={"r": 0.3, "K": K}, estimate_parameters={"r": 0.2}, x0=[2.0], x0_std=0.5, t_obs=t.tolist(),
              observations={"N": y.tolist()}, obs_std=1.0, n_ensemble=200, x_true={"N": N.tolist()})
    o = res.outputs
    assert abs(o["parameter_estimates"]["r"]["mean"] - r_true) < 0.1
    assert o["errors"]["N"]["analysis_rmse"] < o["errors"]["N"]["measurement_rmse"]


def test_invalid_inputs(run):
    inp = _cv_inputs(T=10)
    r = run("data_assimilation", "kalman_filter", expect_success=False, **{**inp, "R": -1.0})
    assert r.status.value == "failed"
    r = run("data_assimilation", "extended_kalman_filter", expect_success=False,
            **{**_pendulum(T=5), "transition": {"theta": "omega", "omega": "__import__('os').system('x')"}})
    assert r.status.value == "failed"
    r = run("data_assimilation", "kalman_filter", expect_success=False, **{**inp, "observations": [[1.0, 2.0]]})
    assert r.status.value == "failed"
