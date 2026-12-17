import math

import numpy as np
import pytest


def _logistic_data(seed=1, sigma=2.0):
    r, K, N0 = 0.5, 100.0, 5.0
    t = np.linspace(0, 20, 41)
    N = K / (1 + (K / N0 - 1) * np.exp(-r * t))
    y = N + np.random.default_rng(seed).normal(0, sigma, t.size)
    return t, y


LOGISTIC = dict(equations={"N": "r*N*(1 - N/K)"}, state_vars=["N"], initial_state={"N": 5.0})


def test_logistic_parameter_recovery(run):
    t, y = _logistic_data()
    r = run("inverse_problems", "ode_parameter_estimation", **LOGISTIC,
            parameters={"r": {"initial": 0.2, "lower": 0.01, "upper": 5}, "K": {"initial": 50, "lower": 1, "upper": 1000}},
            t=t.tolist(), observations={"N": y.tolist()}, n_starts=3, profile_points=9)
    est = r.outputs["estimates"]
    assert abs(est["r"] - 0.5) / 0.5 < 0.1 and abs(est["K"] - 100) / 100 < 0.1
    assert r.outputs["identifiability"]["fim_rank"] == 2
    assert all(pr["classification"].startswith("identifiable") for pr in r.outputs["profile_likelihood"].values())
    lo, hi = r.outputs["wald_intervals"]["r"]
    assert lo < 0.5 < hi
    assert 1.0 < r.outputs["noise_sigma_estimate"] < 3.5
    assert r.uncertainty and r.visualizations


def test_exponential_decay_with_initial_state(run):
    rng = np.random.default_rng(3)
    t = np.linspace(0, 5, 30)
    y = 10 * np.exp(-0.8 * t) + rng.normal(0, 0.1, t.size)
    r = run("inverse_problems", "ode_parameter_estimation", equations={"x": "-k*x"}, state_vars=["x"],
            initial_state={"x": 5.0}, parameters={"k": {"initial": 0.3, "lower": 0}},
            estimate_initial_state=["x"], t=t.tolist(), observations={"x": y.tolist()}, noise_sigma=0.1,
            profile_likelihood=False)
    est = r.outputs["estimates"]
    assert abs(est["k"] - 0.8) < 0.04 and abs(est["x(t0)"] - 10) < 0.3
    assert r.outputs["noise_sigma_estimate"] is None


def test_non_identifiable_product(run):
    # only the product a*b enters the dynamics -> FIM rank 1, flat profiles
    rng = np.random.default_rng(0)
    t = np.linspace(0, 4, 25)
    y = 3 * np.exp(-0.6 * t) + rng.normal(0, 0.02, t.size)
    r = run("inverse_problems", "ode_parameter_estimation", equations={"x": "-a*b*x"}, state_vars=["x"],
            initial_state={"x": 3.0},
            parameters={"a": {"initial": 1.0, "lower": 0.05, "upper": 20}, "b": {"initial": 1.0, "lower": 0.05, "upper": 20}},
            t=t.tolist(), observations={"x": y.tolist()}, n_starts=2, profile_points=7)
    ident = r.outputs["identifiability"]
    assert not ident["structurally_or_locally_identifiable"]
    assert any(pr["flat"] for pr in r.outputs["profile_likelihood"].values())
    assert any("identifiable" in w for w in r.warnings)
    assert abs(r.outputs["estimates"]["a"] * r.outputs["estimates"]["b"] - 0.6) < 0.02


def _blur_problem(n=64, sigma=0.003, seed=0):
    u = np.linspace(0, 1, n)
    A = np.exp(-((u[:, None] - u[None, :]) ** 2) / (2 * 0.03 ** 2)) / n
    x = np.sin(np.pi * u) + 0.5 * np.exp(-((u - 0.3) ** 2) / 0.005)
    b = A @ x + np.random.default_rng(seed).normal(0, sigma, n)
    return A, b, x


@pytest.mark.parametrize("selection", ["gcv", "lcurve", "discrepancy"])
def test_tikhonov_beats_naive(run, selection):
    A, b, x = _blur_problem()
    r = run("inverse_problems", "tikhonov_regularization", A=A.tolist(), b=b.tolist(), x_true=x.tolist(),
            noise_sigma=0.003, selection=selection)
    o = r.outputs
    # the L-curve corner is known to under-regularize somewhat on this problem; GCV/discrepancy do better
    tol = 0.5 if selection == "lcurve" else 0.25
    assert o["relative_error"] < tol and o["relative_error_naive"] > 10 * o["relative_error"]
    assert o["conditioning"]["ill_conditioned"]
    assert len(o["noise_propagated_std"]) == 64


def test_tikhonov_smoothing_operator_and_tsvd(run):
    A, b, x = _blur_problem()
    r = run("inverse_problems", "tikhonov_regularization", A=A.tolist(), b=b.tolist(), x_true=x.tolist(),
            regularization="second_difference")
    assert r.outputs["relative_error"] < 0.25
    t = run("inverse_problems", "truncated_svd", A=A.tolist(), b=b.tolist(), x_true=x.tolist(), selection="gcv")
    assert t.outputs["relative_error"] < 0.3 and t.outputs["k"] < 64
    assert t.outputs["relative_error_naive"] > 10 * t.outputs["relative_error"]
    d = run("inverse_problems", "truncated_svd", A=A.tolist(), b=b.tolist(), noise_sigma=0.003, selection="discrepancy")
    assert 1 <= d.outputs["k"] < 64


@pytest.mark.parametrize("method", ["fista", "ista", "lasso", "omp"])
def test_sparse_recovery(run, method):
    rng = np.random.default_rng(0)
    m, n = 60, 120
    A = rng.normal(size=(m, n)) / math.sqrt(m)
    x = np.zeros(n)
    x[[5, 40, 77, 101]] = [2.0, -1.5, 1.0, 3.0]
    b = A @ x + rng.normal(0, 0.01, m)
    kw = {"n_nonzero": 4} if method == "omp" else {"noise_sigma": 0.01}
    r = run("inverse_problems", "sparse_reconstruction", A=A.tolist(), b=b.tolist(), x_true=x.tolist(), method=method, **kw)
    o = r.outputs
    assert o["support_recall"] == 1.0 and o["relative_error"] < 0.05
    assert o["relative_error_min_norm"] > 0.3
    assert any("underdetermined" in w for w in r.warnings)


def test_bayesian_linear_gaussian_closed_form(run):
    rng = np.random.default_rng(2)
    A = rng.normal(size=(20, 3))
    x = np.array([1.0, -2.0, 0.5])
    b = A @ x + rng.normal(0, 0.1, 20)
    r = run("inverse_problems", "bayesian_linear_gaussian", A=A.tolist(), b=b.tolist(), prior_std=2.0, noise_std=0.1,
            x_true=x.tolist(), n_samples=500)
    o = r.outputs
    Cpost = np.linalg.inv(A.T @ A / 0.01 + np.eye(3) / 4)
    mpost = Cpost @ (A.T @ b / 0.01)
    assert np.allclose(o["posterior_mean"], mpost) and np.allclose(o["posterior_cov"], Cpost)
    assert np.all(np.array(o["variance_reduction"]) > 0.9) and o["credible_coverage"] >= 2 / 3
    # evidence vs direct multivariate normal
    from scipy import stats
    S = 4 * A @ A.T + 0.01 * np.eye(20)
    assert abs(o["log_evidence"] - stats.multivariate_normal(np.zeros(20), S).logpdf(b)) < 1e-6
    # MAP equals Tikhonov with lambda = s_n / s_p
    tk = run("inverse_problems", "tikhonov_regularization", A=A.tolist(), b=b.tolist(), regularization_parameter=0.05)
    assert np.allclose(tk.outputs["x"], mpost, atol=1e-8)


def test_bayesian_ode_emcee(run):
    rng = np.random.default_rng(5)
    t = np.linspace(0, 4, 20)
    y = 10 * np.exp(-0.7 * t) + rng.normal(0, 0.2, t.size)
    kw = dict(equations={"x": "-k*x"}, state_vars=["x"], initial_state={"x": 10.0},
              parameters={"k": {"initial": 0.5, "lower": 0.01, "upper": 3}}, t=t.tolist(), observations={"x": y.tolist()},
              n_walkers=8, n_steps=300, burn_in=100)
    r = run("inverse_problems", "bayesian_ode_inference", seed=1, **kw)
    s = r.outputs["posterior_summary"]
    assert s["k"]["lower"] < 0.7 < s["k"]["upper"] and abs(s["k"]["median"] - 0.7) < 0.05
    assert 0.1 < math.exp(s["log_noise_sigma"]["median"]) < 0.4
    r2 = run("inverse_problems", "bayesian_ode_inference", seed=1, **kw)
    assert r2.outputs["posterior_summary"] == s
    bad = run("inverse_problems", "bayesian_ode_inference", expect_success=False,
              **{**kw, "parameters": {"k": {"initial": 0.5}}})
    assert bad.status.value == "failed"


def test_deconvolution(run):
    n = 128
    u = np.arange(n)
    x = np.zeros(n)
    x[30:50] = 1.0
    x[80] = 3.0
    k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    k /= k.sum()
    b = np.convolve(x, k, mode="same") + np.random.default_rng(0).normal(0, 0.01, n)
    r = run("inverse_problems", "deconvolution_1d", signal=b.tolist(), kernel_gaussian_sigma=4.0, noise_sigma=0.01,
            x_true=x.tolist())
    m = r.outputs["methods"]
    assert m["tikhonov"]["relative_error"] < m["naive"]["relative_error"]
    assert r.outputs["best_method"] != "naive"
    assert all(np.isfinite(m[k]["relative_error"]) for k in m)
    assert len(u) == n


def test_diffusion_source_unique_and_ambiguous(run):
    D, M, x0 = 0.01, 2.0, 0.3
    times = np.array([0.5, 1.0, 2.0, 4.0])

    def obs(sensors, seed=0):
        X = np.asarray(sensors)[None, :]
        T = times[:, None]
        c = M / np.sqrt(4 * np.pi * D * T) * np.exp(-((X - x0) ** 2) / (4 * D * T))
        return (c + np.random.default_rng(seed).normal(0, 0.01, c.shape)).tolist()

    sensors = [0.1, 0.25, 0.6, 0.85]
    r = run("inverse_problems", "diffusion_source_estimation", sensor_positions=sensors, times=times.tolist(),
            observations=obs(sensors), diffusivity=D, noise_sigma=0.01)
    assert abs(r.outputs["location"] - x0) < 0.01 and abs(r.outputs["mass"] - M) / M < 0.05 and r.outputs["unique"]
    # unknown diffusivity
    r2 = run("inverse_problems", "diffusion_source_estimation", sensor_positions=sensors, times=times.tolist(),
             observations=obs(sensors), noise_sigma=0.01)
    assert abs(r2.outputs["location"] - x0) < 0.02 and abs(r2.outputs["diffusivity"] - D) / D < 0.15
    # a single sensor at 0.5 cannot distinguish 0.3 from 0.7
    single = [0.5]
    a = run("inverse_problems", "diffusion_source_estimation", sensor_positions=single, times=times.tolist(),
            observations=obs(single), diffusivity=D, noise_sigma=0.01)
    locs = sorted([a.outputs["location"]] + [q["location"] for q in a.outputs["alternative_solutions"]])
    assert not a.outputs["unique"] and any(abs(v - 0.3) < 0.02 for v in locs) and any(abs(v - 0.7) < 0.02 for v in locs)


def test_invalid_inputs(run):
    t, y = _logistic_data()
    r = run("inverse_problems", "ode_parameter_estimation", expect_success=False, equations={"N": "__import__('os')"},
            state_vars=["N"], initial_state={"N": 5.0}, parameters={"r": {"initial": 0.2}}, t=t.tolist(),
            observations={"N": y.tolist()})
    assert r.status.value == "failed"
    r = run("inverse_problems", "tikhonov_regularization", expect_success=False, A=[[1, 0], [0, 1]], b=[1, 2, 3])
    assert r.status.value == "failed"
    r = run("inverse_problems", "tikhonov_regularization", expect_success=False, A=[[1, 0], [0, 1]], b=[1, 2],
            selection="discrepancy")
    assert r.status.value == "failed"
