import numpy as np
import pytest

E = "complexity_analysis"


def _logistic(r=4.0, n=2000, x0=0.3, burn=500):
    x = [x0]
    for _ in range(n + burn):
        x.append(r * x[-1] * (1 - x[-1]))
    return np.array(x[burn:])


def _ar1(n=1024, phi=0.7, seed=3):
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = phi * z[i - 1] + rng.normal()
    return z


def test_benchmark_logistic_regimes(run):
    r = run(E, "logistic_map", r_values=[2.8, 3.2, 4.0], n_iter=20000)
    lam = r.outputs["lyapunov_exponent"]
    assert r.outputs["period"][:2] == [1, 2]
    assert lam[0] == pytest.approx(np.log(abs(2 - 2.8)), abs=1e-3)  # f'(x*) = 2 - r at x* = 1 - 1/r
    assert lam[0] < 0 and lam[1] < 0
    assert lam[2] == pytest.approx(np.log(2), abs=0.02)
    tail = np.array(r.outputs["orbit_tail"][0])
    assert np.allclose(tail, 1 - 1 / 2.8, atol=1e-8)
    # generic map bifurcation analysis reproduces the same exponents
    b = run(E, "bifurcation_analysis", expression="r*x*(1-x)", parameter_values=[2.8, 3.2, 4.0], n_iter=20000)
    assert np.allclose(b.outputs["lyapunov_exponent"][:2], lam[:2], atol=1e-6)
    # Rosenstein estimate from the r = 4 series
    ly = run(E, "lyapunov_from_series", series=_logistic().tolist(), emb_dim=2, lag=1, min_tsep=10, trajectory_len=6)
    assert ly.outputs["lambda_per_sample"] == pytest.approx(np.log(2), abs=0.1)


def test_power_law_and_scaling(run):
    rng = np.random.default_rng(0)
    data = (1 - rng.uniform(size=3000)) ** (-1 / 1.5)  # Pareto, pdf exponent alpha = 2.5, xmin = 1
    r = run(E, "power_law_fit", data=data.tolist(), n_bootstrap=50)
    assert r.outputs["alpha"] == pytest.approx(2.5, abs=0.15)
    assert r.outputs["gof_p_value"] >= 0.1
    assert r.outputs["likelihood_ratio_tests"]["exponential"]["log_likelihood_ratio"] > 0
    r2 = run(E, "power_law_fit", data=data.tolist(), n_bootstrap=50)
    assert r2.outputs == r.outputs  # reproducible with same seed
    disc = np.floor(4.5 * (1 - rng.uniform(size=3000)) ** (-1 / 1.5) + 0.5)
    d = run(E, "power_law_fit", data=disc.tolist(), discrete=True, n_bootstrap=10)
    assert d.outputs["alpha"] == pytest.approx(2.5, abs=0.2)
    x = np.logspace(0, 3, 30)
    s = run(E, "scaling_law_fit", x=x.tolist(), y=(2 * x**0.75 * np.exp(rng.normal(0, 0.05, 30))).tolist())
    lo, hi = s.outputs["exponent_ci"]
    assert lo < 0.75 < hi


def test_fractal_entropy_hurst_rqa(run):
    rng = np.random.default_rng(0)
    V = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    p, pts = np.array([0.1, 0.1]), []
    for _ in range(30000):
        p = (p + V[rng.integers(3)]) / 2
        pts.append(p.copy())
    f = run(E, "fractal_dimension", points=np.array(pts[100:]).tolist(), min_scale_exponent=2, max_scale_exponent=7)
    assert f.outputs["dimension"] == pytest.approx(np.log(3) / np.log(2), abs=0.05)
    wn = rng.normal(size=3000)
    en = run(E, "entropy_measures", series=wn[:1500].tolist(), max_scale=3)
    assert en.outputs["permutation_entropy_normalized"] > 0.98
    en2 = run(E, "entropy_measures", series=np.sin(np.arange(1500) * 0.1).tolist(), max_scale=3)
    assert en2.outputs["sample_entropy"] < en.outputs["sample_entropy"]
    h = run(E, "long_range_dependence", series=wn.tolist())
    assert h.outputs["dfa_alpha"] == pytest.approx(0.5, abs=0.1)
    h2 = run(E, "long_range_dependence", series=np.cumsum(wn).tolist())
    assert h2.outputs["dfa_alpha"] == pytest.approx(1.5, abs=0.15)
    rq = run(E, "recurrence_analysis", series=np.sin(np.arange(1000) * 0.2).tolist())
    rqn = run(E, "recurrence_analysis", series=wn[:1000].tolist())
    assert rq.outputs["recurrence_rate"] == pytest.approx(0.05, abs=0.01)
    assert rq.outputs["determinism"] > 0.9 > rqn.outputs["determinism"]


def test_surrogates_ews_sync(run):
    chaos = _logistic(n=1024)
    s = run(E, "surrogate_test", series=chaos.tolist())
    assert s.outputs["p_value_two_sided"] <= 0.05
    lin = run(E, "surrogate_test", series=_ar1().tolist())
    assert lin.outputs["p_value_two_sided"] > 0.05
    rng = np.random.default_rng(1)
    n = 1000
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = (0.1 + 0.85 * i / n) * z[i - 1] + rng.normal()
    ews = run(E, "early_warning", series=z.tolist(), n_surrogates=100)
    assert ews.outputs["kendall_tau"]["lag1_autocorrelation"] > 0.7
    assert ews.outputs["surrogate_p_values"]["lag1_autocorrelation"] < 0.05
    t = np.arange(2000) / 100
    sig = [np.sin(2 * np.pi * 5 * t), np.sin(2 * np.pi * 5 * t + 1) + 0.3 * rng.normal(size=2000), rng.normal(size=2000)]
    ps = run(E, "phase_synchronization", signals=[a.tolist() for a in sig], sampling_frequency=100, band=[3, 7], n_surrogates=0)
    plv = np.array(ps.outputs["plv"])
    assert plv[0, 1] > 0.9 and plv[0, 2] < 0.3


def test_bifurcation_attractor_emergence_assess(run):
    pf = run(E, "bifurcation_analysis", kind="ode", equations={"x": "mu*x - x**3"}, parameter="mu", parameter_range=[-1, 1], n_values=21)
    ev = pf.outputs["candidate_bifurcations"]
    assert any(e["between"][0] <= 0 <= e["between"][1] and e["to"][0] == 3 for e in ev)  # supercritical pitchfork at mu = 0
    eq = [b for b in pf.outputs["equilibria"] if abs(b["parameter"] - 1.0) < 1e-9 and b["stability"] == "stable"]
    assert sorted(round(b["equilibrium"][0], 6) for b in eq) == [-1.0, 1.0]
    from scipy.integrate import solve_ivp

    sol = solve_ivp(lambda t, u: [10 * (u[1] - u[0]), u[0] * (28 - u[2]) - u[1], u[0] * u[1] - 8 / 3 * u[2]], [0, 60], [1, 1, 1],
                    t_eval=np.arange(10, 60, 0.01), rtol=1e-9)
    a = run(E, "attractor_reconstruction", series=sol.y[0].tolist())
    assert 10 <= a.outputs["lag"] <= 25 and a.outputs["embedding_dimension"] == 3
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3, 2000))
    X[1] += X[0]
    X[2] += X[0]
    em = run(E, "emergence_metrics", series=_logistic().tolist(), multivariate=X.tolist())
    assert em.outputs["o_information_nats"] > 0  # shared common driver -> redundancy
    assert em.outputs["statistical_complexity_jensen_shannon"] > 0.2
    chaos = run(E, "assess_dynamics", series=_logistic().tolist(), n_surrogates=39)
    assert chaos.outputs["indicator_votes"]["nonlinearity (surrogate rejection)"]
    assert chaos.outputs["n_supporting"] >= 3
    noise = run(E, "assess_dynamics", series=_ar1(1500).tolist(), n_surrogates=39)
    assert "not rejected" in noise.outputs["qualitative_summary"]
    assert noise.warnings


def test_invalid(run):
    r = run(E, "power_law_fit", expect_success=False, data=[1.0, 2.0, 3.0])
    assert r.status.value == "failed"
    r = run(E, "entropy_measures", expect_success=False, series=[1.0] * 100)
    assert r.status.value == "failed"
    r = run(E, "bifurcation_analysis", expect_success=False, expression="__import__('os')")
    assert r.status.value == "failed"
