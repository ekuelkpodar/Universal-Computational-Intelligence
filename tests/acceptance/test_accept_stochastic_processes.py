"""Acceptance tests for the stochastic_processes engine: weak and strong SDE convergence checked separately.

Weak error is the error of the law (here the mean); strong error is pathwise error against the exact solution driven by
the same Brownian increments. They are checked against closed forms derived below, not against engine self-reports.
"""

import math

import numpy as np
import pytest

E = "stochastic_processes"
GBM_EXACT = "x0*exp((mu-sig**2/2)*t+sig*W)"


def _sde(run, n_steps, scheme, mu, sig, n_paths, seed=0):
    return run(E, "sde_simulation", seed=seed, drift="mu*x", diffusion="sig*x", parameters={"mu": mu, "sig": sig}, x0=1.0,
               T=1.0, n_steps=n_steps, n_paths=n_paths, scheme=scheme, exact_solution=GBM_EXACT).outputs


@pytest.mark.acceptance(engine="stochastic_processes", kind="reference",
                        reference="closed-form moments of Euler-Maruyama for GBM: E[X_N] = x0 (1 + mu dt)^N, "
                                  "E[X_N^2] = x0^2 ((1 + mu dt)^2 + sig^2 dt)^N; weak order 1 vs exact mean x0 e^{mu T}")
def test_weak_convergence_matches_analytical_em_moments(run):
    # For dX = mu X dt + sig X dW the EM recursion X_{k+1} = X_k (1 + mu dt + sig dW_k) has independent factors, so
    #   E[X_N] = x0 (1 + mu dt)^N            and   E[X_N^2] = x0^2 ((1 + mu dt)^2 + sig^2 dt)^N   (exactly).
    # The weak error |E[X_N] - x0 e^{mu T}| is therefore known in closed form and is O(dt) (weak order 1).
    mu, sig, n_paths = 2.0, 0.2, 20_000  # large mu makes the O(dt) bias dominate the Monte Carlo error
    weak_errs, dts = [], []
    for N in (16, 32, 64):
        dt = 1.0 / N
        o = _sde(run, N, "euler_maruyama", mu, sig, n_paths)
        mean_th = (1 + mu * dt) ** N
        var_th = ((1 + mu * dt) ** 2 + sig**2 * dt) ** N - mean_th**2
        se = math.sqrt(var_th / n_paths)
        # 4 standard errors: the sample mean of 20k i.i.d. terminal values is Gaussian to high accuracy (CLT)
        assert o["terminal_mean"] == pytest.approx(mean_th, abs=4 * se)
        # sample std of n=20000 lognormal-like values: relative SE ~ sqrt((kurtosis - 1) / (4 n)) < 1%; allow 5%
        assert o["terminal_std"] == pytest.approx(math.sqrt(var_th), rel=0.05)
        exact_weak = abs(mean_th - math.exp(mu))
        assert abs(o["terminal_mean"] - math.exp(mu)) == pytest.approx(exact_weak, abs=4 * se)
        weak_errs.append(abs(o["terminal_mean"] - math.exp(mu)))
        dts.append(dt)
    order = np.polyfit(np.log(dts), np.log(weak_errs), 1)[0]
    # closed-form slope over these dt is 0.93 (it tends to 1 as dt -> 0); MC noise is < 2% of each error
    assert 0.8 < order < 1.15, order



@pytest.mark.acceptance(engine="stochastic_processes", kind="reference",
                        reference="weak error of a second moment: for EM on GBM, E[X_N^2] = ((1 + mu dt)^2 + sig^2 dt)^N "
                                  "exactly, against the true E[X_T^2] = e^{(2 mu + sig^2) T}; the sample second moment "
                                  "must match the EM value within 4 standard errors (SE from the exact EM fourth "
                                  "moment ((1 + mu dt)^4 + 6 (1 + mu dt)^2 sig^2 dt + 3 sig^4 dt^2)^N), and the "
                                  "weak-error slope must match the closed-form 0.894")
def test_weak_convergence_of_the_second_moment(run):
    mu, sig, n_paths = 2.0, 0.2, 20_000
    true_m2 = math.exp(2 * mu + sig**2)
    errs, dts = [], []
    for N in (16, 32, 64):
        dt = 1.0 / N
        a = 1 + mu * dt
        m2 = (a**2 + sig**2 * dt) ** N
        m4 = (a**4 + 6 * a**2 * sig**2 * dt + 3 * sig**4 * dt**2) ** N
        se = math.sqrt((m4 - m2**2) / n_paths)
        o = _sde(run, N, "euler_maruyama", mu, sig, n_paths)
        # the engine's std uses ddof=1: rebuild the sample second moment from it
        sample_m2 = o["terminal_mean"] ** 2 + o["terminal_std"] ** 2 * (n_paths - 1) / n_paths
        assert sample_m2 == pytest.approx(m2, abs=4 * se), (N, sample_m2, m2, se)
        assert true_m2 - m2 > 20 * se  # the O(dt) bias dominates the noise, so the slope is measurable
        errs.append(true_m2 - sample_m2)
        dts.append(dt)
    order = np.polyfit(np.log(dts), np.log(errs), 1)[0]
    assert order == pytest.approx(0.894, abs=0.05), order  # closed-form slope over these dt; noise < 5% of errors


@pytest.mark.acceptance(engine="stochastic_processes", kind="metamorphic",
                        reference="paired Brownian increments: EM strong order 1/2, Milstein strong order 1 for GBM; "
                                  "Jensen: strong error E|X-Xe| >= weak error |E(X-Xe)| on the same paths")
def test_strong_convergence_with_paired_paths(run):
    # Same seed and shape -> identical dW for both schemes (paired paths), so scheme differences are not MC noise.
    mu, sig, n_paths = 0.05, 0.5, 5000
    ns = (8, 32, 128)
    strong = {"euler_maruyama": [], "milstein": []}
    for N in ns:
        for sch in strong:
            o = _sde(run, N, sch, mu, sig, n_paths)
            strong[sch].append(o["strong_error_vs_exact"])
            # Jensen's inequality on identical paths: E|X - Xe| >= |E X - E Xe|
            assert o["strong_error_vs_exact"] >= o["weak_error_vs_exact_mean"] - 1e-15
        # Milstein removes the leading O(dt^1/2) strong error term of EM for multiplicative noise
        assert strong["milstein"][-1] < strong["euler_maruyama"][-1]
    dts = np.log([1.0 / n for n in ns])
    em_order = np.polyfit(dts, np.log(strong["euler_maruyama"]), 1)[0]
    mil_order = np.polyfit(dts, np.log(strong["milstein"]), 1)[0]
    # theory 0.5 and 1.0; with 5000 paired paths the relative MC error of each strong error is ~1-2%, so the fitted
    # slope over a 16x range in dt has an SE of about 0.01; +-0.15 covers the pre-asymptotic bias
    assert em_order == pytest.approx(0.5, abs=0.15)
    assert mil_order == pytest.approx(1.0, abs=0.15)


@pytest.mark.acceptance(engine="stochastic_processes", kind="edge",
                        reference="explosive drift x^3 must be flagged by the no_divergence check; GBM x0<=0 and the "
                                  "path budget are rejected with clear errors")
def test_divergence_flagged_and_invalid_inputs_rejected(run):
    r = run(E, "sde_simulation", drift="x**3", diffusion="1", x0=5.0, T=1.0, n_steps=10, n_paths=10)
    # x_{k+1} = x_k + 0.1 x_k^3 from x0 = 5 overflows to inf/nan within 10 steps for every path
    assert r.outputs["fraction_diverged"] == 1.0 and r.outputs["terminal_mean"] is None
    chk = {c["name"]: c for c in r.validation.checks}
    assert chk["no_divergence"]["passed"] is False and r.validation.state.value == "failed"

    g = run(E, "brownian_motion", expect_success=False, kind="geometric", x0=0.0)
    assert g.status.value == "failed" and "GBM requires x0 > 0" in g.errors[0]
    b = run(E, "brownian_motion", expect_success=False, n_paths=100_000, n_steps=100_000)
    assert b.status.value == "failed" and "exceeds" in b.errors[0]


@pytest.mark.acceptance(engine="stochastic_processes", kind="reference",
                        reference="dX = s X o dW (Stratonovich) has X = x0 exp(s W) and E X_T = x0 exp(s^2 T / 2); the "
                                  "same equation read as Ito has X = x0 exp(s W - s^2 t / 2) and E X_T = x0 (Kloeden & "
                                  "Platen 1992, 4.9); the conversion adds b b'/2 = s^2 x / 2 to the drift")
def test_stratonovich_interpretation(run):
    import sympy as sp

    s, n = 0.5, 20000
    kw = dict(drift="0", diffusion="s*x", parameters={"s": s}, x0=1.0, T=1.0, n_steps=128, n_paths=n)
    st = run("stochastic_processes", "sde_simulation", seed=1, interpretation="stratonovich",
             exact_solution="x0*exp(s*W)", convergence_check=True, **kw).outputs
    x = sp.Symbol("x")
    assert sp.simplify(sp.sympify(st["ito_drift"]) - s**2 * x / 2) == 0 and st["input_drift"] == "0"
    se = st["terminal_std"] / np.sqrt(n)
    assert abs(st["terminal_mean"] - np.exp(s**2 / 2)) < 3 * se
    assert st["strong_error_vs_exact"] < 2e-3
    assert st["convergence"]["estimated_strong_order"]["milstein"] > 0.75

    ito = run("stochastic_processes", "sde_simulation", seed=1, exact_solution="x0*exp(s*W - s**2*t/2)", **kw).outputs
    assert ito["interpretation"] == "ito" and abs(ito["terminal_mean"] - 1.0) < 3 * ito["terminal_std"] / np.sqrt(n)
    assert ito["strong_error_vs_exact"] < 2e-3
    wrong = run("stochastic_processes", "sde_simulation", seed=1, exact_solution="x0*exp(s*W)", **kw).outputs
    assert wrong["strong_error_vs_exact"] > 0.05  # reading a Stratonovich model as Ito is a real, visible error
