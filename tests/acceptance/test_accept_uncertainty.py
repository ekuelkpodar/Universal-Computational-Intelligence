"""Acceptance tests for the uncertainty engine.

Brief: propagate correlated inputs and verify empirical interval coverage against analytic cases.
"""

import math

import numpy as np
import pytest
from scipy import stats

MU = np.array([1.0, -2.0, 0.5])
SD = np.array([0.5, 1.5, 0.8])
R = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
COV = R * np.outer(SD, SD)
A = np.array([2.0, -1.0, 3.0])
NORMALS = {f"x{i + 1}": {"type": "normal", "mean": float(MU[i]), "std": float(SD[i])} for i in range(3)}


@pytest.mark.acceptance(engine="uncertainty", kind="reference",
                        reference="Y = a.X with X ~ N(mu, Sigma) correlated: Y ~ N(a.mu, a'Sigma a) exactly; MC interval "
                                  "endpoints vs analytic quantiles, delta-method interval exact, and empirical coverage "
                                  "of the MC interval on fresh draws from the exact law")
def test_correlated_linear_interval_coverage(run):
    n = 200_000
    m_exact = float(A @ MU)
    s_exact = math.sqrt(float(A @ COV @ A))
    z = stats.norm.ppf(0.975)
    mc = run("uncertainty", "monte_carlo_propagation", expression="2*x1 - x2 + 3*x3", inputs=NORMALS,
             correlation=R.tolist(), n_samples=n, level=0.95, seed=11).outputs
    lo, hi = mc["interval"]
    # SE of a sample 0.975-quantile of a normal: sqrt(p(1-p)/n) / phi(z) * sigma = 0.006 sigma at n=2e5; 5 SE bound.
    se_q = math.sqrt(0.975 * 0.025 / n) / stats.norm.pdf(z) * s_exact
    assert lo == pytest.approx(m_exact - z * s_exact, abs=5 * se_q)
    assert hi == pytest.approx(m_exact + z * s_exact, abs=5 * se_q)
    # Sample variance of a normal: relative SE sqrt(2/n) = 0.32%; 1.5% is ~5 SE.
    assert mc["variance"] == pytest.approx(s_exact**2, rel=0.015)

    # Empirical coverage on M fresh draws from the exact law (independent numpy sampler). Binomial sd at 0.95 is
    # sqrt(.95*.05/M) = 4.9e-4; the interval's own MC error moves its true coverage by ~2*phi(z)*5*se_q/s ~ 3.5e-3 at
    # most, so |coverage - 0.95| < 0.006 is a safe joint bound.
    M = 200_000
    X = np.random.default_rng(123).multivariate_normal(MU, COV, size=M)
    y = X @ A
    cov_mc = float(np.mean((y >= lo) & (y <= hi)))
    assert abs(cov_mc - 0.95) < 0.006

    lin = run("uncertainty", "linear_propagation", expression="2*x1 - x2 + 3*x3",
              means={f"x{i + 1}": float(MU[i]) for i in range(3)}, covariance=COV.tolist()).outputs
    assert lin["variance"] == pytest.approx(s_exact**2, abs=1e-12)
    assert lin["interval"] == pytest.approx([m_exact - z * s_exact, m_exact + z * s_exact], abs=1e-12)
    cov_lin = float(np.mean((y >= lin["interval"][0]) & (y <= lin["interval"][1])))
    assert abs(cov_lin - 0.95) < 0.003  # exact interval: only the binomial sd 4.9e-4 applies (6 sd)


@pytest.mark.acceptance(engine="uncertainty", kind="reference",
                        reference="Y = exp(x1 + x2) with correlated normals is lognormal with sigma^2 = s1^2 + s2^2 + "
                                  "2 rho s1 s2: MC 90% interval vs exp(mu +/- z sigma) and coverage of fresh lognormal "
                                  "draws; the delta method is flagged as inadequate for this nonlinearity")
def test_correlated_lognormal_interval_and_linearization_flag(run):
    rho, s1, s2, m1, m2 = -0.4, 0.6, 0.5, 0.2, 0.1
    inputs = {"x1": {"type": "normal", "mean": m1, "std": s1}, "x2": {"type": "normal", "mean": m2, "std": s2}}
    sig = math.sqrt(s1**2 + s2**2 + 2 * rho * s1 * s2)
    mu = m1 + m2
    z = stats.norm.ppf(0.95)
    n = 200_000
    mc = run("uncertainty", "monte_carlo_propagation", expression="exp(x1 + x2)", inputs=inputs,
             correlation=[[1, rho], [rho, 1]], n_samples=n, level=0.90, seed=4).outputs
    lo, hi = mc["interval"]
    # Quantile SE on the log scale: sqrt(p(1-p)/n)/phi(z) * sigma (~0.0035 sigma); 5 SE, mapped through exp.
    se = math.sqrt(0.95 * 0.05 / n) / stats.norm.pdf(z) * sig
    assert math.log(lo) == pytest.approx(mu - z * sig, abs=5 * se)
    assert math.log(hi) == pytest.approx(mu + z * sig, abs=5 * se)
    assert mc["mean"] == pytest.approx(math.exp(mu + sig**2 / 2), rel=0.01)  # lognormal mean; MC rel SE ~ 0.13%
    ydraw = np.exp(np.random.default_rng(9).normal(mu, sig, 200_000))
    cov = float(np.mean((ydraw >= lo) & (ydraw <= hi)))
    assert abs(cov - 0.90) < 0.006  # binomial sd 6.7e-4 plus interval MC error (see linear case)

    lin = run("uncertainty", "linear_propagation", expression="exp(x1 + x2)", means={"x1": m1, "x2": m2},
              covariance=[[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    chk = {c["name"]: c for c in lin.validation.checks}["linearization_adequate"]
    # second-order bias / sd = (sigma^2 / 2) e^mu / (sigma e^mu) = sigma / 2 = 0.31 > 0.1
    assert chk["passed"] is False and chk["detail"]["second_order_bias_over_std"] == pytest.approx(sig / 2, rel=1e-9)
    assert any("nonlinear" in w for w in lin.warnings)


@pytest.mark.acceptance(engine="uncertainty", kind="reference",
                        reference="Gaussian copula with uniform marginals: Spearman rho_s = (6/pi) asin(rho/2), so "
                                  "Var(U1 + U2) = 1/6 + rho_s/6 (closed form), across rho in {-0.8, 0, 0.5, 0.9}")
def test_copula_dependence_for_non_normal_marginals(run):
    unif = {"u1": {"type": "uniform", "low": 0, "high": 1}, "u2": {"type": "uniform", "low": 0, "high": 1}}
    for rho in (-0.8, 0.0, 0.5, 0.9):
        out = run("uncertainty", "monte_carlo_propagation", expression="u1 + u2", inputs=unif,
                  correlation=[[1, rho], [rho, 1]], n_samples=200_000, seed=2).outputs
        exact = 1 / 6 + (6 / math.pi) * math.asin(rho / 2) / 6
        # Sample variance of a bounded variable: relative SE <= sqrt(2/n) * kurtosis factor ~ 0.3%; 2% bound,
        # plus an absolute floor for rho = -0.8 where Var is small (0.03).
        assert out["variance"] == pytest.approx(exact, rel=0.02, abs=1e-3), rho
        assert out["mean"] == pytest.approx(1.0, abs=0.005)


@pytest.mark.acceptance(engine="uncertainty", kind="reference",
                        reference="frequentist coverage of the percentile bootstrap for a normal mean (n=60) over 300 "
                                  "independent replications vs the nominal 95%")
def test_bootstrap_interval_empirical_coverage(run):
    rng = np.random.default_rng(77)
    hits = 0
    reps = 300
    for i in range(reps):
        data = rng.normal(5.0, 2.0, 60)
        lo, hi = run("uncertainty", "bootstrap_interval", data=data.tolist(), statistic="mean", n_resamples=1000,
                     seed=i).outputs["percentile_interval"]
        hits += lo <= 5.0 <= hi
    # Percentile-bootstrap coverage for the mean at n=60 is ~0.94 (O(1/n) undercoverage); binomial sd over 300
    # replications is 0.013, so [0.89, 0.985] is a ~4 sd window around the expected value.
    assert 0.89 <= hits / reps <= 0.985


@pytest.mark.acceptance(engine="uncertainty", kind="edge",
                        reference="singular (|rho| = 1), indefinite, asymmetric or mis-sized correlation matrices and an "
                                  "indefinite covariance are rejected with a clear error")
def test_invalid_correlation_structures(run):
    two = {"x1": {"type": "normal", "mean": 0, "std": 1}, "x2": {"type": "normal", "mean": 0, "std": 1}}
    cases = [([[1, 1], [1, 1]], "not positive definite"),
             ([[1, 0.5], [0.4, 1]], "symmetric"),
             ([[1, 0.2, 0.1], [0.2, 1, 0.3], [0.1, 0.3, 1]], "symmetric 2x2"),
             ([[2, 0.5], [0.5, 1]], "unit diagonal")]
    for corr, msg in cases:
        r = run("uncertainty", "monte_carlo_propagation", expect_success=False, expression="x1 + x2", inputs=two,
                correlation=corr)
        assert r.status.value == "failed" and any(msg in e for e in r.errors), (corr, r.errors)
    ind = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]  # symmetric, unit diagonal, eigenvalue < 0
    three = {**two, "x3": {"type": "normal", "mean": 0, "std": 1}}
    r = run("uncertainty", "monte_carlo_propagation", expect_success=False, expression="x1 + x2 + x3", inputs=three,
            correlation=ind)
    assert r.status.value == "failed" and any("not positive definite" in e for e in r.errors)
    lin = run("uncertainty", "linear_propagation", expect_success=False, expression="x1 + x2 + x3",
              means={"x1": 0, "x2": 0, "x3": 0}, covariance=ind)
    assert lin.status.value == "failed" and any("positive semidefinite" in e for e in lin.errors)
