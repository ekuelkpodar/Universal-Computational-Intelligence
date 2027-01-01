"""Acceptance tests for the complexity_analysis engine.

Brief: compare finite-size estimates on periodic, chaotic and noisy series against matched surrogate data.
"""

import math

import numpy as np
import pytest

pytest.importorskip("antropy")


def _logistic(n, x0=0.1234):
    x = np.empty(n)
    x[0] = x0
    for i in range(1, n):
        x[i] = 4.0 * x[i - 1] * (1.0 - x[i - 1])
    return x


def _periodic(n):
    t = np.arange(n)
    return np.sin(2 * np.pi * t / 16.37) + 0.5 * np.sin(2 * np.pi * t / 5.11)


def _ar1(n, seed=0, phi=0.7):
    e = np.random.default_rng(seed).normal(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _tra(x, lag=1):
    """Normalised time-reversal asymmetry <d^3>/<d^2>^1.5 with d = x[t+lag] - x[t] (Theiler et al. 1992)."""
    d = x[lag:] - x[:-lag]
    return float(np.mean(d**3) / np.mean(d**2) ** 1.5)


def _aaft(x, rng):
    """Independent amplitude-adjusted Fourier-transform surrogate (Theiler et al. 1992): Gaussianise by rank,
    phase-randomise, then rank-remap onto the original values. Preserves the value distribution exactly."""
    n = len(x)
    g = np.sort(rng.normal(size=n))[np.argsort(np.argsort(x))]
    G = np.fft.rfft(g)
    ph = rng.uniform(0, 2 * np.pi, len(G))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    y = np.fft.irfft(np.abs(G) * np.exp(1j * ph), n)
    return np.sort(x)[np.argsort(np.argsort(y))]


@pytest.mark.acceptance(engine="complexity_analysis", kind="reference",
                        reference="periodic / logistic-map chaos / AR(1) noise: the engine's IAAFT surrogate decision "
                                  "agrees with an independent AAFT surrogate test written in the test; observed "
                                  "time-reversal asymmetry equals the closed-form statistic")
def test_surrogate_decision_matches_independent_surrogates(run):
    n, n_sur = 1024, 99
    rng = np.random.default_rng(42)
    cases = {"periodic": (_periodic(n), False), "chaotic": (_logistic(n), True), "noise": (_ar1(n), False)}
    for name, (x, expect_reject) in cases.items():
        out = run("complexity_analysis", "surrogate_test", series=x.tolist(), n_surrogates=n_sur, seed=1).outputs
        assert out["observed"] == pytest.approx(_tra(x), rel=1e-12, abs=1e-15), name
        # Independent matched-surrogate test (rank-based two-sided p-value, minimum 1/(n_sur+1) = 0.01).
        s0 = abs(_tra(x))
        ref = np.array([abs(_tra(_aaft(x, rng))) for _ in range(n_sur)])
        p_ref = (1 + np.sum(ref >= s0)) / (n_sur + 1)
        assert bool(p_ref <= 0.05) is expect_reject, (name, p_ref)
        assert out["reject_linear_null_at_0.05"] is expect_reject, (name, out["p_value_two_sided"])
        if expect_reject:
            # The logistic map's asymmetry lies far outside every surrogate: both tests reach the minimum p.
            assert out["p_value_two_sided"] == pytest.approx(1 / (n_sur + 1)) and p_ref == pytest.approx(1 / (n_sur + 1))
            assert abs(out["z_score"]) > 5
    # Fixed seeds make the noise case deterministic; under the null the p-value is ~U(0,1), so a different seed
    # would falsely reject with probability ~0.05 - which is why the seeds are pinned rather than tuned.


@pytest.mark.acceptance(engine="complexity_analysis", kind="metamorphic",
                        reference="the normalised asymmetry is odd and scale-free and IAAFT is affine-equivariant, so "
                                  "x -> -3x + 7 flips the observed sign and leaves the p-value unchanged (same seed)")
def test_surrogate_test_affine_equivariance(run):
    for x in (_periodic(512), _logistic(512), _ar1(512, seed=3)):
        a = run("complexity_analysis", "surrogate_test", series=x.tolist(), n_surrogates=49, seed=7).outputs
        b = run("complexity_analysis", "surrogate_test", series=(-3.0 * x + 7.0).tolist(), n_surrogates=49, seed=7).outputs
        assert b["observed"] == pytest.approx(-a["observed"], rel=1e-9, abs=1e-12)
        assert b["p_value_two_sided"] == a["p_value_two_sided"]


def _bandt_pompe(x, order=3, delay=1):
    n = len(x) - (order - 1) * delay
    emb = np.stack([x[i * delay: i * delay + n] for i in range(order)], axis=1)
    _, counts = np.unique(np.argsort(emb, axis=1, kind="stable"), axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(order))), len(counts)


@pytest.mark.acceptance(engine="complexity_analysis", kind="reference",
                        reference="independent Bandt-Pompe permutation entropy at N=1024 and N=4096; r=4 logistic map "
                                  "has a forbidden order-3 pattern (PE <= ln5/ln6) that shuffled surrogates restore; "
                                  "i.i.d. noise PE -> 1 within the Miller-Madow finite-size bias")
def test_permutation_entropy_finite_size_against_surrogates(run):
    rng = np.random.default_rng(5)
    bound5 = math.log(5) / math.log(6)
    pe = {}
    for n in (1024, 4096):
        series = {"periodic": _periodic(n), "chaotic": _logistic(n), "noise": rng.normal(size=n)}
        for name, x in series.items():
            out = run("complexity_analysis", "entropy_measures", series=x.tolist(), order=3, max_scale=1).outputs
            ref, k = _bandt_pompe(x)
            assert out["permutation_entropy_normalized"] == pytest.approx(ref, abs=1e-12), (name, n)
            pe[name, n] = ref
            if name == "chaotic":
                assert k == 5 and ref <= bound5 + 1e-12  # the strictly decreasing pattern never occurs for r = 4
                shuffled = rng.permutation(x)  # matched surrogate: same values, temporal order destroyed
                sur = run("complexity_analysis", "entropy_measures", series=shuffled.tolist(), order=3,
                          max_scale=1).outputs["permutation_entropy_normalized"]
                assert _bandt_pompe(shuffled)[1] == 6 and sur > bound5
            if name == "noise":
                # Plug-in entropy bias ~ -(K-1)/(2N) nats (Miller-Madow), K = 6 patterns; at the uniform distribution
                # the estimator's sd is O(1/N), so 3x the bias plus 1e-3 is a generous bound.
                bias = (6 - 1) / (2 * (n - 2)) / math.log(6)
                assert 1 - out["permutation_entropy_normalized"] < 3 * bias + 1e-3
    # Finite-size consistency: refining N from 1024 to 4096 changes the estimates only slightly.
    for name in ("periodic", "chaotic", "noise"):
        assert abs(pe[name, 1024] - pe[name, 4096]) < 0.02, name
    assert pe["chaotic", 4096] < pe["noise", 4096] and pe["periodic", 4096] < pe["noise", 4096]


@pytest.mark.acceptance(engine="complexity_analysis", kind="reference",
                        reference="known regimes: quasi-periodic sum of sines -> 'regular'; logistic r=4 -> all four "
                                  "chaos indicators vs IAAFT surrogates; AR(1) noise -> surrogate null not rejected")
def test_assess_dynamics_classifies_known_regimes(run):
    kw = dict(n_surrogates=19, max_points_expensive=600, seed=0)
    per = run("complexity_analysis", "assess_dynamics", series=_periodic(1024).tolist(), **kw).outputs
    assert per["qualitative_summary"].startswith("Indicators suggest regular")
    cha = run("complexity_analysis", "assess_dynamics", series=_logistic(1024).tolist(), **kw).outputs
    assert cha["n_supporting"] == 4 and cha["indicators"]["surrogate_test"]["reject_linear_null"] is True
    noise = run("complexity_analysis", "assess_dynamics", series=_ar1(1024).tolist(), **kw).outputs
    assert noise["indicator_votes"]["nonlinearity (surrogate rejection)"] is False
    assert "not rejected" in noise["qualitative_summary"]


@pytest.mark.acceptance(engine="complexity_analysis", kind="edge",
                        reference="documented validation: constant, too-short, non-finite series and too few "
                                  "surrogates for a 0.05-level test are rejected with a clear error")
def test_degenerate_series_rejected(run):
    sine = np.sin(np.arange(100)).tolist()
    cases = [(dict(series=[1.0] * 100), "constant series"),
             (dict(series=sine[:50]), "at least 64 points"),
             (dict(series=[float("nan")] + sine), "NaN"),
             (dict(series=sine, n_surrogates=10), "greater than or equal to 19")]
    for kw, msg in cases:
        r = run("complexity_analysis", "surrogate_test", expect_success=False, **kw)
        assert r.status.value == "failed" and any(msg in e for e in r.errors), (msg, r.errors)
    r = run("complexity_analysis", "assess_dynamics", expect_success=False, series=sine)
    assert r.status.value == "failed" and any("at least 200 points" in e for e in r.errors)
