"""Acceptance tests for information theory: finite-sample bias of MI / entropy estimators on independent and
known-dependent variables across estimator settings."""

import numpy as np
import pytest

E = "information_theory"
LN2 = np.log(2)


def _plugin_mi_bits(x, y):
    """Independent plug-in MI from the contingency table (bits)."""
    kx, ky = x.max() + 1, y.max() + 1
    P = np.zeros((kx, ky))
    np.add.at(P, (x, y), 1)
    P /= P.sum()
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float(np.sum(P[nz] * np.log2(P[nz] / (px @ py)[nz])))


def _noisy_copy_mi_bits(k, eps):
    """Exact I(X;Y) for X ~ U{k}, Y = X w.p. 1-eps, else Y ~ U{k} independent of X."""
    P = np.full((k, k), eps / k / k) + np.eye(k) * (1 - eps) / k
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    return float(np.sum(P * np.log2(P / (px @ py))))


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="first-order plug-in MI bias (Kx-1)(Ky-1)/(2 n ln 2) (Miller 1955 / Panzeri-Treves) for "
                                  "independent variables; Miller-Madow removes it; per-replicate values vs an independent "
                                  "contingency-table computation")
def test_finite_sample_mi_bias_independent_variables(run):
    rng = np.random.default_rng(20261229)
    k, n, reps = 4, 200, 600
    plug, mm = [], []
    for i in range(reps):
        xs, ys = rng.integers(0, k, n), rng.integers(0, k, n)
        a = run(E, "information_measures", x=xs.tolist(), y=ys.tolist()).outputs["mutual_information"]
        b = run(E, "information_measures", x=xs.tolist(), y=ys.tolist(), estimator="miller_madow").outputs["mutual_information"]
        if i < 50:
            assert a == pytest.approx(_plugin_mi_bits(xs, ys), abs=1e-12)
        plug.append(a)
        mm.append(b)
    plug, mm = np.array(plug), np.array(mm)
    bias = (k - 1) ** 2 / (2 * n * LN2)  # = 0.0325 bits
    # Under independence 2 n ln2 * MI_plugin ~ chi^2((k-1)^2) asymptotically: sd = sqrt(2 (k-1)^2) / (2 n ln2)
    # ~ 0.0153 bits, so the standard error of a 600-replicate mean is ~ 6.3e-4 bits. Tolerance = 4 SE plus 1e-3 for
    # the O(1/n^2) second-order bias term that the first-order formula ignores.
    se = np.sqrt(2 * (k - 1) ** 2) / (2 * n * LN2) / np.sqrt(reps)
    tol = 4 * se + 1e-3
    assert abs(plug.mean() - bias) < tol
    assert abs(mm.mean()) < tol  # the Miller-Madow correction (states - 1)/(2n) cancels the first-order bias
    assert np.all(plug >= -1e-12)  # plug-in MI is non-negative; Miller-Madow can go below zero
    assert np.allclose(plug - mm, bias, atol=1e-12)  # all 16 joint cells occupied -> exact constant correction


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="exact MI of a noisy copy channel computed from its joint distribution; estimator bias at "
                                  "small n and consistency at large n")
def test_finite_sample_bias_known_dependent_variables(run):
    rng = np.random.default_rng(7)
    k, eps = 4, 0.4
    truth = _noisy_copy_mi_bits(k, eps)

    def sample(n):
        xs = rng.integers(0, k, n)
        flip = rng.random(n) < eps
        return xs, np.where(flip, rng.integers(0, k, n), xs)

    small = {"plugin": [], "miller_madow": []}
    for _ in range(400):
        xs, ys = sample(100)
        for est in small:
            small[est].append(run(E, "information_measures", x=xs.tolist(), y=ys.tolist(), estimator=est).outputs["mutual_information"])
    pl, mm = np.mean(small["plugin"]), np.mean(small["miller_madow"])
    # Replicate sd at n=100 is ~0.14 bits (measured over 200 replicates), so a 400-replicate mean has SE ~ 0.007; the
    # first-order bias 9/(2 n ln2) = 0.065 bits is ~9 SE and the 0.5x threshold leaves > 3 SE of margin, so the
    # ordering below is not a Monte Carlo accident.
    first_order = (k - 1) ** 2 / (2 * 100 * LN2)
    assert pl - truth > 0.5 * first_order          # plug-in overestimates MI at small n
    assert abs(mm - truth) < abs(pl - truth) / 3    # Miller-Madow removes most of the bias
    # large n: both settings converge to the exact value; replicate sd at n = 50000 is ~0.0062 bits (measured),
    # tolerance 0.025 bits is 4 sd (the residual first-order bias 1.3e-4 bits is negligible)
    xs, ys = sample(50_000)
    for est in ("plugin", "miller_madow"):
        v = run(E, "information_measures", x=xs.tolist(), y=ys.tolist(), estimator=est).outputs["mutual_information"]
        assert abs(v - truth) < 0.025


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="MI invariant under state relabeling; bits = nats / ln 2; Miller-Madow entropy = plug-in "
                                  "+ (K-1)/(2n) exactly; KSG near zero for independent Gaussians for every k")
def test_estimator_settings_are_consistent(run):
    rng = np.random.default_rng(3)
    xs = rng.integers(0, 5, 300)
    ys = (xs + rng.integers(0, 2, 300)) % 5
    perm = np.array([3, 0, 4, 1, 2])
    a = run(E, "information_measures", x=xs.tolist(), y=ys.tolist()).outputs
    b = run(E, "information_measures", x=perm[xs].tolist(), y=[f"s{v}" for v in perm[ys]]).outputs
    assert b["mutual_information"] == pytest.approx(a["mutual_information"], abs=1e-12)
    nats = run(E, "information_measures", x=xs.tolist(), y=ys.tolist(), base="e").outputs
    assert nats["mutual_information"] / LN2 == pytest.approx(a["mutual_information"], rel=1e-12)
    pl = run(E, "entropy", data=xs.tolist(), base="e").outputs["entropy"]
    mm = run(E, "entropy", data=xs.tolist(), base="e", estimator="miller_madow").outputs["entropy"]
    assert mm - pl == pytest.approx((5 - 1) / (2 * 300), abs=1e-12)
    # KSG on independent Gaussians (true MI = 0) for several k. The replicate sd at n = 400 is <= 0.05 nats (k = 2,
    # measured), so the 30-replicate mean has SE <= 0.01; tolerance 0.04 nats is 4 SE.
    for k in (2, 4, 8):
        vals = [run(E, "mutual_information_ksg", x=rng.normal(size=400).tolist(), y=rng.normal(size=400).tolist(), k=k,
                    base="e").outputs["mutual_information"] for _ in range(30)]
        assert abs(np.mean(vals)) < 0.04, k


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="constant variable has zero entropy and zero MI; small samples flagged by a "
                                  "sample_size_adequate warning check; invalid probability vectors and KSG n <= k+1 rejected")
def test_degenerate_and_undersampled_inputs(run):
    const = run(E, "information_measures", x=[1] * 60, y=list(range(6)) * 10).outputs
    assert const["H_X"] == pytest.approx(0, abs=1e-15) and const["mutual_information"] == pytest.approx(0, abs=1e-15)
    assert const["normalized_mi"] == 0.0
    small = run(E, "information_measures", x=list(range(8)) * 3, y=list(range(8))[::-1] * 3)
    chk = {c["name"]: c for c in small.validation.checks}
    assert chk["sample_size_adequate:joint distribution"]["passed"] is False
    assert chk["sample_size_adequate:joint distribution"]["detail"] == {"n": 24, "states": 64}
    assert small.validation.state.value == "warning"
    bad = run(E, "entropy", expect_success=False, probabilities=[0.5, 0.6])
    assert "sum to 1" in bad.errors[0]
    ksg = run(E, "mutual_information_ksg", expect_success=False, x=[1.0, 2, 3, 4, 5], y=[2.0, 1, 4, 3, 5], k=4)
    assert "need k+1 < n" in ksg.errors[0]
    kl = run(E, "divergence", p=[0.5, 0.5], q=[1.0, 0.0])
    assert float(kl.outputs["kl_p_q"]) == np.inf and any("infinite" in w for w in kl.warnings)


@pytest.mark.acceptance(engine="information_theory", kind="reference",
                        reference="bivariate Gaussian rho = 0.8, I = -0.5 ln(1 - rho^2) = 0.5108 nats: binned plug-in MI "
                                  "is biased down by coarse bins (data processing inequality) and up by sparse joint "
                                  "cells (Paninski 2003); Miller-Madow removes part of the upward bias; the sample-size "
                                  "warning fires where the bias is large; KSG (Kraskov 2004) is unbiased within 2 SE")
def test_binned_mi_on_continuous_data_bias_sweep(run):
    rho, seeds = 0.8, range(6)
    true = -0.5 * np.log(1 - rho**2)

    def data(n, s):
        rng = np.random.default_rng(s)
        x = rng.normal(size=n)
        return x, rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)

    def binned(n, bins, est, s):
        x, y = data(n, s)
        r = run("information_theory", "information_measures", x=x.tolist(), y=y.tolist(), discretize="quantile",
                bins=bins, estimator=est, base="e")
        return r.outputs["mutual_information"], r

    big = {b: np.mean([binned(5000, b, "plugin", s)[0] for s in seeds]) for b in (4, 8, 16)}
    assert big[4] < big[8] < big[16]  # finer bins recover more of the dependence ...
    assert big[4] < true - 0.1 and big[8] < true  # ... and coarse bins always lose some of it
    assert abs(big[16] - true) < 0.03  # at n = 5000 sixteen quantile bins are close

    small_pi = [binned(500, 32, "plugin", s) for s in seeds]
    small_mm = [binned(500, 32, "miller_madow", s)[0] for s in seeds]
    m_pi, m_mm = np.mean([v for v, _ in small_pi]), np.mean(small_mm)
    assert m_pi > true + 0.5  # 1024 joint cells for 500 points: strongly biased up
    assert true < m_mm < m_pi  # Miller-Madow corrects only part of it
    assert all(any("plug-in estimates are biased" in w for w in r.warnings) for _, r in small_pi)
    assert not any("plug-in estimates are biased" in w for w in binned(5000, 4, "plugin", 0)[1].warnings)

    ksg = []
    for s in seeds:
        x, y = data(500, s)
        ksg.append(run("information_theory", "mutual_information_ksg", x=x.tolist(), y=y.tolist(),
                       base="e").outputs["mutual_information"])
    se = np.std(ksg, ddof=1) / np.sqrt(len(ksg))
    assert abs(np.mean(ksg) - true) < 2 * se + 0.01, (np.mean(ksg), true, se)
