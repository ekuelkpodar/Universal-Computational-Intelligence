"""Acceptance tests for the mathematical engine: a sweep over condition numbers compares float64 results with a
high-precision (mpmath) reference, separates backward error (which must stay at machine precision) from forward error
(which may grow like cond * eps), and checks that the engine warns whenever the forward estimate becomes unreliable.
A precision sweep checks arbitrary-precision evaluation against mpmath."""

import numpy as np
import pytest

mpmath = pytest.importorskip("mpmath")

EPS = np.finfo(float).eps
CONDS = [1e0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e13, 1e14]
N = 6


def _matrix_with_condition(kappa: float, n: int = N, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -np.log10(kappa), n)
    return (Q1 * s) @ Q2.T


def _checks(res) -> dict:
    return {c["name"]: c["passed"] for c in res.validation.checks}


@pytest.mark.acceptance(engine="mathematical", kind="reference",
                        reference="mpmath 60-digit SVD condition number and inverse of the same float64 matrix; "
                                  "backward error bound c*n*eps, forward error bound 10*n*cond*eps")
def test_condition_sweep_backward_vs_forward_error_against_mpmath(run):
    mpmath.mp.dps = 60
    for kappa in CONDS:
        A = _matrix_with_condition(kappa)
        Amp = mpmath.matrix(A.tolist())
        s_mp = sorted((float(v) for v in mpmath.svd_r(Amp, compute_uv=False)), reverse=True)
        cond_mp = s_mp[0] / s_mp[-1]
        Ainv_mp = np.array((Amp ** -1).tolist(), dtype=float)  # rounded once from 60 digits

        props = run("mathematical", "matrix_properties", A=A.tolist())
        o = props.outputs
        # Condition number: the float64 SVD has absolute singular-value error ~ n eps s_max, so the relative error of
        # cond is bounded by about n * eps * cond (Weyl); allow a factor 10.
        assert abs(o["condition_number_2"] - cond_mp) <= 10 * N * EPS * cond_mp * cond_mp, kappa
        assert o["rank"] == N

        # Forward error of the inverse: backward-stable inversion gives ||X - A^-1|| / ||A^-1|| <~ c n cond eps.
        X = np.asarray(o["inverse"])
        fwd = np.linalg.norm(X - Ainv_mp, 2) / np.linalg.norm(Ainv_mp, 2)
        assert fwd <= 10 * N * cond_mp * EPS, (kappa, fwd)
        digits_lost = np.log10(max(fwd, EPS) / EPS)
        # The engine predicts a loss of ~log10(cond) digits; the measured loss never exceeds that by > 2 digits.
        assert digits_lost <= np.log10(cond_mp) + 2, (kappa, digits_lost)

        # An unreliable forward estimate (fewer than 4 correct digits left, i.e. cond > 1e12) must be warned about.
        if cond_mp > 1e12:
            assert any("Ill-conditioned" in w for w in props.warnings), kappa
            assert _checks(props)["well_conditioned"] is False
        elif cond_mp < 1e11:
            assert not any("Ill-conditioned" in w for w in props.warnings), kappa
            assert _checks(props)["well_conditioned"] is True

        # Backward error of the factorizations is independent of conditioning: ||A - factors||_F / ||A||_F = O(n eps).
        for d in ("lu", "qr", "svd"):
            dec = run("mathematical", "matrix_decomposition", A=A.tolist(), decomposition=d)
            rel = dec.outputs["reconstruction_error"]["relative"]
            assert rel <= 50 * N * EPS, (kappa, d, rel)
            assert _checks(dec)["reconstruction_accurate"]


@pytest.mark.acceptance(engine="mathematical", kind="reference",
                        reference="mpmath evaluation at digits+30 for a precision sweep, including the cancellation "
                                  "exp(pi sqrt(163)) - 640320^3 - 744 whose float64 evaluation has no correct digit")
def test_precision_sweep_matches_mpmath(run):
    cases = {"exp(pi*sqrt(163)) - 640320^3 - 744": lambda: mpmath.exp(mpmath.pi * mpmath.sqrt(163)) - 640320**3 - 744,
             "log(2)": lambda: mpmath.log(2), "atan(1/7)": lambda: mpmath.atan(mpmath.mpf(1) / 7)}
    for expr, ref_fn in cases.items():
        prev = None
        for digits in (15, 30, 60, 120):
            mpmath.mp.dps = digits + 30
            ref = ref_fn()
            o = run("mathematical", "arbitrary_precision", expression=expr, digits=digits).outputs
            val = mpmath.mpf(o["value"])
            rel = abs(val - ref) / abs(ref)
            # digits significant digits requested: relative error <= 10^(1 - digits) (one unit in the last place).
            assert rel <= mpmath.mpf(10) ** (1 - digits), (expr, digits, rel)
            diff = mpmath.mpf(o["difference_from_higher_precision"])
            assert diff <= abs(ref) * mpmath.mpf(10) ** (1 - digits), (expr, digits)
            if prev is not None:  # refinement consistency: the coarser value agrees with the finer one
                assert abs(prev[1] - val) <= abs(ref) * mpmath.mpf(10) ** (1 - prev[0])
            prev = (digits, val)
    # float64 evaluation of the cancellation is meaningless (ref ~ -7.5e-13 vs terms ~ 2.6e17); the engine's float64
    # field is the correctly rounded high-precision value instead.
    naive = np.exp(np.pi * np.sqrt(163.0)) - 640320.0**3 - 744.0
    mpmath.mp.dps = 50
    ref = float(cases["exp(pi*sqrt(163)) - 640320^3 - 744"]())
    o = run("mathematical", "arbitrary_precision", expression="exp(pi*sqrt(163)) - 640320^3 - 744", digits=40).outputs
    assert abs(naive - ref) > 1e3 * abs(ref)
    assert o["float64"] == pytest.approx(ref, rel=1e-15)


@pytest.mark.acceptance(engine="mathematical", kind="edge",
                        reference="Hilbert(12) (cond ~1.7e16 by mpmath), exact singular and defective (Jordan) "
                                  "matrices must be flagged, not silently returned")
def test_ill_conditioned_singular_and_defective_are_flagged(run):
    n = 12
    H = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
    mpmath.mp.dps = 60
    s = mpmath.svd_r(mpmath.hilbert(n), compute_uv=False)
    cond_true = float(max(s) / min(s))
    assert cond_true > 1e16  # beyond float64: no digit of a forward estimate can be trusted
    r = run("mathematical", "matrix_properties", A=H)
    assert _checks(r)["well_conditioned"] is False
    assert any("Ill-conditioned" in w or "singular" in w for w in r.warnings), r.warnings

    sing = run("mathematical", "matrix_properties", A=[[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    assert sing.outputs["rank"] == 2 and sing.outputs["inverse"] is None
    assert any("singular" in w for w in sing.warnings)
    P = np.asarray(sing.outputs["pseudo_inverse"])
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    np.testing.assert_allclose(A @ P @ A, A, atol=1e-12)  # Moore-Penrose condition 1

    jordan = run("mathematical", "matrix_decomposition", A=[[1.0, 1.0], [0.0, 1.0]], decomposition="eig")
    assert jordan.outputs["reconstruction_error"] is None
    assert _checks(jordan)["diagonalizable"] is False
    assert any("defective" in w for w in jordan.warnings)
    assert jordan.validation.state.value == "warning"

    chol = run("mathematical", "matrix_decomposition", expect_success=False, A=[[1.0, 2.0], [2.0, 1.0]],
               decomposition="cholesky")
    assert chol.status.value == "failed" and "positive definite" in chol.errors[0]
