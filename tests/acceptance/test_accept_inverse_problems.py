"""Acceptance tests for inverse_problems: synthetic truth generated with a different forward discretization than the
inversion (no inverse crime), regularization sensitivity, and reporting of non-identifiability."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

E = "inverse_problems"
N, W, SIGMA = 64, 0.03, 1e-3


def _truth(s):
    return np.sin(np.pi * s) + 0.5 * np.exp(-((s - 0.3) ** 2) / 0.005)


def _kernel(s, v):
    return np.exp(-((s - v) ** 2) / (2 * W**2)) / (math.sqrt(2 * math.pi) * W)


@pytest.fixture(scope="module")
def blur():
    """Inversion operator: midpoint rule on 64 cells. Data: adaptive quadrature of the continuous blur integral."""
    u = (np.arange(N) + 0.5) / N
    A = _kernel(u[:, None], u[None, :]) / N
    b_exact = np.array([quad(lambda v, s=s: _kernel(s, v) * _truth(v), 0, 1, points=[s], limit=200)[0] for s in u])
    b = b_exact + np.random.default_rng(0).normal(0, SIGMA, N)
    return A, b, _truth(u), b_exact


@pytest.mark.acceptance(engine="inverse_problems", kind="reference",
                        reference="data from scipy adaptive quadrature of the continuous blur, inversion on a 64-point "
                                  "midpoint discretization; Tikhonov beats the naive inverse for GCV and discrepancy")
def test_tikhonov_with_different_forward_discretization(run, blur):
    A, b, xt, b_exact = blur
    # the two discretizations genuinely differ, but by less than the noise (so a good regularized fit is possible)
    model_err = np.linalg.norm(A @ xt - b_exact)
    assert 1e-5 < model_err < SIGMA * math.sqrt(N)
    for sel in ("gcv", "discrepancy"):
        r = run(E, "tikhonov_regularization", A=A.tolist(), b=b.tolist(), x_true=xt.tolist(), noise_sigma=SIGMA, selection=sel)
        o = r.outputs
        assert o["relative_error"] < 0.05, (sel, o["relative_error"])
        assert o["relative_error_naive"] > 100 * o["relative_error"]  # naive inverse amplifies the noise
        assert any("ill-conditioned" in w for w in r.warnings)
        # the residual is at the noise level (discrepancy ratio in (0.5, 2)) even though the data were not made with A
        assert {c["name"]: c["passed"] for c in r.validation.checks}["residual_consistent_with_noise"]


@pytest.mark.acceptance(engine="inverse_problems", kind="metamorphic",
                        reference="Tikhonov theory (L = I): ||x_lambda|| non-increasing and ||A x_lambda - b|| "
                                  "non-decreasing in lambda; reconstruction error is U-shaped around the selected lambda")
def test_regularization_sensitivity(run, blur):
    A, b, xt, _ = blur
    lam0 = run(E, "tikhonov_regularization", A=A.tolist(), b=b.tolist(), selection="gcv").outputs["lambda"]
    factors = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]
    rows = []
    for f in factors:
        o = run(E, "tikhonov_regularization", A=A.tolist(), b=b.tolist(), x_true=xt.tolist(), regularization_parameter=lam0 * f).outputs
        rows.append((o["solution_seminorm"], o["residual_norm"], o["relative_error"]))
    norms, res, errs = map(np.array, zip(*rows, strict=True))
    assert np.all(np.diff(norms) <= 1e-12 * norms[:-1])
    assert np.all(np.diff(res) >= -1e-12 * res[1:])
    i = int(np.argmin(errs))
    assert 0 < i < len(factors) - 1  # interior minimum: both under- and over-regularization hurt
    assert errs[0] > 10 * errs[i] and errs[-1] > 3 * errs[i]
    # sensitivity actually reported: a 10x change of lambda around the GCV choice changes the error by < 10x,
    # while 1000x under-regularization destroys the reconstruction
    assert errs[3] < 0.05 and errs[0] > 1.0


@pytest.mark.acceptance(engine="inverse_problems", kind="reference",
                        reference="label-swap symmetry of x'=-k1 x, y'=-k2 y observed through x+y with x0=y0: "
                                  "(k1,k2) and (k2,k1) give identical fits; data from the closed form e^{-0.5t}+e^{-2t}")
def test_global_non_identifiability_reported(run):
    t = np.linspace(0, 5, 40)
    y = np.exp(-0.5 * t) + np.exp(-2.0 * t) + np.random.default_rng(1).normal(0, 0.005, t.size)
    r = run(E, "ode_parameter_estimation", equations={"x": "-k1*x", "y": "-k2*y"}, state_vars=["x", "y"],
            initial_state={"x": 1.0, "y": 1.0}, observables={"s": "x + y"},
            parameters={"k1": {"initial": 0.3, "lower": 0.01, "upper": 10}, "k2": {"initial": 3.0, "lower": 0.01, "upper": 10}},
            t=t.tolist(), observations={"s": y.tolist()}, n_starts=8, profile_likelihood=False)
    o = r.outputs
    est = sorted(o["estimates"].values())
    assert est == pytest.approx([0.5, 2.0], rel=0.03)
    # locally identifiable (full-rank FIM) but globally non-unique: the swapped optimum is found and reported
    assert o["identifiability"]["fim_rank"] == 2
    best = o["ssr_weighted"]
    swapped = [s for s in o["multistart"] if s["ssr"] < best * 1.05 and s["estimate"][0] > s["estimate"][1]]
    direct = [s for s in o["multistart"] if s["ssr"] < best * 1.05 and s["estimate"][0] < s["estimate"][1]]
    assert swapped and direct
    assert any("non-unique" in w for w in r.warnings)


@pytest.mark.acceptance(engine="inverse_problems", kind="edge",
                        reference="duplicated column -> null space reported and minimum-norm split (1, 1) of x=(2, 0) "
                                  "returned (closed form); discrepancy rule without noise_sigma and size mismatch rejected")
def test_null_space_and_invalid_inputs(run):
    rng = np.random.default_rng(2)
    c = rng.normal(size=20)
    A = np.column_stack([c, c])
    b = A @ np.array([2.0, 0.0])  # indistinguishable from (1, 1), (0, 2), ...
    r = run(E, "tikhonov_regularization", A=A.tolist(), b=b.tolist(), regularization_parameter=1e-6)
    assert r.outputs["conditioning"]["null_space_dimension"] == 1
    assert any("null space" in w for w in r.warnings)
    # Tikhonov with L = I converges to the minimum-norm solution, which splits the weight equally
    assert r.outputs["x"] == pytest.approx([1.0, 1.0], abs=1e-6)
    d = run(E, "tikhonov_regularization", expect_success=False, A=A.tolist(), b=b.tolist(), selection="discrepancy")
    assert d.status.value == "failed" and "noise_sigma" in d.errors[0]
    m = run(E, "tikhonov_regularization", expect_success=False, A=A.tolist(), b=b[:-1].tolist())
    assert m.status.value == "failed" and "rows" in m.errors[0]
