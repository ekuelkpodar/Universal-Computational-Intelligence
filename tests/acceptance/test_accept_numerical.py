"""Acceptance tests for the numerical engine's stiff initial-value solvers.

* Reference trajectories: a stiff linear system against the matrix exponential, and the Robertson kinetics problem
  against an independent SciPy Radau run that uses the analytic Jacobian, its sparsity pattern and per-component
  (scaled) absolute tolerances, none of which the engine exposes.
* Scaled tolerances: scaling the state and atol by a power of two must leave the solution unchanged up to that scale.
* E5 (stiff DETEST, IVP test set) stays an explicit unresolved case: the solvers report success, but the end point
  misses the published reference by > 1e4 tolerance units and the engine's own global error check flags it.
"""

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, sparse
from scipy.linalg import expm

METHODS = ["Radau", "BDF", "LSODA"]
NAMES = ["u", "v", "w"]
V = np.array([[1.0, 0.5, 0.2], [0.0, 1.0, 0.3], [0.1, 0.0, 1.0]])
A_STIFF = V @ np.diag([-1.0, -1e3, -1e5]) @ np.linalg.inv(V)  # stiffness ratio 1e5, non-normal
Y0 = np.array([1.0, 2.0, -1.0])
T_EVAL = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 2.0, 5.0]


def _linear_equations(A):
    return {NAMES[i]: " + ".join(f"({float(A[i, j])!r})*{NAMES[j]}" for j in range(3)) for i in range(3)}


def _checks(res) -> dict:
    return {c["name"]: c["passed"] for c in res.validation.checks}


def _states(res, names):
    return np.array([res.outputs["y"][k] for k in names])


@pytest.mark.acceptance(engine="numerical", kind="reference",
                        reference="matrix exponential expm(A t) y0 for a stiff non-normal linear system "
                                  "(eigenvalues -1, -1e3, -1e5)")
def test_stiff_linear_system_against_matrix_exponential(run):
    ref = np.array([expm(A_STIFF * t) @ Y0 for t in T_EVAL]).T
    for method in METHODS:
        errs = []
        for rtol in (1e-6, 1e-9):
            atol = 1e-2 * rtol
            r = run("numerical", "ode_solve", equations=_linear_equations(A_STIFF),
                    initial_conditions=dict(zip(NAMES, Y0.tolist(), strict=True)), t_span=[0, 5], t_eval=T_EVAL,
                    method=method, rtol=rtol, atol=atol)
            assert r.outputs["success"] and r.outputs["t"] == T_EVAL
            Y = _states(r, NAMES)
            weighted = float(np.max(np.abs(Y - ref) / (atol + rtol * np.abs(ref))))
            # Local error control gives a global error that is a modest multiple of the tolerance over five decay
            # times of the slow mode (measured <= 13); 100 leaves room without hiding an order-of-magnitude miss.
            assert weighted <= 100, (method, rtol, weighted)
            errs.append(float(np.max(np.abs(Y - ref))))
        # tolerance proportionality: with error ~ tol^(p/(p+1)) and order p >= 1, a 1000x tighter tolerance gives
        # at least ~1000^(1/2) = 31x smaller error; require 10x (BDF measured 30x, Radau and LSODA more)
        assert errs[1] < errs[0] / 10, (method, errs)


@pytest.mark.acceptance(engine="numerical", kind="reference",
                        reference="Robertson kinetics: SciPy Radau with analytic Jacobian, jac_sparsity and "
                                  "per-component atol [1e-14, 1e-18, 1e-14] at rtol 1e-12")
def test_robertson_against_analytic_jacobian_reference(run):
    def f(t, y):
        return [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2]

    def jac(t, y):
        return np.array([[-0.04, 1e4 * y[2], 1e4 * y[1]],
                         [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]],
                         [0.0, 6e7 * y[1], 0.0]])

    sparsity = sparse.csr_matrix(np.array([[1, 1, 1], [1, 1, 1], [0, 1, 0]]))
    t_eval = [0.0, 0.4, 4.0, 40.0]
    ref = integrate.solve_ivp(f, [0, 40], [1.0, 0.0, 0.0], method="Radau", jac=jac, rtol=1e-12,
                              atol=[1e-14, 1e-18, 1e-14], t_eval=t_eval)
    assert ref.success
    # the reference does not depend on how the Jacobian is supplied: a sparse finite-difference Jacobian agrees
    ref_fd = integrate.solve_ivp(f, [0, 40], [1.0, 0.0, 0.0], method="Radau", jac_sparsity=sparsity, rtol=1e-12,
                                 atol=[1e-14, 1e-18, 1e-14], t_eval=t_eval)
    np.testing.assert_allclose(ref_fd.y, ref.y, rtol=1e-9, atol=1e-20)
    names = ["y1", "y2", "y3"]
    eq = {"y1": "-0.04*y1 + 1e4*y2*y3", "y2": "0.04*y1 - 1e4*y2*y3 - 3e7*y2^2", "y3": "3e7*y2^2"}
    for method in METHODS:
        r = run("numerical", "ode_solve", equations=eq, initial_conditions={"y1": 1.0, "y2": 0.0, "y3": 0.0},
                t_span=[0, 40], t_eval=t_eval, method=method, rtol=1e-8, atol=1e-14)
        assert r.outputs["success"], method
        Y = _states(r, names)
        rel = np.abs(Y[:, 1:] - ref.y[:, 1:]) / np.abs(ref.y[:, 1:])
        # y2 ~ 1e-5 is resolved because the scalar atol (1e-14) sits far below it; global error <= 100 rtol
        assert float(rel.max()) <= 100 * 1e-8, (method, float(rel.max()))
        np.testing.assert_allclose(Y.sum(axis=0), 1.0, atol=1e-10)  # mass conservation of the kinetics


@pytest.mark.acceptance(engine="numerical", kind="metamorphic",
                        reference="state and atol scaled by 2^-20 (exact in binary): solution scales exactly; "
                                  "leaving atol unscaled loses >= 100x relative accuracy")
def test_scaled_tolerances_scale_the_solution(run):
    s = 2.0 ** -20
    ref = np.array([expm(A_STIFF * t) @ Y0 for t in T_EVAL]).T
    for method in METHODS:
        rtol, atol = 1e-6, 1e-8
        base = run("numerical", "ode_solve", equations=_linear_equations(A_STIFF),
                   initial_conditions=dict(zip(NAMES, Y0.tolist(), strict=True)), t_span=[0, 5], t_eval=T_EVAL,
                   method=method, rtol=rtol, atol=atol)
        scaled = run("numerical", "ode_solve", equations=_linear_equations(A_STIFF),
                     initial_conditions=dict(zip(NAMES, (s * Y0).tolist(), strict=True)), t_span=[0, 5],
                     t_eval=T_EVAL, method=method, rtol=rtol, atol=s * atol)
        unscaled = run("numerical", "ode_solve", equations=_linear_equations(A_STIFF),
                       initial_conditions=dict(zip(NAMES, (s * Y0).tolist(), strict=True)), t_span=[0, 5],
                       t_eval=T_EVAL, method=method, rtol=rtol, atol=atol)
        Yb, Ys, Yu = _states(base, NAMES), _states(scaled, NAMES), _states(unscaled, NAMES)
        np.testing.assert_allclose(Ys, s * Yb, rtol=1e-12, atol=0, err_msg=method)
        assert scaled.outputs["nfev"] == base.outputs["nfev"], method
        err_scaled = np.max(np.abs(Ys - s * ref)) / np.max(np.abs(s * ref))
        err_unscaled = np.max(np.abs(Yu - s * ref)) / np.max(np.abs(s * ref))
        assert err_unscaled > 100 * err_scaled, (method, err_scaled, err_unscaled)


# ----------------------------------------------------------------------------------------------- E5 (unresolved)
_IVP = Path(__file__).resolve().parents[2] / "validation" / "ivp_testset.py"


def _ivp_module():
    if "ivp_testset" in sys.modules:
        return sys.modules["ivp_testset"]
    spec = importlib.util.spec_from_file_location("ivp_testset", _IVP)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ivp_testset"] = mod
    spec.loader.exec_module(mod)
    return mod


def _e5():
    ivp = _ivp_module()
    if not (ivp.ROOT / "MANIFEST.json").exists() or ivp.missing_or_changed() != {}:
        pytest.skip("IVP test set files not cached: python scripts/fetch_ivp_testset.py")
    return ivp, ivp.parse(ivp.CACHE / "e5.f")


@pytest.mark.acceptance(engine="numerical", kind="edge",
                        reference="IVP test set E5 published reference solution (Mazzia & Magherini); components "
                                  "~1e-22 over t in [0, 1e13]")
def test_e5_is_reported_as_unresolved(run, registry):
    ivp, p = _e5()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in METHODS:
            row = ivp.run(registry, p, method, 1e-8, 1e-24)
            # every solver claims to reach t = 1e13, yet misses the reference by more than 1e4 tolerance units
            assert row["status"] == "ok" and row["tolerance_ratio"] > 1e4, row
        names = [f"y{i}" for i in range(1, p.neqn + 1)]
        r = run("numerical", "ode_solve", equations=dict(zip(names, p.rhs, strict=True)),
                initial_conditions=dict(zip(names, p.y0, strict=True)), t_span=[p.t0, p.tend], method="BDF",
                rtol=1e-8, atol=1e-24, n_points=2, global_error_check=True)
    checks = _checks(r)
    assert checks["solver_success"] is True  # the solver's own claim ...
    assert checks["global_error_within_tolerance"] is False  # ... is contradicted by the engine's error check
    assert r.validation.state.value == "warning"
    assert r.outputs["global_error_estimate"]["max_weighted"] > 100


@pytest.mark.acceptance(engine="numerical", kind="reference",
                        reference="IVP test set E5 published reference solution at t = 1e13")
@pytest.mark.xfail(strict=True, reason="known failure: E5 is not resolved by scipy's Radau/BDF/LSODA at rtol 1e-8, "
                                       "atol 1e-24; the end point misses the reference by 2e4-2e5 tolerance units "
                                       "(scd_rel about -3)")
def test_e5_resolved_within_tolerance(registry):
    ivp, p = _e5()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = ivp.run(registry, p, "LSODA", 1e-8, 1e-24)
    assert row["status"] == "ok" and row["tolerance_ratio"] <= 1.0, row


ROBER = {"y1": "-0.04*y1 + 1e4*y2*y3", "y2": "0.04*y1 - 1e4*y2*y3 - 3e7*y2^2", "y3": "3e7*y2^2"}


@pytest.mark.acceptance(engine="numerical", kind="reference",
                        reference="Robertson Jacobian by hand: [[-0.04, 1e4 y3, 1e4 y2], [0.04, -1e4 y3 - 6e7 y2, "
                                  "-1e4 y2], [0, 6e7 y2, 0]]; exact and finite-difference Jacobians give the same "
                                  "solution to the solver tolerance")
def test_symbolic_jacobian_is_exact_and_used(run, monkeypatch):
    from ucip.engines import numerical as N
    from ucip.engines._shared import ode_jacobian

    J = ode_jacobian(ROBER, ["y1", "y2", "y3"], {})
    rng = np.random.default_rng(0)
    for _ in range(5):
        y1, y2, y3 = rng.uniform(0, 1, 3)
        want = [[-0.04, 1e4 * y3, 1e4 * y2], [0.04, -1e4 * y3 - 6e7 * y2, -1e4 * y2], [0, 6e7 * y2, 0]]
        assert J(0.0, np.array([y1, y2, y3])) == pytest.approx(np.array(want), rel=1e-14, abs=1e-14)

    calls = []

    def counting(*a, **k):
        jac = ode_jacobian(*a, **k)
        return lambda t, y: calls.append(t) or jac(t, y)

    monkeypatch.setattr(N, "ode_jacobian", counting)
    common = dict(equations=ROBER, initial_conditions={"y1": 1.0, "y2": 0.0, "y3": 0.0}, t_span=[0, 40], method="BDF",
                  rtol=1e-8, atol={"y1": 1e-10, "y2": 1e-16, "y3": 1e-10}, n_points=3)
    sym = run("numerical", "ode_solve", jacobian="symbolic", **common).outputs
    assert calls and sym["jacobian"] == "symbolic" and sym["njev"] >= 1
    fd = run("numerical", "ode_solve", **common).outputs
    for v in ROBER:
        assert sym["y"][v][-1] == pytest.approx(fd["y"][v][-1], rel=1e-5, abs=1e-14)
    # Hairer & Wanner reference at t = 40: y1 = 0.7158270687, y3 = 0.2841637457
    assert sym["y"]["y1"][-1] == pytest.approx(0.7158270687, rel=1e-6)
    assert sym["y"]["y3"][-1] == pytest.approx(0.2841637457, rel=1e-6)
    bad = run("numerical", "ode_solve", expect_success=False, jacobian="symbolic", **{**common, "method": "RK45"})
    assert bad.status.value == "failed" and "implicit methods" in bad.errors[0]


@pytest.mark.acceptance(engine="numerical", kind="edge",
                        reference="a per-state atol equal for every state reproduces the scalar atol exactly; "
                                  "missing, extra or non-positive entries are refused")
def test_per_state_atol(run):
    common = dict(equations={"a": "-a", "b": "-50*b"}, initial_conditions={"a": 1.0, "b": 1.0}, t_span=[0, 2],
                  method="Radau", rtol=1e-6, n_points=5)
    scalar = run("numerical", "ode_solve", atol=1e-9, **common).outputs
    vec = run("numerical", "ode_solve", atol={"a": 1e-9, "b": 1e-9}, **common).outputs
    for v in ("a", "b"):
        assert np.array_equal(np.asarray(scalar["y"][v]), np.asarray(vec["y"][v]))
    ge = run("numerical", "ode_solve", atol={"a": 1e-9, "b": 1e-3}, global_error_check=True, **common).outputs
    assert ge["tolerances"]["atol"] == {"a": 1e-9, "b": 1e-3} and "global_error_estimate" in ge
    for bad in ({"a": 1e-9}, {"a": 1e-9, "b": 1e-9, "c": 1e-9}, {"a": 1e-9, "b": 0.0}, {"a": 1e-9, "b": -1.0}):
        r = run("numerical", "ode_solve", expect_success=False, atol=bad, **common)
        assert r.status.value == "failed", bad


@pytest.mark.acceptance(engine="numerical", kind="reference",
                        reference="method-of-lines reaction-diffusion u_i' = D (u_{i-1} - 2 u_i + u_{i+1}) - k u_i^2 "
                                  "(60 states): the Jacobian is tridiagonal (178 non-zeros), so a column-grouped "
                                  "finite-difference Jacobian needs about 3 RHS evaluations instead of 60; the "
                                  "solution must agree with the dense-Jacobian solve within the tolerances")
def test_structural_jacobian_sparsity(run):
    from ucip.engines._shared import ode_structure

    n = 60
    eq = {f"u{i}": f"D*({f'u{i - 1}' if i else '0'} - 2*u{i} + {f'u{i + 1}' if i < n - 1 else '0'}) - k*u{i}^2"
          for i in range(n)}
    ic = {f"u{i}": 1.0 if n // 3 <= i < 2 * n // 3 else 0.0 for i in range(n)}
    S = ode_structure(eq, list(eq), {"D": 400.0, "k": 1.0})
    np.testing.assert_array_equal(S, (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 1).astype(np.int8))
    common = dict(equations=eq, initial_conditions=ic, parameters={"D": 400.0, "k": 1.0}, t_span=[0, 1],
                  rtol=1e-6, atol=1e-9, n_points=5)
    for method in ("BDF", "Radau"):
        dense = run("numerical", "ode_solve", method=method, **common).outputs
        sparse = run("numerical", "ode_solve", method=method, jac_sparsity="structural", **common).outputs
        assert sparse["jac_sparsity"] == {"pattern": "structural", "nonzeros": 178, "density": 178 / n**2}
        assert dense["jac_sparsity"] is None
        per_jac = {k: (o["rhs_evaluations"] - o["nfev"]) / o["njev"] for k, o in (("dense", dense), ("sparse", sparse))}
        assert per_jac["dense"] >= n and per_jac["sparse"] <= 8, per_jac
        for v in eq:
            np.testing.assert_allclose(sparse["y"][v], dense["y"][v], rtol=1e-4, atol=1e-7)
    for bad, why in (({"method": "RK45"}, "only by Radau and BDF"), ({"method": "LSODA"}, "only by Radau and BDF"),
                     ({"method": "BDF", "jacobian": "symbolic"}, "finite-difference Jacobians")):
        r = run("numerical", "ode_solve", expect_success=False, jac_sparsity="structural", **{**common, **bad})
        assert r.status.value == "failed" and why in r.errors[0]
