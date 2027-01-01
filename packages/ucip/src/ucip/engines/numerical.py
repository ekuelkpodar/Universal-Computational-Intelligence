"""Engine 02 — Numerical Engine: ODE/PDE solving, quadrature, roots, linear solvers, convergence."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from pydantic import Field
from scipy import integrate, optimize, sparse
from scipy.sparse import linalg as spla

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample, ode_jacobian, ode_rhs, ode_structure


class ODEInputs(Inputs):
    equations: dict[str, str] = Field(..., description="state variable -> RHS expression, e.g. {'x': 'v', 'v': '-k*x'}")
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45"
    rtol: float = Field(1e-8, gt=0, lt=1)
    atol: float | dict[str, float] = Field(1e-10, description="absolute tolerance: one value, or one per state "
                                                              "variable (state -> atol, every state given)")
    jacobian: Literal["finite_difference", "symbolic"] = Field(
        "finite_difference", description="implicit methods (Radau, BDF, LSODA): 'symbolic' passes the exact Jacobian "
                                         "of the RHS, derived by differentiating the expressions")
    jac_sparsity: Literal["dense", "structural"] = Field(
        "dense", description="Radau and BDF with finite-difference Jacobians: 'structural' tells the solver which "
                             "entries can be non-zero (state j appears in the RHS of state i), so a sparse system "
                             "needs far fewer RHS evaluations per Jacobian; the pattern is a superset of the true "
                             "non-zeros, so no dependency is dropped")
    n_points: int = Field(500, ge=2, le=100_000)
    t_eval: list[float] | None = Field(None, min_length=2, max_length=100_000,
                                       description="report the solution at exactly these strictly increasing times "
                                                   "inside t_span (overrides n_points); use for irregular observation times")
    max_step: float | None = Field(None, gt=0)
    divergence_bound: float | None = Field(None, gt=0, description="stop the integration (reported as incomplete, "
                                           "success=false) when any |state| exceeds this bound; guards against "
                                           "finite-time blow-up, on which some methods otherwise stall")
    global_error_check: bool = Field(False, description="re-solve with rtol and atol 100x tighter and report the "
                                                        "difference as an estimate of the global error (about 2-5x cost)")


class QuadInputs(Inputs):
    expression: str = Field(..., description="integrand in variable x, e.g. 'exp(-x^2)'")
    lower: float = Field(..., allow_inf_nan=True, description="lower limit; -inf for an improper integral")
    upper: float = Field(..., allow_inf_nan=True, description="upper limit; inf for an improper integral")
    epsabs: float = 1e-10
    epsrel: float = 1e-10


class RootInputs(Inputs):
    equations: list[str] = Field(..., description="expressions equal to zero, e.g. ['x^2 - 2'] or a system")
    variables: list[str]
    initial_guess: list[float] | None = None
    bracket: tuple[float, float] | None = Field(None, description="scalar case: bracketing interval for Brent's method")
    tol: float = 1e-12


class DiffInputs(Inputs):
    expression: str
    variable: str = "x"
    at: list[float]
    order: Literal[1, 2] = 1
    step: float = Field(1e-4, gt=0)


class LinearSolveInputs(Inputs):
    A: list[list[float]] | None = Field(None, description="dense matrix")
    coo: dict[str, list[float]] | None = Field(None, description="sparse COO: {'row': [...], 'col': [...], 'data': [...], 'shape': [m, n]}")
    b: list[float]
    method: Literal["direct", "cg", "gmres", "bicgstab", "lsqr"] = "direct"
    tol: float = 1e-10
    maxiter: int = 10_000


class FEMInputs(Inputs):
    """Steady diffusion-reaction  -div(k grad u) + c u = f  on a rectangle with Dirichlet data u = g on the boundary."""

    domain: list[float] = Field([0.0, 1.0, 0.0, 1.0], min_length=4, max_length=4, description="[x0, x1, y0, y1]")
    k: str = Field("1", description="diffusion coefficient k(x, y) > 0")
    c: str = Field("0", description="reaction coefficient c(x, y) >= 0")
    f: str = Field("0", description="source f(x, y)")
    g: str = Field("0", description="Dirichlet boundary value g(x, y)")
    exact: str | None = Field(None, description="optional exact solution u(x, y) for L2 / H1-seminorm errors")
    element: Literal["P1", "P2"] = "P1"
    n: int = Field(16, ge=2, le=256, description="cells per side (each square split into two triangles)")
    convergence_levels: int = Field(0, ge=0, le=4, description="extra runs with n doubled each time (needs exact)")
    max_output_points: int = Field(4000, ge=100, le=50_000)


class HeatInputs(Inputs):
    length: float = Field(1.0, gt=0)
    diffusivity: float = Field(0.1, gt=0)
    nx: int = Field(51, ge=5, le=5000)
    t_final: float = Field(0.5, gt=0)
    initial: str = Field("sin(pi*x)", description="u(x, 0) as expression in x")
    left: float = 0.0
    right: float = 0.0
    scheme: Literal["crank_nicolson", "implicit_euler"] = "crank_nicolson"
    dt: float | None = Field(None, gt=0)
    analytic: str | None = Field(None, description="optional reference solution u(x,t) for error reporting")


class BVPInputs(Inputs):
    equations: dict[str, str] = Field(..., description="first-order system in independent variable x")
    variables: list[str]
    boundary: list[str] = Field(..., description="residual expressions using ya_<v> and yb_<v>, e.g. ['ya_y', 'yb_y - 1']")
    x_span: tuple[float, float]
    parameters: dict[str, float] = {}
    n_mesh: int = Field(50, ge=5, le=10_000)
    tol: float = 1e-6


class ConvergenceInputs(Inputs):
    equations: dict[str, str]
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    scheme: Literal["euler", "rk2", "rk4"] = "rk4"
    steps: list[int] = Field([50, 100, 200, 400, 800], min_length=3)


def _fixed_step(f, y0: np.ndarray, t0: float, t1: float, n: int, scheme: str) -> np.ndarray:
    h = (t1 - t0) / n
    y, t = y0.astype(float).copy(), t0
    for _ in range(n):
        if scheme == "euler":
            y = y + h * f(t, y)
        elif scheme == "rk2":
            k1 = f(t, y)
            y = y + h * f(t + h / 2, y + h / 2 * k1)
        else:
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h / 2 * k1)
            k3 = f(t + h / 2, y + h / 2 * k2)
            k4 = f(t + h, y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return y


class NumericalEngine(Engine):
    id = "numerical"
    number = 2
    name = "Numerical Engine"
    description = "Numerical approximation and equation solving: ODE/BVP/PDE solvers, quadrature, roots, sparse and iterative linear solvers, convergence analysis."
    subsystem = "mathematical-foundations"
    domains = ["physics", "biology", "engineering", "chemistry", "economics", "climate"]
    primary_packages = ["numpy", "scipy"]
    optional_packages = ["scikit-fem", "numba", "petsc4py", "dolfinx", "pyamg", "diffrax", "FiPy"]
    data_modalities = ["equations", "arrays", "matrices"]
    status = ImplementationStatus.PARTIAL
    limitations = ["Finite elements: 2-D rectangles, P1/P2 triangles, steady diffusion-reaction with Dirichlet data "
                   "(scikit-fem); no Neumann/Robin data, general meshes, time dependence or 3-D yet. Finite volumes need "
                   "the optional FiPy adapter (not bundled).",
                   "DAE solving is not implemented; stiff ODEs are supported via Radau/BDF/LSODA."]
    planned = ["finite elements on general meshes, Neumann/Robin data and time-dependent problems", "finite_volume (FiPy adapter)", "DAE solver", "PETSc distributed solvers"]
    benchmark = ("Harmonic oscillator x'' = -w^2 x against x(t) = cos(w t); 1-D heat equation against exp(-pi^2 a t) sin(pi x); "
                 "finite elements reach the theoretical L2/H1 orders (2/1 for P1, 3/2 for P2) on a manufactured solution.")

    @algorithm("ode_solve", inputs=ODEInputs, capabilities=["ordinary_differential_equations", "initial_value_problems",
               "adaptive_step_size"], backend="scipy.integrate.solve_ivp", complexity="O(n_steps * n_state)",
               assumptions=["Right-hand side is sufficiently smooth for the chosen method", "Explicit methods assume non-stiff dynamics"])
    def ode_solve(self, p: ODEInputs, ctx) -> Out:
        """Solve an initial-value problem with adaptive step size."""
        state = list(p.initial_conditions)
        f_raw = ode_rhs(p.equations, state, p.parameters)
        calls = [0]

        def f(t, y):  # counts every RHS evaluation, including those of finite-difference Jacobians (scipy's nfev
            calls[0] += 1  # leaves those out)
            return f_raw(t, y)
        if isinstance(p.atol, dict):
            if set(p.atol) != set(state):
                raise InputValidationError(f"per-state atol must give exactly the state variables {state}")
            atol0 = np.array([p.atol[v] for v in state], float)
        else:
            atol0 = np.array([p.atol] * len(state), float)
        if not np.all(np.isfinite(atol0)) or np.any(atol0 <= 0):
            raise InputValidationError("atol must be positive and finite")
        if p.t_eval is not None:
            t_eval = np.asarray(p.t_eval, float)
            lo, hi = min(p.t_span), max(p.t_span)
            step = np.diff(t_eval)
            monotone = np.all(step > 0) if p.t_span[1] > p.t_span[0] else np.all(step < 0)
            if not np.all(np.isfinite(t_eval)) or not monotone:
                raise InputValidationError("t_eval must be finite and strictly monotone in the direction of t_span")
            if t_eval.min() < lo or t_eval.max() > hi:
                raise InputValidationError("t_eval must lie inside t_span")
        else:
            t_eval = np.linspace(p.t_span[0], p.t_span[1], p.n_points)
        y0 = [p.initial_conditions[v] for v in state]
        kw: dict = {"max_step": p.max_step} if p.max_step else {}
        if p.jacobian == "symbolic":
            if p.method not in ("Radau", "BDF", "LSODA"):
                raise InputValidationError(f"jacobian='symbolic' is used only by implicit methods (Radau, BDF, LSODA); "
                                           f"{p.method} does not use a Jacobian")
            kw["jac"] = ode_jacobian(p.equations, state, p.parameters)
        sparsity = None
        if p.jac_sparsity == "structural":
            if p.method not in ("Radau", "BDF"):
                raise InputValidationError(f"jac_sparsity='structural' is used only by Radau and BDF; {p.method} "
                                           "ignores a sparsity pattern")
            if p.jacobian == "symbolic":
                raise InputValidationError("jac_sparsity applies to finite-difference Jacobians; with "
                                           "jacobian='symbolic' the exact Jacobian is used instead")
            from scipy.sparse import csc_matrix

            sparsity = csc_matrix(ode_structure(p.equations, state, p.parameters))
            kw["jac_sparsity"] = sparsity
        if p.divergence_bound:
            bound = p.divergence_bound

            def diverged(_t, y):
                return bound - float(np.max(np.abs(y))) if np.all(np.isfinite(y)) else -1.0

            diverged.terminal = True
            kw["events"] = diverged

        def solve(rtol: float, atol):
            sol = integrate.solve_ivp(f, p.t_span, y0, method=p.method, t_eval=t_eval, rtol=rtol, atol=atol, **kw)
            # On failure scipy can return y as an empty list; keep the (n_state, n_points) shape.
            return sol, np.asarray(sol.y, dtype=float).reshape(len(state), -1)

        sol, Y = solve(p.rtol, atol0 if isinstance(p.atol, dict) else float(p.atol))
        rhs_evaluations = calls[0]
        stopped = bool(p.divergence_bound and sol.status == 1)
        success = bool(sol.success) and not stopped
        message = (f"stopped: |state| exceeded divergence_bound {p.divergence_bound:g} at t={float(sol.t_events[0][0]):.6g}"
                   if stopped and sol.t_events and len(sol.t_events[0]) else sol.message)
        out = Out({"t": sol.t, "y": {v: Y[i] for i, v in enumerate(state)}, "success": success, "diverged": stopped,
                   "message": message, "nfev": int(sol.nfev), "njev": int(sol.njev), "nlu": int(sol.nlu),
                   "rhs_evaluations": rhs_evaluations,
                   "method": p.method, "jacobian": p.jacobian if p.method in ("Radau", "BDF", "LSODA") else None,
                   "tolerances": {"rtol": p.rtol, "atol": p.atol},
                   "jac_sparsity": None if sparsity is None else
                   {"pattern": "structural", "nonzeros": int(sparsity.nnz), "density": sparsity.nnz / len(state) ** 2}})
        out.check("solver_success", success, message)
        out.check("finite_solution", bool(np.all(np.isfinite(Y))), None)
        if p.global_error_check and success:
            fine_atol = np.maximum(atol0 / 100, 1e-300)
            fine, Yf = solve(p.rtol / 100, fine_atol if isinstance(p.atol, dict) else float(fine_atol[0]))
            if fine.success and Yf.shape == Y.shape:
                diff = np.abs(Y - Yf)
                scale = atol0[:, None] + p.rtol * np.abs(Yf)
                ratio = float(np.max(diff / scale))
                out.outputs["global_error_estimate"] = {
                    "max_abs": float(np.max(diff)), "max_weighted": ratio, "nfev_reference": int(fine.nfev),
                    "per_state_max_abs": {v: float(np.max(diff[i])) for i, v in enumerate(state)}}
                out.check("global_error_within_tolerance", ratio <= 100.0,
                          f"max |y - y_ref| / (atol + rtol |y_ref|) = {ratio:.3g} against a re-solve with 100x "
                          "tighter tolerances", severity="warning")
            else:
                out.warnings.append(f"global error check: the tighter re-solve failed ({fine.message})")
        out.uncertainty.append(UncertaintyEstimate(quantity="local_truncation_error", std=p.rtol, kind="tolerance",
                                                   source="numerical", method=p.method,
                                                   interpretation="Requested per-step relative tolerance; global error may be larger."))
        if Y.shape[1]:
            t, *ys = downsample(sol.t, *Y)
            out.visualizations.append(viz.line("ODE solution", t, dict(zip(state, ys, strict=False)), "t", "state"))
            if len(state) >= 2:
                out.visualizations.append(viz.line("Phase portrait", ys[0], {f"{state[1]} vs {state[0]}": ys[1]}, state[0], state[1]))
        return out

    @algorithm("quad", inputs=QuadInputs, capabilities=["numerical_integration"], backend="scipy.integrate.quad (QUADPACK)")
    def quad(self, p: QuadInputs, ctx) -> Out:
        """Adaptive Gauss-Kronrod quadrature with error estimate."""
        if np.isnan(p.lower) or np.isnan(p.upper):
            raise InputValidationError("integration limits must be numbers (+-inf allowed for improper integrals)")
        fn = compile_numeric(parse_expression(p.expression, ["x"]), ["x"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            res = integrate.quad(lambda x: float(fn(x)), p.lower, p.upper, epsabs=p.epsabs, epsrel=p.epsrel, limit=500,
                                 full_output=1)
        val, err = res[0], res[1]
        # full_output returns a 4th item (QUADPACK's message) only when ier != 0: subdivision limit, roundoff, bad
        # integrand, no convergence of the extrapolation, or "probably divergent". The value is then not an
        # integral estimate (a divergent improper integral such as 1/x on [1, inf) still returns a finite number).
        converged = len(res) == 3
        out = Out({"value": val, "abs_error_estimate": err, "quadpack_converged": converged})
        out.check("quadpack_converged", converged, None if converged else str(res[3]).strip().split("\n")[0])
        if not converged:
            msg = str(res[3]).strip().split("\n")[0]
            out.warnings.append(f"QUADPACK did not converge ({msg}). The value is not a reliable estimate of the "
                                "integral; an improper integral may diverge.")
        out.uncertainty.append(UncertaintyEstimate(quantity="integral", estimate=val, std=err, kind="tolerance",
                                                   source="numerical", method="QUADPACK QAGS",
                                                   interpretation="Absolute error estimate reported by QUADPACK."))
        out.check("error_within_tolerance", err <= max(p.epsabs, p.epsrel * abs(val)) * 10, err, severity="warning")
        return out

    @algorithm("root_find", inputs=RootInputs, capabilities=["root_finding", "nonlinear_equation_solving"],
               backend="scipy.optimize.brentq / scipy.optimize.root (hybr)")
    def root_find(self, p: RootInputs, ctx) -> Out:
        """Find roots of scalar equations (Brent) or nonlinear systems (Powell hybrid)."""
        if len(p.equations) != len(p.variables):
            raise InputValidationError("number of equations must equal number of variables")
        fns = [compile_numeric(parse_expression(e, p.variables), p.variables) for e in p.equations]
        if len(fns) == 1 and p.bracket is not None:
            r, info = optimize.brentq(lambda x: float(fns[0](x)), *p.bracket, xtol=p.tol, full_output=True)
            sol, conv, msg, nit = [r], info.converged, info.flag, info.iterations
        else:
            x0 = np.asarray(p.initial_guess or [1.0] * len(fns), dtype=float)
            res = optimize.root(lambda x: [float(f(*x)) for f in fns], x0, tol=p.tol)
            sol, conv, msg, nit = res.x.tolist(), bool(res.success), res.message, int(res.get("nfev", 0))
        resid = [float(f(*sol)) for f in fns]
        out = Out({"solution": dict(zip(p.variables, sol, strict=False)), "converged": conv, "message": msg, "iterations": nit,
                   "residuals": resid, "max_abs_residual": float(np.max(np.abs(resid)))})
        out.check("converged", conv, msg)
        out.check("small_residual", max(abs(r) for r in resid) < 1e-6, resid, severity="warning")
        out.warnings.append("Nonlinear systems may have multiple roots; the result depends on the initial guess.")
        return out

    @algorithm("differentiate", inputs=DiffInputs, capabilities=["numerical_differentiation"], backend="central differences")
    def differentiate(self, p: DiffInputs, ctx) -> Out:
        """Central finite-difference derivative with Richardson error estimate."""
        fn = compile_numeric(parse_expression(p.expression, [p.variable]), [p.variable])
        x = np.asarray(p.at, dtype=float)

        def d(h):
            if p.order == 1:
                return (fn(x + h) - fn(x - h)) / (2 * h)
            return (fn(x + h) - 2 * fn(x) + fn(x - h)) / h**2

        d1, d2 = d(p.step), d(p.step / 2)
        rich = d2 + (d2 - d1) / 3.0
        return Out({"x": x, "derivative": rich, "error_estimate": np.abs(d2 - d1) / 3.0, "order": p.order})

    @algorithm("linear_solve", inputs=LinearSolveInputs, capabilities=["sparse_linear_solvers", "iterative_solvers"],
               backend="scipy.sparse.linalg")
    def linear_solve(self, p: LinearSolveInputs, ctx) -> Out:
        """Solve Ax=b with dense/sparse direct or Krylov iterative methods; reports residual."""
        if p.coo is not None:
            shape = tuple(int(s) for s in p.coo["shape"])
            A = sparse.coo_matrix((p.coo["data"], (np.asarray(p.coo["row"], int), np.asarray(p.coo["col"], int))), shape=shape).tocsr()
        elif p.A is not None:
            A = sparse.csr_matrix(as_array(p.A, "A", 2))
        else:
            raise InputValidationError("provide A (dense) or coo (sparse)")
        b = as_array(p.b, "b", 1)
        if b.shape != (A.shape[0],):
            raise InputValidationError(f"b has {b.size} entries for {A.shape[0]} rows of A")
        if p.method not in ("direct", "lsqr") and A.shape[0] != A.shape[1]:
            raise InputValidationError(f"method '{p.method}' needs a square A (got {A.shape[0]} x {A.shape[1]})")
        info = 0
        if p.method == "direct":
            x = spla.spsolve(A.tocsc(), b) if A.shape[0] == A.shape[1] else spla.lsqr(A, b, atol=p.tol)[0]
        elif p.method == "lsqr":
            x = spla.lsqr(A, b, atol=p.tol, btol=p.tol, iter_lim=p.maxiter)[0]
        else:
            solver = {"cg": spla.cg, "gmres": spla.gmres, "bicgstab": spla.bicgstab}[p.method]
            x, info = solver(A, b, rtol=p.tol, maxiter=p.maxiter)
        resid = float(np.linalg.norm(A @ x - b))
        out = Out({"x": x, "residual_norm": resid, "relative_residual": resid / max(np.linalg.norm(b), 1e-300),
                   "converged": info == 0, "nnz": int(A.nnz), "shape": list(A.shape), "method": p.method})
        out.check("converged", info == 0, info)
        out.check("residual_small", resid / max(np.linalg.norm(b), 1e-300) < 1e-6, resid, severity="warning")
        if p.method == "cg":
            out.assumptions.append("Conjugate gradient assumes A is symmetric positive definite.")
        return out

    @algorithm("heat_equation_1d", inputs=HeatInputs, capabilities=["partial_differential_equations", "finite_difference_methods"],
               backend="finite differences + scipy.sparse", complexity="O(nx * nt)",
               assumptions=["Homogeneous medium with constant diffusivity", "Dirichlet boundary conditions"])
    def heat_equation_1d(self, p: HeatInputs, ctx) -> Out:
        """Solve u_t = a u_xx on [0, L] with Dirichlet BCs (Crank-Nicolson or implicit Euler)."""
        x = np.linspace(0, p.length, p.nx)
        dx = x[1] - x[0]
        dt = p.dt or 0.5 * dx
        nt = max(1, int(np.ceil(p.t_final / dt)))
        dt = p.t_final / nt
        u0 = compile_numeric(parse_expression(p.initial, ["x"]), ["x"])
        u = np.broadcast_to(u0(x), x.shape).astype(float).copy()
        u[0], u[-1] = p.left, p.right
        n = p.nx - 2
        r = p.diffusivity * dt / dx**2
        lap = sparse.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csc")
        eye = sparse.identity(n, format="csc")
        theta = 0.5 if p.scheme == "crank_nicolson" else 1.0
        lhs = spla.splu((eye - theta * r * lap).tocsc())
        rhs_m = eye + (1 - theta) * r * lap
        bc = np.zeros(n)
        bc[0], bc[-1] = p.left, p.right
        frames = [u.copy()]
        for k in range(nt):
            if k % max(1, nt // 20) == 0:
                ctx.check_cancelled()
                ctx.progress(k / nt, "time stepping")
            u[1:-1] = lhs.solve(rhs_m @ u[1:-1] + r * bc)
            if (k + 1) % max(1, nt // 10) == 0:
                frames.append(u.copy())
        out = Out({"x": x, "u_final": u, "dt": dt, "nt": nt, "courant_number": r, "scheme": p.scheme,
                   "snapshots": frames})
        if p.analytic:
            ref = compile_numeric(parse_expression(p.analytic, ["x", "t"]), ["x", "t"])(x, p.t_final)
            err = float(np.max(np.abs(u - ref)))
            out.outputs["max_abs_error_vs_analytic"] = err
            out.check("matches_analytic", err < 1e-2, err, severity="warning")
        out.visualizations.append(viz.heatmap("u(x, t) snapshots", np.array(frames).tolist(), x=np.round(x, 4), colorscale="Viridis"))
        return out

    @algorithm("finite_element", inputs=FEMInputs,
               capabilities=["finite_element_methods", "partial_differential_equations", "elliptic_pde", "poisson_equation"],
               backend="scikit-fem (Lagrange P1/P2 triangles, sparse direct solve)", requires=["skfem"],
               complexity="O(dofs^1.5) sparse direct solve in 2-D",
               references=["Gustafsson & McBain 2020, JOSS 5(52):2369 (scikit-fem)", "Brenner & Scott, The Mathematical "
                           "Theory of Finite Element Methods"],
               assumptions=["k > 0 and c >= 0 on the domain (coercive problem)", "Dirichlet data on the whole boundary"])
    def finite_element(self, p: FEMInputs, ctx) -> Out:
        """Solve a 2-D steady diffusion-reaction problem with conforming Lagrange elements; optional error norms and
        observed convergence order against an exact solution."""
        import skfem as fem
        from skfem.helpers import dot, grad

        x0, x1, y0, y1 = p.domain
        if not (x1 > x0 and y1 > y0):
            raise InputValidationError("domain must be [x0, x1, y0, y1] with x1 > x0 and y1 > y0")
        fns = {}
        for name in ("k", "c", "f", "g") + (("exact",) if p.exact else ()):
            fns[name] = compile_numeric(parse_expression(getattr(p, name), allowed_symbols={"x", "y"}), ["x", "y"])
        if p.exact:
            import sympy as sp

            ue = parse_expression(p.exact, allowed_symbols={"x", "y"})
            fns["exact_x"] = compile_numeric(sp.diff(ue, sp.Symbol("x", real=True)), ["x", "y"])
            fns["exact_y"] = compile_numeric(sp.diff(ue, sp.Symbol("y", real=True)), ["x", "y"])
        if p.convergence_levels and not p.exact:
            raise InputValidationError("convergence_levels needs an exact solution")

        def ev(name, x, y):
            return np.broadcast_to(np.asarray(fns[name](x, y), dtype=float), np.shape(x))

        @fem.BilinearForm
        def a(u, v, w):
            x, y = w.x
            return ev("k", x, y) * dot(grad(u), grad(v)) + ev("c", x, y) * u * v

        @fem.LinearForm
        def rhs(v, w):
            x, y = w.x
            return ev("f", x, y) * v

        @fem.Functional
        def l2(w):
            x, y = w.x
            return (w["uh"] - ev("exact", x, y)) ** 2

        @fem.Functional
        def h1semi(w):
            x, y = w.x
            gx, gy = w["uh"].grad
            return (gx - ev("exact_x", x, y)) ** 2 + (gy - ev("exact_y", x, y)) ** 2

        def solve(n):
            ctx.check_cancelled()
            m = fem.MeshTri.init_tensor(np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1))
            basis = fem.Basis(m, fem.ElementTriP1() if p.element == "P1" else fem.ElementTriP2())
            if basis.N > 400_000:
                raise InputValidationError(f"too many degrees of freedom ({basis.N})")
            A, b = a.assemble(basis), rhs.assemble(basis)
            kmin = float(np.min(ev("k", *m.p)))
            cmin = float(np.min(ev("c", *m.p)))
            uD = basis.project(lambda x: ev("g", x[0], x[1]))
            D = basis.get_dofs()
            u = fem.solve(*fem.condense(A, b, x=uD, D=D))
            res: dict = {"n": n, "h": max(x1 - x0, y1 - y0) / n, "dofs": int(basis.N), "elements": int(m.t.shape[1])}
            if p.exact:
                uh = basis.interpolate(u)
                res["l2_error"] = float(np.sqrt(l2.assemble(basis, uh=uh)))
                res["h1_seminorm_error"] = float(np.sqrt(h1semi.assemble(basis, uh=uh)))
            return m, basis, u, res, kmin, cmin

        m, basis, u, first, kmin, cmin = solve(p.n)
        if kmin <= 0 or cmin < 0:
            raise InputValidationError(f"coefficients must satisfy k > 0 and c >= 0 (min k {kmin:.3g}, min c {cmin:.3g} at nodes)")
        runs = [first]
        n = p.n
        for _ in range(p.convergence_levels):
            n *= 2
            runs.append(solve(n)[3])
        out = Out({"element": p.element, "mesh": {"nodes": int(m.p.shape[1]), "elements": int(m.t.shape[1])},
                   "dofs": first["dofs"], "runs": runs})
        nodal = u[: m.p.shape[1]] if p.element == "P2" else u  # P2: vertex dofs come first in scikit-fem
        idx = np.unique(np.linspace(0, m.p.shape[1] - 1, min(m.p.shape[1], p.max_output_points)).round().astype(int))
        out.outputs["solution"] = {"x": m.p[0, idx], "y": m.p[1, idx], "u": nodal[idx], "n_nodes": int(m.p.shape[1]),
                                   "downsampled": bool(len(idx) < m.p.shape[1])}
        out.outputs["u_min"], out.outputs["u_max"] = float(nodal.min()), float(nodal.max())
        if len(runs) > 1:
            for key in ("l2_error", "h1_seminorm_error"):
                e = np.array([r[key] for r in runs])
                h = np.array([r["h"] for r in runs])
                with np.errstate(divide="ignore", invalid="ignore"):
                    orders = np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
                out.outputs[f"observed_order_{key}"] = orders
            expected = {"P1": (2, 1), "P2": (3, 2)}[p.element]
            out.outputs["expected_order"] = {"l2": expected[0], "h1_seminorm": expected[1]}
            last = float(out.outputs["observed_order_l2_error"][-1])
            out.check("l2_order_near_theory", abs(last - expected[0]) < 0.3, {"observed": last, "expected": expected[0]},
                      severity="warning")
        order = np.lexsort((m.p[0], m.p[1]))  # tensor mesh: vertices form an (n+1) x (n+1) grid
        grid = nodal[order].reshape(p.n + 1, p.n + 1)
        step = max(1, (p.n + 1) // 128)
        out.visualizations.append(viz.heatmap("FEM solution u(x, y)", grid[::step, ::step],
                                              x=np.linspace(x0, x1, p.n + 1)[::step], y=np.linspace(y0, y1, p.n + 1)[::step]))
        return out

    @algorithm("bvp_solve", inputs=BVPInputs, capabilities=["boundary_value_problems"], backend="scipy.integrate.solve_bvp")
    def bvp_solve(self, p: BVPInputs, ctx) -> Out:
        """Collocation solver for two-point boundary value problems."""
        names = ["x", *p.variables, *p.parameters]
        fns = [compile_numeric(parse_expression(p.equations[v], names), names) for v in p.variables]
        bnames = [f"ya_{v}" for v in p.variables] + [f"yb_{v}" for v in p.variables] + list(p.parameters)
        if len(p.boundary) != len(p.variables) + len(p.parameters):
            raise InputValidationError(f"need {len(p.variables) + len(p.parameters)} boundary conditions (one per "
                                       f"variable plus one per unknown parameter), got {len(p.boundary)}")
        bfns = [compile_numeric(parse_expression(b, bnames), bnames) for b in p.boundary]
        pv = list(p.parameters.values())

        def fun(x, y):
            return np.array([np.broadcast_to(f(x, *y, *pv), x.shape) for f in fns])

        def bc(ya, yb):
            return np.array([float(f(*ya, *yb, *pv)) for f in bfns])

        xm = np.linspace(*p.x_span, p.n_mesh)
        sol = integrate.solve_bvp(fun, bc, xm, np.zeros((len(p.variables), xm.size)), tol=p.tol, max_nodes=100_000)
        out = Out({"x": sol.x, "y": {v: sol.y[i] for i, v in enumerate(p.variables)}, "success": bool(sol.success),
                   "message": sol.message, "max_rms_residual": float(np.max(sol.rms_residuals))})
        out.check("solver_success", sol.success, sol.message)
        return out

    @algorithm("convergence_study", inputs=ConvergenceInputs, capabilities=["numerical_convergence_analysis"],
               backend="fixed-step Euler/RK2/RK4 + Richardson", assumptions=["Solution is smooth on the interval"])
    def convergence_study(self, p: ConvergenceInputs, ctx) -> Out:
        """Empirical order of convergence of a fixed-step scheme via successive refinement."""
        state = list(p.initial_conditions)
        f = ode_rhs(p.equations, state, p.parameters)
        y0 = np.array([p.initial_conditions[v] for v in state])
        ref = integrate.solve_ivp(f, p.t_span, y0, method="DOP853", rtol=1e-13, atol=1e-13).y[:, -1]
        errs = [float(np.linalg.norm(_fixed_step(f, y0, *p.t_span, n, p.scheme) - ref)) for n in p.steps]
        hs = [(p.t_span[1] - p.t_span[0]) / n for n in p.steps]
        slope = float(np.polyfit(np.log(hs), np.log(np.maximum(errs, 1e-300)), 1)[0])
        expected = {"euler": 1, "rk2": 2, "rk4": 4}[p.scheme]
        out = Out({"step_sizes": hs, "errors": errs, "observed_order": slope, "theoretical_order": expected})
        out.check("order_matches_theory", abs(slope - expected) < 0.5, {"observed": slope, "expected": expected}, severity="warning")
        out.visualizations.append(viz.line("Convergence (log-log)", np.log10(hs), {"log10 error": np.log10(np.maximum(errs, 1e-300))},
                                           "log10 h", "log10 error", mode="lines+markers"))
        return out
