"""Engine 02 — Numerical Engine: ODE/PDE solving, quadrature, roots, linear solvers, convergence."""

from __future__ import annotations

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
from ucip.engines._common import as_array, downsample, ode_rhs


class ODEInputs(Inputs):
    equations: dict[str, str] = Field(..., description="state variable -> RHS expression, e.g. {'x': 'v', 'v': '-k*x'}")
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45"
    rtol: float = Field(1e-8, gt=0, lt=1)
    atol: float = Field(1e-10, gt=0)
    n_points: int = Field(500, ge=2, le=100_000)
    max_step: float | None = Field(None, gt=0)


class QuadInputs(Inputs):
    expression: str = Field(..., description="integrand in variable x, e.g. 'exp(-x^2)'")
    lower: float
    upper: float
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
    optional_packages = ["numba", "petsc4py", "dolfinx", "pyamg", "diffrax", "FiPy"]
    data_modalities = ["equations", "arrays", "matrices"]
    status = ImplementationStatus.PARTIAL
    limitations = ["Finite element and finite volume methods require the optional dolfinx/FiPy adapters (not bundled).",
                   "DAE solving is not implemented; stiff ODEs are supported via Radau/BDF/LSODA."]
    planned = ["finite_element (dolfinx adapter)", "finite_volume (FiPy adapter)", "DAE solver", "PETSc distributed solvers"]
    benchmark = "Harmonic oscillator x'' = -w^2 x against x(t) = cos(w t); 1-D heat equation against exp(-pi^2 a t) sin(pi x)."

    @algorithm("ode_solve", inputs=ODEInputs, capabilities=["ordinary_differential_equations", "initial_value_problems",
               "adaptive_step_size"], backend="scipy.integrate.solve_ivp", complexity="O(n_steps * n_state)",
               assumptions=["Right-hand side is sufficiently smooth for the chosen method", "Explicit methods assume non-stiff dynamics"])
    def ode_solve(self, p: ODEInputs, ctx) -> Out:
        """Solve an initial-value problem with adaptive step size."""
        state = list(p.initial_conditions)
        f = ode_rhs(p.equations, state, p.parameters)
        t_eval = np.linspace(p.t_span[0], p.t_span[1], p.n_points)
        kw = {"max_step": p.max_step} if p.max_step else {}
        sol = integrate.solve_ivp(f, p.t_span, [p.initial_conditions[v] for v in state], method=p.method,
                                  t_eval=t_eval, rtol=p.rtol, atol=p.atol, **kw)
        out = Out({"t": sol.t, "y": {v: sol.y[i] for i, v in enumerate(state)}, "success": bool(sol.success),
                   "message": sol.message, "nfev": int(sol.nfev), "method": p.method,
                   "tolerances": {"rtol": p.rtol, "atol": p.atol}})
        out.check("solver_success", sol.success, sol.message)
        out.check("finite_solution", bool(np.all(np.isfinite(sol.y))), None)
        out.uncertainty.append(UncertaintyEstimate(quantity="local_truncation_error", std=p.rtol, kind="tolerance",
                                                   source="numerical", method=p.method,
                                                   interpretation="Requested per-step relative tolerance; global error may be larger."))
        t, *ys = downsample(sol.t, *sol.y)
        out.visualizations.append(viz.line("ODE solution", t, dict(zip(state, ys, strict=False)), "t", "state"))
        if len(state) >= 2:
            out.visualizations.append(viz.line("Phase portrait", ys[0], {f"{state[1]} vs {state[0]}": ys[1]}, state[0], state[1]))
        return out

    @algorithm("quad", inputs=QuadInputs, capabilities=["numerical_integration"], backend="scipy.integrate.quad (QUADPACK)")
    def quad(self, p: QuadInputs, ctx) -> Out:
        """Adaptive Gauss-Kronrod quadrature with error estimate."""
        fn = compile_numeric(parse_expression(p.expression, ["x"]), ["x"])
        val, err = integrate.quad(lambda x: float(fn(x)), p.lower, p.upper, epsabs=p.epsabs, epsrel=p.epsrel, limit=500)
        out = Out({"value": val, "abs_error_estimate": err})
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

    @algorithm("bvp_solve", inputs=BVPInputs, capabilities=["boundary_value_problems"], backend="scipy.integrate.solve_bvp")
    def bvp_solve(self, p: BVPInputs, ctx) -> Out:
        """Collocation solver for two-point boundary value problems."""
        names = ["x", *p.variables, *p.parameters]
        fns = [compile_numeric(parse_expression(p.equations[v], names), names) for v in p.variables]
        bnames = [f"ya_{v}" for v in p.variables] + [f"yb_{v}" for v in p.variables] + list(p.parameters)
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
