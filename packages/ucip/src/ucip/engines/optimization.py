"""Engine 11 — Optimization Engine: LP/MILP, convex, nonlinear, global, combinatorial, CP, multiobjective,
Bayesian, evolutionary, robust, stochastic, scheduling and network-flow optimization.

Every model is given declaratively: variables with bounds plus objective/constraints written as safe
expressions (parsed with :mod:`ucip.core.expressions`, never ``eval``) or as matrices.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import ConfigDict, Field
from scipy import optimize, sparse, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import as_array

# --------------------------------------------------------------------------- shared model pieces


class VarSpec(Spec):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., max_length=40)
    lower: float | None = Field(0.0, description="lower bound (None = -inf). Default 0 for LP-style models")
    upper: float | None = None
    integer: bool = False
    initial: float | None = None


class FreeVarSpec(VarSpec):
    lower: float | None = None


def _norm_relation(text: str) -> str:
    # accept a single '=' as equality
    return re.sub(r"(?<![<>=!])=(?!=)", "==", text)


def _parse_constraint(text: str, names: list[str]) -> tuple[sp.Expr, str]:
    """Return (g, kind) meaning g <= 0 ('ineq') or g == 0 ('eq')."""
    rel = parse_expression(_norm_relation(text), allowed_symbols=names, allow_relational=True)
    if rel in (sp.true, sp.false) or not isinstance(rel, sp.core.relational.Relational):
        raise InputValidationError(f"constraint '{text}' is not a relation between variables (or is trivially {rel})")
    if isinstance(rel, sp.Ne):
        raise InputValidationError(f"'!=' constraints are not supported: '{text}'")
    lhs, rhs = rel.lhs, rel.rhs
    if isinstance(rel, (sp.Le, sp.Lt)):
        return sp.expand(lhs - rhs), "ineq"
    if isinstance(rel, (sp.Ge, sp.Gt)):
        return sp.expand(rhs - lhs), "ineq"
    return sp.expand(lhs - rhs), "eq"


def _linear_coeffs(expr: sp.Expr, names: list[str], what: str) -> tuple[np.ndarray, float]:
    syms = [sp.Symbol(n, real=True) for n in names]
    coeffs = []
    for s in syms:
        d = sp.diff(expr, s)
        if not d.is_number:
            raise InputValidationError(f"{what} is not linear in '{s}': {expr}")
        coeffs.append(float(d))
    const = expr.subs(dict.fromkeys(syms, 0))
    if not const.is_number:
        raise InputValidationError(f"{what} contains unknown symbols: {expr}")
    return np.array(coeffs), float(const)


def _compile_scalar(text: str, names: list[str], with_grad: bool = True):
    expr = parse_expression(text, allowed_symbols=names)
    f = compile_numeric(expr, names)
    fn = lambda x: float(f(*x))  # noqa: E731
    if not with_grad:
        return fn, None, expr
    gs = [compile_numeric(sp.diff(expr, sp.Symbol(n, real=True)), names) for n in names]
    grad = lambda x: np.array([float(g(*x)) for g in gs])  # noqa: E731
    return fn, grad, expr


def _bounds(vars_: list[VarSpec]) -> list[tuple[float | None, float | None]]:
    return [(v.lower, v.upper) for v in vars_]


def _finite_bounds(vars_: list[VarSpec]) -> np.ndarray:
    b = np.array([[np.nan if v.lower is None else v.lower, np.nan if v.upper is None else v.upper] for v in vars_], float)
    if not np.all(np.isfinite(b)):
        raise InputValidationError("this algorithm needs finite lower and upper bounds for every variable")
    if np.any(b[:, 0] >= b[:, 1]):
        raise InputValidationError("each lower bound must be < upper bound")
    return b


def _coo(spec: dict[str, list[float]], n: int, name: str) -> sparse.csr_matrix:
    """A COO dict {'row', 'col', 'data', 'shape'} -> CSR, with index and shape checks."""
    try:
        shape = tuple(int(v) for v in spec["shape"])
        rows = np.asarray(spec["row"], dtype=np.int64)
        cols = np.asarray(spec["col"], dtype=np.int64)
        data = as_array(spec["data"], f"{name}.data", 1)
    except (KeyError, TypeError, ValueError) as exc:
        raise InputValidationError(f"{name}: needs 'row', 'col', 'data' and 'shape' ({exc})") from None
    if len(shape) != 2 or shape[1] != n or shape[0] < 0:
        raise InputValidationError(f"{name}: shape must be [m, {n}]")
    if not (len(rows) == len(cols) == len(data)):
        raise InputValidationError(f"{name}: row, col and data must have equal length")
    if len(rows) and (rows.min() < 0 or rows.max() >= shape[0] or cols.min() < 0 or cols.max() >= n):
        raise InputValidationError(f"{name}: index out of range for shape {list(shape)}")
    return sparse.coo_matrix((data, (rows, cols)), shape=shape).tocsr()


def _names(vars_: list[VarSpec]) -> list[str]:
    names = [v.name for v in vars_]
    if len(set(names)) != len(names):
        raise InputValidationError("duplicate variable names")
    for n in names:
        if not n.isidentifier() or n.startswith("_"):
            raise InputValidationError(f"invalid variable name '{n}'")
    return names


class _ConstraintSet:
    """Compiled nonlinear constraints g(x) <= 0 / h(x) = 0 with Jacobians."""

    def __init__(self, texts: list[str], names: list[str]):
        self.texts, self.items = texts, []
        syms = [sp.Symbol(n, real=True) for n in names]
        for t in texts:
            g, kind = _parse_constraint(t, names)
            f = compile_numeric(g, names)
            jac = [compile_numeric(sp.diff(g, s), names) for s in syms]
            self.items.append((t, kind, f, jac))

    def values(self, x) -> list[tuple[str, str, float]]:
        return [(t, k, float(f(*x))) for t, k, f, _ in self.items]

    def violation(self, x) -> float:
        v = 0.0
        for _, k, val in self.values(x):
            v += max(val, 0.0) if k == "ineq" else abs(val)
        return v

    def report(self, x, tol=1e-6) -> list[dict[str, Any]]:
        out = []
        for t, k, val in self.values(x):
            viol = max(val, 0.0) if k == "ineq" else abs(val)
            out.append({"constraint": t, "type": k, "g_value": val, "violation": viol, "active": abs(val) <= 1e-6,
                        "satisfied": viol <= tol})
        return out

    def scipy(self) -> list[dict[str, Any]]:
        cons = []
        for _, k, f, jac in self.items:
            cons.append({"type": "ineq" if k == "ineq" else "eq",
                         "fun": (lambda x, f=f: -float(f(*x))) if k == "ineq" else (lambda x, f=f: float(f(*x))),
                         "jac": (lambda x, jac=jac, k=k: (-1 if k == "ineq" else 1) * np.array([float(j(*x)) for j in jac]))})
        return cons


# --------------------------------------------------------------------------- input models


class LPInputs(Inputs):
    variables: list[VarSpec] | None = Field(None, max_length=2000, description="expression form: variables")
    objective: str | None = Field(None, description="linear objective, e.g. '3*x + 5*y'")
    constraints: list[str] = Field([], max_length=2000, description="linear relations, e.g. '3*x + 2*y <= 18'")
    c: list[float] | None = Field(None, max_length=20000, description="matrix form: objective coefficients")
    A_ub: list[list[float]] | None = None
    b_ub: list[float] | None = None
    A_eq: list[list[float]] | None = None
    b_eq: list[float] | None = None
    A_ub_coo: dict[str, list[float]] | None = Field(None, description="matrix form, sparse alternative to A_ub: "
                                                    "{'row': [...], 'col': [...], 'data': [...], 'shape': [m, n]}")
    A_eq_coo: dict[str, list[float]] | None = Field(None, description="matrix form, sparse alternative to A_eq")
    objective_constant: float = Field(0.0, description="matrix form: constant added to c'x")
    bounds: list[tuple[float | None, float | None]] | None = Field(None, description="matrix form bounds (default x >= 0)")
    integrality: list[int] | None = Field(None, description="matrix form: 1 = integer variable")
    sense: Literal["minimize", "maximize"] = "minimize"
    time_limit_s: float = Field(60.0, gt=0, le=600)
    mip_rel_gap: float = Field(1e-6, ge=0, le=1)


class CPSATInputs(Inputs):
    variables: list[VarSpec] = Field(..., min_length=1, max_length=1000, description="integer variables with finite bounds")
    constraints: list[str] = Field([], max_length=2000, description="linear relations with integer coefficients")
    all_different: list[list[str]] = Field([], description="groups of variables that must take pairwise distinct values")
    objective: str | None = None
    sense: Literal["minimize", "maximize"] = "minimize"
    enumerate_solutions: bool = Field(False, description="without objective: enumerate feasible solutions")
    max_solutions: int = Field(100, ge=1, le=10_000)
    time_limit_s: float = Field(30.0, gt=0, le=600)


class ConvexInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=500)
    objective: str = Field(..., description="convex (minimize) / concave (maximize) expression from DCP atoms")
    constraints: list[str] = Field([], max_length=1000)
    sense: Literal["minimize", "maximize"] = "minimize"
    solver: Literal["auto", "CLARABEL", "SCS", "OSQP", "HIGHS"] = "auto"


class NLPInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=200)
    objective: str
    constraints: list[str] = Field([], max_length=200)
    sense: Literal["minimize", "maximize"] = "minimize"
    method: Literal["SLSQP", "trust-constr", "L-BFGS-B", "Nelder-Mead", "COBYLA"] = "SLSQP"
    n_starts: int = Field(1, ge=1, le=100, description="multi-start: extra random starts inside finite bounds")
    tol: float = Field(1e-9, gt=0)
    max_iter: int = Field(1000, ge=1, le=100_000)


class GlobalInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=50, description="finite bounds required")
    objective: str
    constraints: list[str] = Field([], max_length=50, description="differential_evolution only")
    sense: Literal["minimize", "maximize"] = "minimize"
    method: Literal["differential_evolution", "dual_annealing", "basinhopping"] = "differential_evolution"
    max_iter: int = Field(1000, ge=1, le=20_000)


class TSPInputs(Inputs):
    distance_matrix: list[list[float]] | None = Field(None, description="n x n, non-negative")
    coordinates: list[tuple[float, float]] | None = Field(None, description="planar points (Euclidean distances)")
    method: Literal["auto", "exact_dp", "ortools"] = "auto"
    time_limit_s: float = Field(5.0, gt=0, le=120)


class KnapsackInputs(Inputs):
    values: list[float] = Field(..., min_length=1, max_length=5000)
    weights: list[float] = Field(..., min_length=1, max_length=5000)
    capacity: float = Field(..., ge=0)
    method: Literal["auto", "dp", "milp"] = "auto"


class MOInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=50, description="finite bounds required")
    objectives: list[str] = Field(..., min_length=2, max_length=4, description="all minimized")
    constraints: list[str] = Field([], max_length=50)
    method: Literal["nsga2", "weighted_sum", "epsilon_constraint"] = "nsga2"
    population: int = Field(80, ge=8, le=1000)
    generations: int = Field(100, ge=1, le=2000)
    n_points: int = Field(21, ge=2, le=200, description="scalarization methods: number of weights / epsilon levels")
    reference_point: list[float] | None = Field(None, description="hypervolume reference (2 objectives)")


class BOInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=10, description="finite bounds required")
    objective: str = Field(..., description="black-box objective (minimized) given as an expression")
    sense: Literal["minimize", "maximize"] = "minimize"
    n_initial: int = Field(8, ge=2, le=100)
    n_iter: int = Field(25, ge=1, le=200)
    xi: float = Field(0.01, ge=0, description="exploration parameter of expected improvement")
    noise: float = Field(1e-6, gt=0, le=1.0, description="GP nugget (observation noise variance, normalized)")


class GAInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=100, description="finite bounds required")
    objective: str
    constraints: list[str] = Field([], max_length=100, description="handled by static penalty")
    sense: Literal["minimize", "maximize"] = "minimize"
    population: int = Field(60, ge=4, le=2000)
    generations: int = Field(150, ge=1, le=5000)
    crossover_rate: float = Field(0.9, ge=0, le=1)
    mutation_rate: float | None = Field(None, ge=0, le=1, description="default 1/n_vars")
    elitism: int = Field(2, ge=0, le=50)
    penalty: float = Field(1e6, gt=0)


class RobustLPInputs(Inputs):
    c: list[float] = Field(..., min_length=1, max_length=2000)
    A: list[list[float]] = Field(..., description="nominal A in A x <= b")
    b: list[float]
    A_deviation: list[list[float]] = Field(..., description="box half-widths: a_ij in [A_ij - D_ij, A_ij + D_ij]")
    bounds: list[tuple[float | None, float | None]] | None = None
    sense: Literal["minimize", "maximize"] = "minimize"
    n_monte_carlo: int = Field(2000, ge=0, le=100_000, description="uniform scenarios used to estimate feasibility")


class RandomVar(Spec):
    model_config = ConfigDict(extra="forbid")
    dist: Literal["normal", "uniform", "lognormal", "exponential", "triangular", "poisson"]
    params: dict[str, float] = Field(..., description="normal{mu,sigma} uniform{low,high} lognormal{mu,sigma} "
                                                      "exponential{scale} triangular{left,mode,right} poisson{lam}")


class SAAInputs(Inputs):
    variables: list[FreeVarSpec] = Field(..., min_length=1, max_length=20, description="finite bounds required")
    objective: str = Field(..., description="cost f(x, xi) in decision and random variables; E[f] is minimized")
    random_variables: dict[str, RandomVar] = Field(..., min_length=1, max_length=20)
    constraints: list[str] = Field([], max_length=50, description="deterministic constraints on decision variables")
    sense: Literal["minimize", "maximize"] = "minimize"
    n_samples: int = Field(2000, ge=10, le=50_000)
    n_evaluation: int = Field(20000, ge=100, le=500_000, description="independent out-of-sample scenarios")


class JobShopInputs(Inputs):
    jobs: list[list[tuple[int, float]]] = Field(..., min_length=1, max_length=200,
                                                description="per job an ordered list of [machine, duration]")
    time_limit_s: float = Field(20.0, gt=0, le=600)


class AssignmentInputs(Inputs):
    cost: list[list[float]] = Field(..., min_length=1, max_length=2000, description="agents x tasks cost matrix")
    maximize: bool = False


class FlowInputs(Inputs):
    edges: list[tuple[Any, Any, float] | tuple[Any, Any, float, float]] = Field(
        ..., min_length=1, max_length=100_000, description="[u, v, capacity] or [u, v, capacity, unit_cost]")
    problem: Literal["max_flow", "min_cost_flow", "max_flow_min_cost"] = "max_flow"
    source: Any = None
    sink: Any = None
    demands: dict[str, float] | None = Field(None, description="min_cost_flow: node -> demand (negative = supply)")


# --------------------------------------------------------------------------- helpers: cvxpy translation


def _to_cvxpy(expr: sp.Expr, vmap: dict[sp.Symbol, Any]):
    import cvxpy as cp

    def walk(e):
        if e.is_number:
            if not e.is_real:
                raise InputValidationError("complex constants are not allowed")
            return float(e)
        if isinstance(e, sp.Symbol):
            return vmap[e]
        if isinstance(e, sp.Add):
            terms = [walk(a) for a in e.args]
            s = terms[0]
            for t in terms[1:]:
                s = s + t
            return s
        if isinstance(e, sp.Mul):
            const = 1.0
            nonconst = []
            for a in e.args:
                if a.is_number:
                    const *= float(a)
                else:
                    nonconst.append(a)
            if len(nonconst) > 1:
                # allow f * g**-1 only when g is constant (already folded); otherwise reject
                raise InputValidationError(f"product of non-constant terms is not DCP-representable here: {e}")
            return const * walk(nonconst[0])
        if isinstance(e, sp.Pow):
            base, ex = e.args
            if ex.is_number and not base.is_number:
                p = float(ex)
                b = walk(base)
                if p == 2:
                    return cp.square(b)
                if p == 0.5:
                    return cp.sqrt(b)
                if p == 1:
                    return b
                if p == -1:
                    return cp.inv_pos(b)
                return cp.power(b, p)
            if base == sp.E:
                return cp.exp(walk(ex))
            raise InputValidationError(f"unsupported power: {e}")
        if isinstance(e, sp.exp):
            return cp.exp(walk(e.args[0]))
        if isinstance(e, sp.log):
            return cp.log(walk(e.args[0]))
        if isinstance(e, sp.Abs):
            return cp.abs(walk(e.args[0]))
        if isinstance(e, sp.Max):
            return cp.maximum(*[walk(a) for a in e.args])
        if isinstance(e, sp.Min):
            return cp.minimum(*[walk(a) for a in e.args])
        raise InputValidationError(f"atom not supported for convex modelling: {type(e).__name__} in {e}")

    return walk(expr)


# --------------------------------------------------------------------------- helpers: Pareto


def nondominated(F: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (minimization)."""
    n = len(F)
    mask = np.ones(n, bool)
    for i in range(n):
        if not mask[i]:
            continue
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dom.any():
            mask[i] = False
    return mask


def hypervolume_2d(F: np.ndarray, ref: np.ndarray) -> float:
    P = F[nondominated(F)]
    P = P[np.all(P < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in P:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)
            prev_y = y
    return float(hv)


def _fast_nd_sort(F: np.ndarray) -> list[np.ndarray]:
    len(F)
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dom = le & lt  # dom[i, j]: i dominates j
    n_dom = dom.sum(axis=0)
    fronts, current = [], np.where(n_dom == 0)[0]
    remaining = n_dom.copy()
    while len(current):
        fronts.append(current)
        remaining[current] = -1
        for i in current:
            remaining[dom[i]] -= 1
        current = np.where(remaining == 0)[0]
    return fronts


def _crowding(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        o = np.argsort(F[:, k])
        rng = F[o[-1], k] - F[o[0], k]
        d[o[0]] = d[o[-1]] = np.inf
        if rng > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / rng
    return d


def _sbx(p1, p2, lo, hi, rng, eta=15.0):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def _poly_mut(x, lo, hi, rate, rng, eta=20.0):
    x = x.copy()
    m = rng.random(x.shape) < rate
    if m.any():
        u = rng.random(x.shape)
        delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta + 1)))
        x = np.where(m, x + delta * (hi - lo), x)
    return np.clip(x, lo, hi)


# --------------------------------------------------------------------------- engine


def _cp_sat_limit(out: Out, st, time_limit_s: float, what: str) -> None:
    """Say plainly when CP-SAT stopped on its time limit: FEASIBLE is an unproven incumbent, UNKNOWN is no answer."""
    from ortools.sat.python import cp_model

    stopped = st in (cp_model.FEASIBLE, cp_model.UNKNOWN)
    out.outputs["stopped_by_time_limit"] = bool(stopped)
    out.outputs["time_limit_s"] = time_limit_s
    if st == cp_model.FEASIBLE:
        out.warnings.append(f"CP-SAT stopped at the {time_limit_s} s time limit with a feasible {what} that is not "
                            "proven optimal; the reported bound and gap show how far from optimal it may be.")
    elif st == cp_model.UNKNOWN:
        out.warnings.append(f"CP-SAT stopped at the {time_limit_s} s time limit without finding a {what} and without "
                            "proving that none exists: the problem is not shown to be infeasible; raise "
                            "time_limit_s.")


class OptimizationEngine(Engine):
    id = "optimization"
    number = 11
    name = "Optimization Engine"
    description = ("Mathematical optimization from declarative, safely parsed models: LP/MILP (HiGHS), constraint "
                   "programming (OR-Tools CP-SAT), convex programs (cvxpy, DCP-checked), nonlinear and global "
                   "optimization, combinatorial problems (TSP, knapsack, assignment, job-shop), multiobjective "
                   "Pareto analysis (NSGA-II, scalarizations, hypervolume), Bayesian optimization, genetic "
                   "algorithms, robust (box-uncertainty) LP, stochastic sample-average approximation and network flows.")
    subsystem = "decision-and-optimization"
    domains = ["operations-research", "engineering", "economics", "logistics", "energy", "finance", "science"]
    primary_packages = ["scipy", "ortools", "cvxpy", "networkx", "scikit-learn", "numpy"]
    optional_packages = ["pyomo", "pymoo", "optuna", "gurobipy"]
    data_modalities = ["equations", "matrices", "graphs", "tabular"]
    assumptions = ["Objective and constraints are deterministic functions of the decision variables unless stated "
                   "(stochastic/robust algorithms).",
                   "Variables default to lower bound 0 in LP/MILP/CP models; nonlinear models default to unbounded."]
    limitations = [
        "Expression form is bounded by the safe-expression size limit (2000 characters per expression); large LPs "
        "should use the matrix form.",
        "Nonlinear local solvers return local optima; global methods are heuristic and give no optimality certificate.",
        "Convex modelling accepts a whitelist of DCP atoms (affine, square/power, sqrt, abs, exp, log, max/min, inv_pos); "
        "products of variables are rejected.",
        "TSP above 13 cities uses OR-Tools guided local search (heuristic, no optimality proof).",
        "Robust LP covers box (interval) uncertainty only.",
    ]
    planned = ["Pyomo modelling adapter", "pymoo algorithm suite adapter (NSGA-III, MOEA/D)", "optuna adapter",
               "Bertsimas-Sim budgeted and ellipsoidal uncertainty sets", "chance-constrained programming",
               "two-stage stochastic programs with recourse in extensive form", "vehicle routing with time windows",
               "Gurobi backend"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("LP max 3x+5y s.t. x<=4, 2y<=12, 3x+2y<=18 -> 36 at (2,6); OR-Tools 3x3 job-shop makespan 11; "
                 "newsvendor SAA approaches the critical-fractile quantile; NSGA-II front of Schaffer N.1 on [0,2].")

    # ------------------------------------------------------------------ LP / MILP
    @algorithm("linear_program", inputs=LPInputs, capabilities=["linear_programming", "mixed_integer_programming"],
               backend="scipy.optimize.linprog / scipy.optimize.milp (HiGHS)", complexity="polynomial (LP); NP-hard (MILP)",
               assumptions=["Objective and constraints are linear", "Integer variables use branch-and-cut (HiGHS)"])
    def linear_program(self, p: LPInputs, ctx) -> Out:
        """Solve an LP or MILP from linear expressions or matrices; reports duals, slacks and MIP gap."""
        if p.objective is not None:
            if not p.variables:
                raise InputValidationError("expression form needs 'variables'")
            names = _names(p.variables)
            c, c0 = _linear_coeffs(parse_expression(p.objective, names), names, "objective")
            A_ub, b_ub, A_eq, b_eq, ub_txt, eq_txt = [], [], [], [], [], []
            for t in p.constraints:
                g, kind = _parse_constraint(t, names)
                a, k = _linear_coeffs(g, names, f"constraint '{t}'")
                (A_ub if kind == "ineq" else A_eq).append(a)
                (b_ub if kind == "ineq" else b_eq).append(-k)
                (ub_txt if kind == "ineq" else eq_txt).append(t)
            bounds = _bounds(p.variables)
            integ = np.array([1 if v.integer else 0 for v in p.variables])
        elif p.c is not None:
            c, c0 = as_array(p.c, "c", 1), float(p.objective_constant)
            n = len(c)
            names = [f"x{i}" for i in range(n)]
            if (p.A_ub and p.A_ub_coo) or (p.A_eq and p.A_eq_coo):
                raise InputValidationError("give each constraint matrix either dense or as COO, not both")
            A_ub = (_coo(p.A_ub_coo, n, "A_ub_coo") if p.A_ub_coo else
                    as_array(p.A_ub, "A_ub", 2) if p.A_ub else np.zeros((0, n)))
            b_ub = as_array(p.b_ub, "b_ub", 1) if p.b_ub else np.zeros(0)
            A_eq = (_coo(p.A_eq_coo, n, "A_eq_coo") if p.A_eq_coo else
                    as_array(p.A_eq, "A_eq", 2) if p.A_eq else np.zeros((0, n)))
            b_eq = as_array(p.b_eq, "b_eq", 1) if p.b_eq else np.zeros(0)
            ub_txt = [f"row {i} (ub)" for i in range(len(b_ub))]
            eq_txt = [f"row {i} (eq)" for i in range(len(b_eq))]
            bounds = p.bounds or [(0.0, None)] * n
            if len(bounds) != n:
                raise InputValidationError("bounds length must equal len(c)")
            integ = np.array(p.integrality or [0] * n)
            if len(integ) != n:
                raise InputValidationError("integrality length must equal len(c)")
        else:
            raise InputValidationError("give either an 'objective' expression with 'variables', or matrix form 'c'")
        n = len(c)
        if n == 0:
            raise InputValidationError("the objective has no variables")
        if not sparse.issparse(A_ub):
            A_ub = np.asarray(A_ub, float).reshape(-1, n)
        if not sparse.issparse(A_eq):
            A_eq = np.asarray(A_eq, float).reshape(-1, n)
        b_ub, b_eq = np.asarray(b_ub, float), np.asarray(b_eq, float)
        if A_ub.shape[0] != len(b_ub) or A_eq.shape[0] != len(b_eq):
            raise InputValidationError("constraint matrix rows must match right-hand-side length")
        sign = -1.0 if p.sense == "maximize" else 1.0
        cs = sign * c
        is_mip = bool(np.any(integ))
        out_extra: dict[str, Any] = {}
        if not is_mip:
            res = optimize.linprog(cs, A_ub=A_ub if len(b_ub) else None, b_ub=b_ub if len(b_ub) else None,
                                   A_eq=A_eq if len(b_eq) else None, b_eq=b_eq if len(b_eq) else None,
                                   bounds=bounds, method="highs", options={"time_limit": p.time_limit_s})
            status = {0: "optimal", 1: "iteration_or_time_limit", 2: "infeasible", 3: "unbounded", 4: "numerical_difficulties"}.get(res.status, str(res.status))
            if res.status == 1:  # HiGHS says which limit in the message
                status = "time_limit" if "time limit" in str(res.message).lower() else "iteration_limit"
            x = res.x
            if res.status == 0:
                out_extra["duals_ub"] = (sign * res.ineqlin.marginals).tolist() if len(b_ub) else []
                out_extra["duals_eq"] = (sign * res.eqlin.marginals).tolist() if len(b_eq) else []
                out_extra["reduced_costs"] = (sign * np.asarray(res.lower.marginals)).tolist()
                out_extra["dual_interpretation"] = ("Shadow price: change of the optimal objective per unit increase "
                                                    "of each constraint right-hand side.")
            gap = 0.0 if res.status == 0 else None
        else:
            cons = []
            if len(b_ub):
                cons.append(optimize.LinearConstraint(A_ub, -np.inf, b_ub))
            if len(b_eq):
                cons.append(optimize.LinearConstraint(A_eq, b_eq, b_eq))
            lb = np.array([-np.inf if b[0] is None else b[0] for b in bounds])
            ub = np.array([np.inf if b[1] is None else b[1] for b in bounds])
            res = optimize.milp(cs, integrality=integ, bounds=optimize.Bounds(lb, ub), constraints=cons,
                                options={"time_limit": p.time_limit_s, "mip_rel_gap": p.mip_rel_gap})
            status = {0: "optimal", 1: "time_or_node_limit", 2: "infeasible", 3: "unbounded", 4: "other"}.get(res.status, str(res.status))
            x = res.x
            gap = getattr(res, "mip_gap", None)
            out_extra["mip_dual_bound"] = None if getattr(res, "mip_dual_bound", None) is None else sign * res.mip_dual_bound
            out_extra["mip_node_count"] = getattr(res, "mip_node_count", None)
        feasible = x is not None
        out: dict[str, Any] = {"status": status, "solver_message": str(res.message), "problem_type": "MILP" if is_mip else "LP",
                               "sense": p.sense, "optimality_gap": gap, **out_extra}
        o = Out(out)
        if feasible:
            x = np.asarray(x, float)
            obj = float(c @ x + c0)
            viol_ub = np.maximum(A_ub @ x - b_ub, 0) if len(b_ub) else np.zeros(0)
            viol_eq = np.abs(A_eq @ x - b_eq) if len(b_eq) else np.zeros(0)
            lbv = np.array([0 if b[0] is None else max(b[0] - xi, 0) for b, xi in zip(bounds, x, strict=False)])
            ubv = np.array([0 if b[1] is None else max(xi - b[1], 0) for b, xi in zip(bounds, x, strict=False)])
            maxv = float(max(np.max(viol_ub, initial=0), np.max(viol_eq, initial=0), lbv.max(initial=0), ubv.max(initial=0)))
            int_viol = float(np.max(np.abs(x[integ == 1] - np.round(x[integ == 1])), initial=0))
            o.outputs.update({"objective": obj, "solution": dict(zip(names, x.tolist(), strict=False)),
                              "slack_ub": (b_ub - A_ub @ x).tolist() if len(b_ub) else [],
                              "constraint_labels_ub": ub_txt, "constraint_labels_eq": eq_txt,
                              "max_constraint_violation": maxv, "max_integrality_violation": int_viol,
                              "feasible": maxv <= 1e-6 and int_viol <= 1e-6})
            o.check("feasible", maxv <= 1e-6, maxv)
            o.check("integrality", int_viol <= 1e-6, int_viol)
            if is_mip and gap is not None:
                o.check("mip_gap_within_tolerance", gap <= max(p.mip_rel_gap, 1e-4), gap, severity="warning")
            o.visualizations.append(viz.bar("Optimal decision variables", names[:200], x[:200].tolist()))
        else:
            o.outputs.update({"objective": None, "solution": None, "feasible": False})
        if status in ("time_limit", "iteration_limit", "time_or_node_limit"):
            what = {"time_limit": f"the {p.time_limit_s} s time limit", "iteration_limit": "the iteration limit",
                    "time_or_node_limit": f"the {p.time_limit_s} s time limit or the node limit"}[status]
            o.warnings.append(f"The solver stopped at {what}: " + (
                "no solution was returned, so there is no objective value." if not feasible else
                "the returned point is not certified optimal" + (
                    f" (relative gap {gap:.3g})." if gap is not None else "; an LP stopped early has no gap bound.")))
        o.check("solved_to_optimality", status == "optimal", status, severity="warning")
        return o

    # ------------------------------------------------------------------ CP-SAT
    @algorithm("constraint_programming", inputs=CPSATInputs,
               capabilities=["constraint_programming", "integer_programming", "constraint_satisfaction"],
               backend="ortools.sat CP-SAT", requires=["ortools"], complexity="NP-hard in general",
               assumptions=["All variables are integers with finite bounds", "Constraint coefficients are integers"])
    def constraint_programming(self, p: CPSATInputs, ctx) -> Out:
        """Integer constraint programming with linear constraints and all-different, optimize or enumerate."""
        from ortools.sat.python import cp_model

        names = _names(p.variables)
        m = cp_model.CpModel()
        xs = {}
        for v in p.variables:
            if v.lower is None or v.upper is None:
                raise InputValidationError(f"variable '{v.name}' needs finite integer bounds")
            xs[v.name] = m.NewIntVar(int(np.ceil(v.lower)), int(np.floor(v.upper)), v.name)

        def lin(expr_coeffs: np.ndarray, const: float, what: str):
            if not np.allclose(expr_coeffs, np.round(expr_coeffs)) or abs(const - round(const)) > 1e-12:
                raise InputValidationError(f"{what}: CP-SAT needs integer coefficients")
            return sum(int(round(a)) * xs[n] for a, n in zip(expr_coeffs, names, strict=False) if round(a) != 0) + int(round(const))

        for t in p.constraints:
            g, kind = _parse_constraint(t, names)
            a, k = _linear_coeffs(g, names, f"constraint '{t}'")
            e = lin(a, k, t)
            m.Add(e <= 0) if kind == "ineq" else m.Add(e == 0)
        for grp in p.all_different:
            bad = [g for g in grp if g not in xs]
            if bad:
                raise InputValidationError(f"all_different references unknown variables {bad}")
            m.AddAllDifferent([xs[g] for g in grp])
        if p.objective:
            a, k = _linear_coeffs(parse_expression(p.objective, names), names, "objective")
            e = lin(a, k, "objective")
            m.Minimize(e) if p.sense == "minimize" else m.Maximize(e)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = p.time_limit_s
        solver.parameters.random_seed = int(ctx.seed or 0)
        solver.parameters.num_workers = 1 if p.enumerate_solutions else 4
        solutions: list[dict[str, int]] = []
        if p.enumerate_solutions and not p.objective:
            class CB(cp_model.CpSolverSolutionCallback):
                def __init__(self):
                    super().__init__()

                def on_solution_callback(self):
                    solutions.append({n: int(self.Value(xs[n])) for n in names})
                    if len(solutions) >= p.max_solutions:
                        self.StopSearch()

            solver.parameters.enumerate_all_solutions = True
            st = solver.Solve(m, CB())
        else:
            st = solver.Solve(m)
        status = solver.StatusName(st).lower()
        out = Out({"status": status, "wall_time_s": solver.WallTime(), "n_branches": solver.NumBranches(),
                   "n_conflicts": solver.NumConflicts()})
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            sol = solutions[0] if solutions else {n: int(solver.Value(xs[n])) for n in names}
            out.outputs["solution"] = sol
            if p.objective:
                obj, bound = solver.ObjectiveValue(), solver.BestObjectiveBound()
                out.outputs.update({"objective": obj, "best_bound": bound,
                                    "optimality_gap": abs(obj - bound) / max(1.0, abs(obj))})
            if p.enumerate_solutions and not p.objective:
                out.outputs["solutions"] = solutions
                out.outputs["n_solutions"] = len(solutions)
                out.outputs["enumeration_complete"] = status == "optimal" and len(solutions) < p.max_solutions
            # verify independently
            viols = []
            for t in p.constraints:
                g, kind = _parse_constraint(t, names)
                val = float(g.subs({sp.Symbol(n, real=True): sol[n] for n in names}))
                viols.append(max(val, 0) if kind == "ineq" else abs(val))
            out.outputs["max_constraint_violation"] = max(viols, default=0.0)
            out.check("feasible", max(viols, default=0.0) == 0, viols)
        else:
            out.outputs["solution"] = None
        out.check("solved", st in (cp_model.OPTIMAL, cp_model.FEASIBLE), status, severity="warning")
        _cp_sat_limit(out, st, p.time_limit_s, "solution")
        return out

    # ------------------------------------------------------------------ convex (cvxpy)
    @algorithm("convex_program", inputs=ConvexInputs, capabilities=["convex_optimization", "quadratic_programming"],
               backend="cvxpy (Clarabel/SCS/OSQP/HiGHS)", requires=["cvxpy"], complexity="polynomial (interior point)",
               assumptions=["Model follows disciplined convex programming (DCP) rules; non-DCP models are rejected"])
    def convex_program(self, p: ConvexInputs, ctx) -> Out:
        """Convex optimization by translating safe expressions into cvxpy atoms (DCP verified)."""
        import cvxpy as cp

        names = _names(p.variables)
        vmap = {sp.Symbol(n, real=True): cp.Variable(name=n) for n in names}
        obj_expr = _to_cvxpy(parse_expression(p.objective, names), vmap)
        cons, labels = [], []
        for v in p.variables:
            x = vmap[sp.Symbol(v.name, real=True)]
            if v.lower is not None:
                cons.append(x >= v.lower)
                labels.append(f"{v.name} >= {v.lower}")
            if v.upper is not None:
                cons.append(x <= v.upper)
                labels.append(f"{v.name} <= {v.upper}")
        user_cons = []
        for t in p.constraints:
            rel = parse_expression(_norm_relation(t), allowed_symbols=names, allow_relational=True)
            if not isinstance(rel, sp.core.relational.Relational) or isinstance(rel, sp.Ne):
                raise InputValidationError(f"constraint '{t}' is not a supported relation")
            lhs, rhs = _to_cvxpy(rel.lhs, vmap), _to_cvxpy(rel.rhs, vmap)
            if isinstance(rel, (sp.Le, sp.Lt)):
                c = lhs <= rhs
            elif isinstance(rel, (sp.Ge, sp.Gt)):
                c = lhs >= rhs
            else:
                c = lhs == rhs
            cons.append(c)
            user_cons.append((t, c))
            labels.append(t)
        objective = cp.Minimize(obj_expr) if p.sense == "minimize" else cp.Maximize(obj_expr)
        prob = cp.Problem(objective, cons)
        if not prob.is_dcp():
            bad = [t for t, c in user_cons if not c.is_dcp()]
            raise InputValidationError(f"problem is not DCP (not provably convex). Objective DCP: "
                                       f"{objective.is_dcp()}; non-DCP constraints: {bad}")
        kw = {} if p.solver == "auto" else {"solver": p.solver}
        prob.solve(**kw)
        status = prob.status
        out = Out({"status": status, "objective": None if prob.value is None else float(prob.value),
                   "solver": prob.solver_stats.solver_name if prob.solver_stats else None,
                   "is_dcp": True, "curvature_objective": obj_expr.curvature})
        if status in ("optimal", "optimal_inaccurate"):
            sol = {n: float(vmap[sp.Symbol(n, real=True)].value) for n in names}
            out.outputs["solution"] = sol
            out.outputs["duals"] = {t: (None if c.dual_value is None else float(np.asarray(c.dual_value).ravel()[0]))
                                    for t, c in user_cons}
            viol = [float(np.max(np.atleast_1d(c.violation()))) for _, c in user_cons]
            out.outputs["constraint_violations"] = dict(zip([t for t, _ in user_cons], viol, strict=False))
            out.outputs["max_constraint_violation"] = max(viol, default=0.0)
            out.check("feasible", max(viol, default=0.0) < 1e-6, viol)
            out.outputs["optimality_note"] = "Convex problem: a solver-certified optimum is a global optimum."
        out.check("solved", status == "optimal", status, severity="warning")
        return out

    # ------------------------------------------------------------------ nonlinear
    @algorithm("nonlinear_minimize", deterministic=False, inputs=NLPInputs, capabilities=["nonlinear_optimization", "constrained_optimization"],
               backend="scipy.optimize.minimize (SLSQP / trust-constr / L-BFGS-B / Nelder-Mead / COBYLA)",
               complexity="O(iterations * (n^2 + m n))",
               assumptions=["Objective/constraints are differentiable for gradient methods (exact sympy gradients)",
                            "Result is a local optimum"])
    def nonlinear_minimize(self, p: NLPInputs, ctx) -> Out:
        """Local nonlinear programming with exact symbolic gradients and optional multi-start."""
        names = _names(p.variables)
        f, g, _ = _compile_scalar(p.objective, names)
        sgn = -1.0 if p.sense == "maximize" else 1.0
        cs = _ConstraintSet(p.constraints, names)
        if cs.items and p.method in ("L-BFGS-B", "Nelder-Mead"):
            raise InputValidationError(f"{p.method} does not support general constraints; use SLSQP, trust-constr or COBYLA")
        bounds = _bounds(p.variables)
        x0 = np.array([v.initial if v.initial is not None else
                       (0.5 * (v.lower + v.upper) if v.lower is not None and v.upper is not None else
                        (v.lower if v.lower is not None else (v.upper if v.upper is not None else 0.0)))
                       for v in p.variables], float)
        starts = [x0]
        rng = ctx.rng()
        if p.n_starts > 1:
            fb = np.array([[-10 if v.lower is None else v.lower, 10 if v.upper is None else v.upper] for v in p.variables])
            starts += [rng.uniform(fb[:, 0], fb[:, 1]) for _ in range(p.n_starts - 1)]
        results = []
        for i, s in enumerate(starts):
            ctx.check_cancelled()
            ctx.progress(i / len(starts), "multi-start")
            kw: dict[str, Any] = {"method": p.method, "tol": p.tol, "options": {"maxiter": p.max_iter}}
            if p.method in ("SLSQP", "trust-constr", "L-BFGS-B"):
                kw["jac"] = lambda x: sgn * g(x)
            kw["bounds"] = bounds if any(b != (None, None) for b in bounds) else None
            if cs.items:
                kw["constraints"] = cs.scipy()
            r = optimize.minimize(lambda x: sgn * f(x), s, **kw)
            results.append(r)
        feas = [r for r in results if cs.violation(r.x) <= 1e-6]
        best = min(feas or results, key=lambda r: r.fun)
        x = best.x
        report = cs.report(x)
        grad = g(x)
        out = Out({"solution": dict(zip(names, x.tolist(), strict=False)), "objective": f(x), "success": bool(best.success),
                   "message": str(best.message), "n_iterations": int(getattr(best, "nit", 0) or 0),
                   "n_function_evaluations": int(best.nfev), "constraints": report,
                   "max_constraint_violation": cs.violation(x), "gradient": grad.tolist(),
                   "gradient_norm": float(np.linalg.norm(grad)),
                   "multi_start_objectives": [float(sgn * r.fun) for r in results], "n_starts": len(starts)})
        out.check("converged", best.success, str(best.message), severity="warning")
        out.check("feasible", cs.violation(x) <= 1e-6, cs.violation(x))
        out.warnings.append("Gradient-based solvers return a local optimum; use multi-start or global_optimize for "
                            "non-convex problems.")
        return out

    # ------------------------------------------------------------------ global
    @algorithm("global_optimize", inputs=GlobalInputs, capabilities=["global_optimization", "metaheuristics"],
               backend="scipy.optimize.differential_evolution / dual_annealing / basinhopping",
               deterministic=False, complexity="O(max_iter * population)",
               assumptions=["Finite box bounds", "Stochastic search: no global-optimality certificate"])
    def global_optimize(self, p: GlobalInputs, ctx) -> Out:
        """Stochastic global optimization (seeded) inside a box."""
        names = _names(p.variables)
        f, _, _ = _compile_scalar(p.objective, names, with_grad=False)
        sgn = -1.0 if p.sense == "maximize" else 1.0
        b = _finite_bounds(p.variables)
        seed = int(ctx.rng().integers(2**31 - 1))
        cs = _ConstraintSet(p.constraints, names)
        if cs.items and p.method != "differential_evolution":
            raise InputValidationError("constraints are supported only with method='differential_evolution'")
        fun = lambda x: sgn * f(x)  # noqa: E731
        if p.method == "differential_evolution":
            nlc = []
            for _, k, gf, _j in cs.items:
                nlc.append(optimize.NonlinearConstraint(lambda x, gf=gf: float(gf(*x)), -np.inf if k == "ineq" else 0.0, 0.0))
            r = optimize.differential_evolution(fun, b, maxiter=p.max_iter, rng=seed, constraints=nlc or (), tol=1e-10,
                                                polish=True)
        elif p.method == "dual_annealing":
            r = optimize.dual_annealing(fun, b, maxiter=p.max_iter, rng=seed)
        else:
            x0 = b.mean(axis=1)
            r = optimize.basinhopping(fun, x0, niter=min(p.max_iter, 500), rng=seed,
                                      minimizer_kwargs={"method": "L-BFGS-B", "bounds": b})
            r.success = bool(r.lowest_optimization_result.success)
        x = np.clip(r.x, b[:, 0], b[:, 1])
        out = Out({"solution": dict(zip(names, x.tolist(), strict=False)), "objective": f(x), "method": p.method,
                   "n_function_evaluations": int(r.nfev), "message": str(r.message) if hasattr(r, "message") else "",
                   "max_constraint_violation": cs.violation(x), "constraints": cs.report(x)})
        out.check("feasible", cs.violation(x) <= 1e-6, cs.violation(x))
        out.warnings.append("Stochastic global search: the result is the best point found, not a certified global optimum.")
        return out

    # ------------------------------------------------------------------ TSP
    @algorithm("tsp", inputs=TSPInputs, capabilities=["combinatorial_optimization", "routing"],
               backend="Held-Karp dynamic programming (exact, n<=13) / OR-Tools routing (guided local search)",
               complexity="O(n^2 2^n) exact; heuristic otherwise")
    def tsp(self, p: TSPInputs, ctx) -> Out:
        """Travelling salesman tour (closed tour starting at node 0)."""
        if p.distance_matrix is not None:
            D = as_array(p.distance_matrix, "distance_matrix", 2)
        elif p.coordinates is not None:
            P = as_array(p.coordinates, "coordinates", 2)
            D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        else:
            raise InputValidationError("provide distance_matrix or coordinates")
        n = D.shape[0]
        if D.shape != (n, n) or n < 2 or n > 2000 or np.any(D < 0):
            raise InputValidationError("distance matrix must be square, non-negative, 2 <= n <= 2000")
        method = p.method if p.method != "auto" else ("exact_dp" if n <= 13 else "ortools")
        if method == "exact_dp":
            if n > 16:
                raise InputValidationError("exact_dp limited to n <= 16")
            full = 1 << n
            C = np.full((full, n), np.inf)
            par = np.full((full, n), -1, dtype=int)
            C[1, 0] = 0.0
            for S in range(1, full):
                if not S & 1:
                    continue
                if S % 4096 == 0:
                    ctx.check_cancelled()
                for j in range(n):
                    if C[S, j] == np.inf or not (S >> j) & 1:
                        continue
                    for k in range(1, n):
                        if (S >> k) & 1:
                            continue
                        T = S | (1 << k)
                        v = C[S, j] + D[j, k]
                        if v < C[T, k]:
                            C[T, k], par[T, k] = v, j
            last = full - 1
            tot = C[last] + D[:, 0]
            j = int(np.argmin(tot[1:]) + 1) if n > 1 else 0
            length = float(tot[j])
            tour, S = [], last
            while j != -1:
                tour.append(j)
                pj = par[S, j]
                S &= ~(1 << j)
                j = pj
            tour = tour[::-1]
            optimal = True
        else:
            from ortools.constraint_solver import pywrapcp, routing_enums_pb2

            scale = 1000.0 / max(D.max(), 1e-12) * 1000
            Di = np.round(D * scale).astype(np.int64)
            mgr = pywrapcp.RoutingIndexManager(n, 1, 0)
            routing = pywrapcp.RoutingModel(mgr)
            cb = routing.RegisterTransitCallback(lambda i, j: int(Di[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
            routing.SetArcCostEvaluatorOfAllVehicles(cb)
            prm = pywrapcp.DefaultRoutingSearchParameters()
            prm.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
            prm.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
            prm.time_limit.FromMilliseconds(int(p.time_limit_s * 1000))
            sol = routing.SolveWithParameters(prm)
            if sol is None:
                raise InputValidationError("OR-Tools found no tour")
            idx, tour = routing.Start(0), []
            while not routing.IsEnd(idx):
                tour.append(mgr.IndexToNode(idx))
                idx = sol.Value(routing.NextVar(idx))
            length = float(sum(D[tour[i], tour[(i + 1) % n]] for i in range(n)))
            optimal = False
        out = Out({"tour": tour + [tour[0]], "length": length, "method": method, "proven_optimal": optimal, "n": n})
        out.check("visits_all_once", sorted(tour) == list(range(n)), None)
        if not optimal:
            out.warnings.append("Heuristic tour (guided local search): no optimality proof.")
        if p.coordinates is not None:
            P = np.asarray(p.coordinates, float)
            t = tour + [tour[0]]
            out.visualizations.append(viz.line("TSP tour", P[t, 0], {"tour": P[t, 1]}, "x", "y", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ knapsack
    @algorithm("knapsack", inputs=KnapsackInputs, capabilities=["combinatorial_optimization", "knapsack"],
               backend="exact dynamic programming (integer weights) / scipy.optimize.milp",
               complexity="O(n * capacity) DP; MILP otherwise")
    def knapsack(self, p: KnapsackInputs, ctx) -> Out:
        """0/1 knapsack solved exactly."""
        v, w = as_array(p.values, "values", 1), as_array(p.weights, "weights", 1)
        if len(v) != len(w) or np.any(w < 0):
            raise InputValidationError("values and weights must have equal length; weights >= 0")
        n = len(v)
        int_w = np.allclose(w, np.round(w)) and abs(p.capacity - round(p.capacity)) < 1e-9
        cap = int(round(p.capacity)) if int_w else None
        method = p.method
        if method == "auto":
            method = "dp" if int_w and n * (cap + 1) <= 2e7 else "milp"
        if method == "dp":
            if not int_w or n * (cap + 1) > 5e7:
                raise InputValidationError("dp needs integer weights/capacity and n*capacity <= 5e7")
            wi = np.round(w).astype(int)
            best = np.zeros(cap + 1)
            keep = np.zeros((n, cap + 1), bool)
            for i in range(n):
                if wi[i] <= cap:
                    cand = np.full(cap + 1, -np.inf)
                    cand[wi[i]:] = best[: cap + 1 - wi[i]] + v[i]
                    take = cand > best
                    keep[i] = take
                    best = np.where(take, cand, best)
            sel, c = [], cap
            for i in range(n - 1, -1, -1):
                if keep[i, c]:
                    sel.append(i)
                    c -= wi[i]
            sel = sorted(sel)
            gap = 0.0
        else:
            res = optimize.milp(-v, integrality=np.ones(n), bounds=optimize.Bounds(0, 1),
                                constraints=[optimize.LinearConstraint(w[None, :], -np.inf, p.capacity)])
            if res.x is None:
                raise InputValidationError(f"MILP failed: {res.message}")
            sel = [i for i in range(n) if res.x[i] > 0.5]
            gap = getattr(res, "mip_gap", None)
        tv, tw = float(v[sel].sum()) if sel else 0.0, float(w[sel].sum()) if sel else 0.0
        out = Out({"selected": sel, "total_value": tv, "total_weight": tw, "capacity": p.capacity, "method": method,
                   "optimality_gap": gap, "status": "optimal"})
        out.check("capacity_respected", tw <= p.capacity + 1e-9, tw)
        return out

    # ------------------------------------------------------------------ multiobjective
    @algorithm("multiobjective", deterministic=False, inputs=MOInputs, capabilities=["multiobjective_optimization", "pareto_analysis"],
               backend="NSGA-II (numpy) / weighted-sum & epsilon-constraint (scipy SLSQP)",
               complexity="O(G * M * N^2) for NSGA-II",
               assumptions=["All objectives are minimized", "Weighted sum only finds supported (convex-hull) Pareto points"])
    def multiobjective(self, p: MOInputs, ctx) -> Out:
        """Approximate the Pareto front; non-dominated filtering and 2-D hypervolume."""
        names = _names(p.variables)
        fs = [_compile_scalar(o, names) for o in p.objectives]
        b = _finite_bounds(p.variables)
        lo, hi = b[:, 0], b[:, 1]
        cs = _ConstraintSet(p.constraints, names)
        m = len(fs)

        def F(x):
            return np.array([fi[0](x) for fi in fs])

        rng = ctx.rng()
        if p.method == "nsga2":
            N = p.population + (p.population % 2)
            X = rng.uniform(lo, hi, size=(N, len(names)))
            FX = np.array([F(x) for x in X])
            CV = np.array([cs.violation(x) for x in X])
            rate = 1.0 / len(names)

            def rank_and_crowd(FX, CV):
                rank = np.empty(len(FX), int)
                crowd = np.zeros(len(FX))
                feas = np.where(CV <= 1e-9)[0]
                infe = np.where(CV > 1e-9)[0]
                r0 = 0
                if len(feas):
                    for k, fr in enumerate(_fast_nd_sort(FX[feas])):
                        rank[feas[fr]] = k
                        crowd[feas[fr]] = _crowding(FX[feas[fr]])
                        r0 = k + 1
                order = infe[np.argsort(CV[infe])]
                for j, i in enumerate(order):
                    rank[i] = r0 + j
                return rank, crowd

            rank, crowd = rank_and_crowd(FX, CV)
            for gen in range(p.generations):
                if gen % 10 == 0:
                    ctx.check_cancelled()
                    ctx.progress(gen / p.generations, "NSGA-II")
                a, bb = rng.integers(0, N, N), rng.integers(0, N, N)
                better = (rank[a] < rank[bb]) | ((rank[a] == rank[bb]) & (crowd[a] > crowd[bb]))
                parents = np.where(better, a, bb)
                kids = []
                for i in range(0, N, 2):
                    p1, p2 = X[parents[i]], X[parents[i + 1]]
                    c1, c2 = _sbx(p1, p2, lo, hi, rng) if rng.random() < 0.9 else (p1.copy(), p2.copy())
                    kids += [_poly_mut(c1, lo, hi, rate, rng), _poly_mut(c2, lo, hi, rate, rng)]
                K = np.array(kids)
                FK = np.array([F(x) for x in K])
                CK = np.array([cs.violation(x) for x in K])
                XA, FA, CA = np.vstack([X, K]), np.vstack([FX, FK]), np.concatenate([CV, CK])
                ra, ca = rank_and_crowd(FA, CA)
                order = np.lexsort((-ca, ra))[:N]
                X, FX, CV = XA[order], FA[order], CA[order]
                rank, crowd = rank_and_crowd(FX, CV)
            sel = (CV <= 1e-9)
            Xp, Fp = X[sel], FX[sel]
        else:
            pts_x, pts_f = [], []
            x0 = (lo + hi) / 2
            if p.method == "weighted_sum":
                ws = [np.array([t, 1 - t]) for t in np.linspace(0, 1, p.n_points)] if m == 2 else \
                    [w / w.sum() for w in rng.dirichlet(np.ones(m), p.n_points)]
                # normalise objective scales using single-objective optima
                for w in ws:
                    r = optimize.minimize(lambda x, w=w: float(w @ F(x)), x0, method="SLSQP", bounds=b,
                                          jac=lambda x, w=w: sum(wi * fi[1](x) for wi, fi in zip(w, fs, strict=False)),
                                          constraints=cs.scipy())
                    pts_x.append(r.x)
                    pts_f.append(F(r.x))
            else:
                ideal = [optimize.minimize(fi[0], x0, jac=fi[1], method="SLSQP", bounds=b, constraints=cs.scipy()) for fi in fs]
                f2_vals = [F(r.x)[1] for r in ideal]
                eps_levels = np.linspace(min(f2_vals), max(f2_vals), p.n_points)
                for eps in eps_levels:
                    cons = cs.scipy() + [{"type": "ineq", "fun": lambda x, e=eps: e - fs[1][0](x),
                                          "jac": lambda x: -fs[1][1](x)}]
                    r = optimize.minimize(fs[0][0], x0, jac=fs[0][1], method="SLSQP", bounds=b, constraints=cons)
                    if r.success:
                        pts_x.append(r.x)
                        pts_f.append(F(r.x))
            Xp, Fp = np.array(pts_x), np.array(pts_f)
            ok = np.array([cs.violation(x) <= 1e-6 for x in Xp]) if len(Xp) else np.zeros(0, bool)
            Xp, Fp = Xp[ok], Fp[ok]
        if len(Fp) == 0:
            raise InputValidationError("no feasible points found")
        nd = nondominated(Fp)
        Xp, Fp = Xp[nd], Fp[nd]
        _, uniq = np.unique(np.round(Fp, 10), axis=0, return_index=True)
        Xp, Fp = Xp[np.sort(uniq)], Fp[np.sort(uniq)]
        order = np.argsort(Fp[:, 0])
        Xp, Fp = Xp[order], Fp[order]
        out = Out({"method": p.method, "n_pareto_points": len(Fp),
                   "pareto_front": Fp.tolist(), "pareto_set": [dict(zip(names, x.tolist(), strict=False)) for x in Xp],
                   "ideal_point": Fp.min(axis=0).tolist(), "nadir_estimate": Fp.max(axis=0).tolist()})
        if m == 2:
            ref = np.array(p.reference_point) if p.reference_point else Fp.max(axis=0) + 0.1 * (np.ptp(Fp, axis=0) + 1e-12)
            out.outputs["hypervolume"] = hypervolume_2d(Fp, ref)
            out.outputs["hypervolume_reference"] = ref.tolist()
            out.visualizations.append(viz.scatter("Pareto front", Fp[:, 0], Fp[:, 1], "Pareto", "f1", "f2"))
        out.check("all_nondominated", bool(nondominated(Fp).all()), None)
        out.outputs["tradeoff_note"] = ("Points on the front are mutually non-dominated: improving one objective "
                                        "requires worsening another. The choice among them is a value judgement.")
        return out

    # ------------------------------------------------------------------ Bayesian optimization
    @algorithm("bayesian_optimization", deterministic=False, inputs=BOInputs, capabilities=["bayesian_optimization", "surrogate_optimization"],
               backend="sklearn GaussianProcessRegressor (Matern 5/2) + expected improvement", requires=["sklearn"],
               complexity="O(n_iter * n_eval^3)",
               assumptions=["Objective is a smooth black box well modelled by a stationary GP",
                            "Evaluation budget is the limiting resource"])
    def bayesian_optimization(self, p: BOInputs, ctx) -> Out:
        """GP-based Bayesian optimization with expected improvement (seeded, bounded evaluations)."""
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern

        names = _names(p.variables)
        f, _, _ = _compile_scalar(p.objective, names, with_grad=False)
        sgn = -1.0 if p.sense == "maximize" else 1.0
        b = _finite_bounds(p.variables)
        lo, hi = b[:, 0], b[:, 1]
        d = len(names)
        rng = ctx.rng()
        # Latin hypercube initial design
        U = (np.array([rng.permutation(p.n_initial) for _ in range(d)]).T + rng.random((p.n_initial, d))) / p.n_initial
        X = lo + U * (hi - lo)
        y = np.array([sgn * f(x) for x in X])
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-3, 1e2), nu=2.5)
        trace = [float(y.min())]
        ei_trace = []
        for it in range(p.n_iter):
            ctx.check_cancelled()
            ctx.progress(it / p.n_iter, "Bayesian optimization")
            Z = (X - lo) / (hi - lo)
            mu_y, sd_y = y.mean(), y.std() or 1.0
            gp = GaussianProcessRegressor(kernel, alpha=p.noise, normalize_y=False, n_restarts_optimizer=2,
                                          random_state=int(rng.integers(2**31 - 1)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp.fit(Z, (y - mu_y) / sd_y)
            best = (y.min() - mu_y) / sd_y

            def neg_ei(z, gp=gp, best=best):
                z = np.atleast_2d(z)
                m_, s_ = gp.predict(z, return_std=True)
                s_ = np.maximum(s_, 1e-12)
                imp = best - m_ - p.xi
                zz = imp / s_
                return -(imp * stats.norm.cdf(zz) + s_ * stats.norm.pdf(zz))

            cand = rng.random((2000, d))
            vals = neg_ei(cand)
            starts = cand[np.argsort(vals)[:5]]
            best_z, best_v = starts[0], vals.min()
            for s0 in starts:
                r = optimize.minimize(lambda z: float(neg_ei(z)[0]), s0, bounds=[(0, 1)] * d, method="L-BFGS-B")
                if r.fun < best_v:
                    best_z, best_v = r.x, r.fun
            xn = lo + np.clip(best_z, 0, 1) * (hi - lo)
            X = np.vstack([X, xn])
            y = np.append(y, sgn * f(xn))
            trace.append(float(y.min()))
            ei_trace.append(float(-best_v * sd_y))
        i = int(np.argmin(y))
        out = Out({"best_solution": dict(zip(names, X[i].tolist(), strict=False)), "best_objective": float(sgn * y[i]),
                   "n_evaluations": len(y), "evaluations": [{"x": X[k].tolist(), "f": float(sgn * y[k])} for k in range(len(y))],
                   "best_so_far": [sgn * t for t in trace], "expected_improvement_trace": ei_trace,
                   "final_kernel": str(gp.kernel_)})
        out.visualizations.append(viz.line("Best objective vs evaluations", list(range(len(trace))),
                                           {"best so far": [sgn * t for t in trace]}, "iteration", "objective"))
        out.warnings.append("Bayesian optimization is a sample-efficient heuristic: no global-optimality guarantee "
                            "within a finite budget.")
        return out

    # ------------------------------------------------------------------ genetic algorithm
    @algorithm("genetic_algorithm", deterministic=False, inputs=GAInputs, capabilities=["evolutionary_optimization", "metaheuristics"],
               backend="real-coded GA (numpy): tournament, SBX crossover, polynomial mutation, elitism",
               complexity="O(generations * population * cost(f))",
               assumptions=["Constraints handled with a static penalty", "Heuristic: no optimality certificate"])
    def genetic_algorithm(self, p: GAInputs, ctx) -> Out:
        """Real-coded genetic algorithm (seeded)."""
        names = _names(p.variables)
        f, _, _ = _compile_scalar(p.objective, names, with_grad=False)
        cs = _ConstraintSet(p.constraints, names)
        sgn = -1.0 if p.sense == "maximize" else 1.0
        b = _finite_bounds(p.variables)
        lo, hi = b[:, 0], b[:, 1]
        rng = ctx.rng()
        N = p.population + (p.population % 2)
        rate = p.mutation_rate if p.mutation_rate is not None else 1.0 / len(names)

        def fit(x):
            return sgn * f(x) + p.penalty * cs.violation(x)

        X = rng.uniform(lo, hi, size=(N, len(names)))
        Fv = np.array([fit(x) for x in X])
        hist = []
        for gen in range(p.generations):
            if gen % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(gen / p.generations, "GA")
            elite = X[np.argsort(Fv)[: p.elitism]]
            a, bb = rng.integers(0, N, N), rng.integers(0, N, N)
            parents = np.where(Fv[a] < Fv[bb], a, bb)
            kids = []
            for i in range(0, N, 2):
                p1, p2 = X[parents[i]], X[parents[i + 1]]
                c1, c2 = _sbx(p1, p2, lo, hi, rng) if rng.random() < p.crossover_rate else (p1.copy(), p2.copy())
                kids += [_poly_mut(c1, lo, hi, rate, rng), _poly_mut(c2, lo, hi, rate, rng)]
            X = np.array(kids)
            if p.elitism:
                X[: p.elitism] = elite
            Fv = np.array([fit(x) for x in X])
            hist.append(float(Fv.min()))
        i = int(np.argmin(Fv))
        x = X[i]
        out = Out({"solution": dict(zip(names, x.tolist(), strict=False)), "objective": f(x), "penalized_fitness": float(sgn * Fv[i]),
                   "max_constraint_violation": cs.violation(x), "convergence": [sgn * h for h in hist],
                   "n_evaluations": N * (p.generations + 1)})
        out.check("feasible", cs.violation(x) <= 1e-6, cs.violation(x), severity="warning")
        out.visualizations.append(viz.line("GA convergence", list(range(len(hist))), {"best": [sgn * h for h in hist]},
                                           "generation", "objective"))
        return out

    # ------------------------------------------------------------------ robust LP
    @algorithm("robust_lp", deterministic=False, inputs=RobustLPInputs, capabilities=["robust_optimization"],
               backend="box-uncertainty robust counterpart solved with scipy linprog (HiGHS)",
               complexity="LP of size (m, 2n)",
               assumptions=["Each coefficient a_ij varies independently in [A_ij - D_ij, A_ij + D_ij] (box set)",
                            "Constraints must hold for every realisation (worst case)"])
    def robust_lp(self, p: RobustLPInputs, ctx) -> Out:
        """Robust counterpart of A x <= b under box uncertainty: A x + D |x| <= b."""
        c, A, b = as_array(p.c, "c", 1), as_array(p.A, "A", 2), as_array(p.b, "b", 1)
        D = as_array(p.A_deviation, "A_deviation", 2)
        n = len(c)
        if A.shape != (len(b), n) or D.shape != A.shape or np.any(D < 0):
            raise InputValidationError("A and A_deviation must be (len(b), len(c)); deviations >= 0")
        bounds = p.bounds or [(0.0, None)] * n
        sgn = -1.0 if p.sense == "maximize" else 1.0
        nom = optimize.linprog(sgn * c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        # variables [x, t], t >= |x|
        cc = np.concatenate([sgn * c, np.zeros(n)])
        eye = np.eye(n)
        A_r = np.block([[A, D], [eye, -eye], [-eye, -eye]])
        b_r = np.concatenate([b, np.zeros(2 * n)])
        rob = optimize.linprog(cc, A_ub=A_r, b_ub=b_r, bounds=list(bounds) + [(0, None)] * n, method="highs")
        rng = ctx.rng()

        def evaluate(x):
            worst = A @ x + D @ np.abs(x) - b
            mc = None
            if p.n_monte_carlo:
                E = rng.uniform(-1, 1, size=(p.n_monte_carlo, *A.shape))
                lhs = np.einsum("kij,j->ki", A[None] + E * D[None], x)
                mc = float(np.mean(np.all(lhs <= b + 1e-9, axis=1)))
            return {"worst_case_max_violation": float(max(worst.max(), 0)), "monte_carlo_feasibility_rate": mc}

        out: dict[str, Any] = {"nominal_status": nom.status == 0 and "optimal" or nom.message,
                               "robust_status": rob.status == 0 and "optimal" or rob.message}
        if nom.status == 0:
            out["nominal_solution"] = nom.x.tolist()
            out["nominal_objective"] = float(c @ nom.x)
            out["nominal_under_uncertainty"] = evaluate(nom.x)
        if rob.status == 0:
            xr = rob.x[:n]
            out["robust_solution"] = xr.tolist()
            out["robust_objective"] = float(c @ xr)
            out["robust_under_uncertainty"] = evaluate(xr)
            if nom.status == 0:
                out["price_of_robustness"] = float(sgn * (c @ xr - c @ nom.x))
        o = Out(out)
        o.check("robust_feasible", rob.status == 0, str(rob.message))
        if rob.status == 0:
            o.check("robust_worst_case_satisfied", out["robust_under_uncertainty"]["worst_case_max_violation"] <= 1e-7, None)
        o.outputs["interpretation"] = ("The robust solution is feasible for every coefficient realisation in the box; "
                                       "price_of_robustness is the objective sacrificed relative to the nominal optimum.")
        return o

    # ------------------------------------------------------------------ stochastic (SAA)
    @algorithm("stochastic_saa", inputs=SAAInputs, capabilities=["stochastic_optimization", "sample_average_approximation"],
               backend="sample average approximation + scipy differential_evolution (seeded)",
               deterministic=False, complexity="O(n_samples * evaluations)",
               assumptions=["Random variables are independent with the declared distributions",
                            "Expectation is approximated by the sample mean (SAA)"])
    def stochastic_saa(self, p: SAAInputs, ctx) -> Out:
        """Minimize E[f(x, xi)] by SAA; out-of-sample evaluation estimates the true value and SAA bias."""
        names = _names(p.variables)
        rnames = list(p.random_variables)
        if set(rnames) & set(names):
            raise InputValidationError("random and decision variable names overlap")
        expr = parse_expression(p.objective, allowed_symbols=names + rnames)
        fn = compile_numeric(expr, names + rnames)
        cs = _ConstraintSet(p.constraints, names)
        sgn = -1.0 if p.sense == "maximize" else 1.0
        b = _finite_bounds(p.variables)
        rng = ctx.rng()

        def sample(k):
            S = {}
            for nm, rv in p.random_variables.items():
                q = rv.params
                try:
                    if rv.dist == "normal":
                        S[nm] = rng.normal(q["mu"], q["sigma"], k)
                    elif rv.dist == "uniform":
                        S[nm] = rng.uniform(q["low"], q["high"], k)
                    elif rv.dist == "lognormal":
                        S[nm] = rng.lognormal(q["mu"], q["sigma"], k)
                    elif rv.dist == "exponential":
                        S[nm] = rng.exponential(q["scale"], k)
                    elif rv.dist == "triangular":
                        S[nm] = rng.triangular(q["left"], q["mode"], q["right"], k)
                    else:
                        S[nm] = rng.poisson(q["lam"], k).astype(float)
                except KeyError as exc:
                    raise InputValidationError(f"random variable '{nm}' missing parameter {exc}") from None
            return [S[r] for r in rnames]

        xi = sample(p.n_samples)

        def saa(x, xi=xi):
            vals = np.broadcast_to(fn(*x, *xi), xi[0].shape)
            return float(sgn * np.mean(vals))

        nlc = [optimize.NonlinearConstraint(lambda x, gf=gf: float(gf(*x)), -np.inf if k == "ineq" else 0.0, 0.0)
               for _, k, gf, _j in cs.items]
        r = optimize.differential_evolution(saa, b, rng=int(rng.integers(2**31 - 1)), constraints=nlc or (), tol=1e-8,
                                            maxiter=300, polish=False)
        r2 = optimize.minimize(saa, r.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
        x = r2.x if (r2.fun <= r.fun and cs.violation(r2.x) <= 1e-9 and np.all(r2.x >= b[:, 0]) and np.all(r2.x <= b[:, 1])) else r.x
        in_sample = sgn * saa(x)
        xe = sample(p.n_evaluation)
        ve = np.broadcast_to(fn(*x, *xe), xe[0].shape)
        m_, se = float(np.mean(ve)), float(np.std(ve, ddof=1) / np.sqrt(len(ve)))
        out = Out({"solution": dict(zip(names, x.tolist(), strict=False)), "saa_objective_in_sample": in_sample,
                   "out_of_sample_mean": m_, "out_of_sample_standard_error": se,
                   "optimism_bias_estimate": float(sgn * (m_ - in_sample)),
                   "n_samples": p.n_samples, "n_evaluation": p.n_evaluation,
                   "max_constraint_violation": cs.violation(x)})
        out.uncertainty.append(UncertaintyEstimate(quantity="expected_objective_at_solution", estimate=m_,
                                                   lower=m_ - 1.96 * se, upper=m_ + 1.96 * se, level=0.95,
                                                   kind="confidence_interval", source="aleatoric",
                                                   method="independent Monte Carlo evaluation",
                                                   interpretation="CI of E[f(x*, xi)] at the SAA solution x*; does not "
                                                                  "include SAA solution variability."))
        out.check("feasible", cs.violation(x) <= 1e-6, cs.violation(x))
        out.warnings.append("SAA in-sample objective is optimistically biased; rely on the out-of-sample estimate.")
        return out

    # ------------------------------------------------------------------ job-shop scheduling
    @algorithm("job_shop_scheduling", inputs=JobShopInputs, capabilities=["scheduling", "constraint_programming"],
               backend="ortools.sat CP-SAT (interval variables, no-overlap)", requires=["ortools"],
               complexity="NP-hard", assumptions=["Durations are integers (rounded)", "No preemption",
                                                  "Each machine processes one task at a time"])
    def job_shop_scheduling(self, p: JobShopInputs, ctx) -> Out:
        """Minimize makespan of a job-shop: ordered tasks per job, disjunctive machines."""
        from ortools.sat.python import cp_model

        dur = [[int(round(d)) for _, d in job] for job in p.jobs]
        if any(d < 0 for job in dur for d in job):
            raise InputValidationError("durations must be non-negative")
        horizon = sum(sum(j) for j in dur)
        m = cp_model.CpModel()
        starts, ends, by_machine = {}, {}, {}
        for j, job in enumerate(p.jobs):
            for k, (mach, _) in enumerate(job):
                s = m.NewIntVar(0, horizon, f"s{j}_{k}")
                e = m.NewIntVar(0, horizon, f"e{j}_{k}")
                iv = m.NewIntervalVar(s, dur[j][k], e, f"i{j}_{k}")
                starts[j, k], ends[j, k] = s, e
                by_machine.setdefault(int(mach), []).append(iv)
                if k > 0:
                    m.Add(s >= ends[j, k - 1])
        for ivs in by_machine.values():
            m.AddNoOverlap(ivs)
        mk = m.NewIntVar(0, horizon, "makespan")
        m.AddMaxEquality(mk, [ends[j, len(job) - 1] for j, job in enumerate(p.jobs) if job])
        m.Minimize(mk)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = p.time_limit_s
        solver.parameters.random_seed = int(ctx.seed or 0)
        st = solver.Solve(m)
        status = solver.StatusName(st).lower()
        out = Out({"status": status})
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            sched = [{"job": j, "task": k, "machine": int(p.jobs[j][k][0]), "start": solver.Value(starts[j, k]),
                      "end": solver.Value(ends[j, k])} for j, job in enumerate(p.jobs) for k in range(len(job))]
            mkv = solver.ObjectiveValue()
            out.outputs.update({"makespan": mkv, "lower_bound": solver.BestObjectiveBound(),
                                "optimality_gap": (mkv - solver.BestObjectiveBound()) / max(mkv, 1), "schedule": sched})
            ok = True
            for mach in by_machine:
                ts = sorted((s["start"], s["end"]) for s in sched if s["machine"] == mach)
                ok &= all(ts[i][1] <= ts[i + 1][0] for i in range(len(ts) - 1))
            out.check("no_machine_overlap", ok, None)
            out.visualizations.append(viz.table("Schedule", ["job", "task", "machine", "start", "end"],
                                                [[s["job"], s["task"], s["machine"], s["start"], s["end"]] for s in sched]))
        out.check("solved_to_optimality", st == cp_model.OPTIMAL, status, severity="warning")
        _cp_sat_limit(out, st, p.time_limit_s, "schedule")
        return out

    # ------------------------------------------------------------------ assignment
    @algorithm("resource_allocation", inputs=AssignmentInputs, capabilities=["resource_allocation", "assignment"],
               backend="scipy.optimize.linear_sum_assignment (Jonker-Volgenant)", complexity="O(n^3)")
    def resource_allocation(self, p: AssignmentInputs, ctx) -> Out:
        """Optimal one-to-one assignment of agents to tasks (rectangular allowed)."""
        from scipy.optimize import linear_sum_assignment

        C = as_array(p.cost, "cost", 2)
        r, c = linear_sum_assignment(C, maximize=p.maximize)
        total = float(C[r, c].sum())
        out = Out({"assignment": [{"agent": int(i), "task": int(j), "cost": float(C[i, j])} for i, j in zip(r, c, strict=False)],
                   "total": total, "status": "optimal", "sense": "maximize" if p.maximize else "minimize"})
        out.visualizations.append(viz.heatmap("Cost matrix", C.tolist(), colorscale="Viridis"))
        return out

    # ------------------------------------------------------------------ network flow
    @algorithm("network_flow", inputs=FlowInputs, capabilities=["network_flow", "max_flow", "min_cost_flow"],
               backend="networkx (preflow-push max flow, network simplex min-cost flow)", requires=["networkx"],
               complexity="O(V^2 sqrt(E)) max flow; network simplex for min-cost")
    def network_flow(self, p: FlowInputs, ctx) -> Out:
        """Max flow / min cut, min-cost flow with demands, or max-flow at minimum cost."""
        import networkx as nx

        G = nx.DiGraph()
        for e in p.edges:
            u, v, cap = e[0], e[1], float(e[2])
            if cap < 0:
                raise InputValidationError("capacities must be non-negative")
            G.add_edge(str(u), str(v), capacity=cap, weight=float(e[3]) if len(e) > 3 else 0.0)
        out = Out({"problem": p.problem})
        if p.problem in ("max_flow", "max_flow_min_cost"):
            if p.source is None or p.sink is None:
                raise InputValidationError("source and sink are required")
            s, t = str(p.source), str(p.sink)
            if s not in G or t not in G:
                raise InputValidationError("source/sink not in graph")
            val, flow = nx.maximum_flow(G, s, t)
            cut_val, (S, T) = nx.minimum_cut(G, s, t)
            out.outputs.update({"max_flow_value": val, "min_cut_value": cut_val, "source_side": sorted(S),
                                "cut_edges": sorted([u, v] for u in S for v in G[u] if v in T)})
            out.check("max_flow_equals_min_cut", abs(val - cut_val) < 1e-9 * max(1, val), [val, cut_val])
            if p.problem == "max_flow_min_cost":
                Gi = G.copy()
                scale = 1e6
                for _, _, d in Gi.edges(data=True):
                    d["capacity"] = int(round(d["capacity"] * scale))
                    d["weight"] = int(round(d["weight"] * scale))
                flow = nx.max_flow_min_cost(Gi, s, t)
                flow = {u: {v: f / scale for v, f in dd.items()} for u, dd in flow.items()}
                out.outputs["total_cost"] = float(sum(flow[u][v] * G[u][v]["weight"] for u in flow for v in flow[u]))
        else:
            if not p.demands:
                raise InputValidationError("min_cost_flow needs demands (negative = supply)")
            if abs(sum(p.demands.values())) > 1e-9:
                raise InputValidationError("demands must sum to zero")
            for nd, dmd in p.demands.items():
                if str(nd) not in G:
                    G.add_node(str(nd))
                G.nodes[str(nd)]["demand"] = dmd
            try:
                cost, flow = nx.network_simplex(G)
            except nx.NetworkXUnfeasible as exc:
                raise InputValidationError(f"infeasible flow problem: {exc}") from None
            out.outputs["total_cost"] = float(cost)
        edges_out = [{"source": u, "target": v, "flow": float(f), "capacity": G[u][v]["capacity"]}
                     for u, dd in flow.items() for v, f in dd.items()]
        out.outputs["flows"] = edges_out
        ok_cap = all(e["flow"] <= e["capacity"] + 1e-9 and e["flow"] >= -1e-9 for e in edges_out)
        out.check("capacity_respected", ok_cap, None)
        out.visualizations.append(viz.network("Flow", [{"id": n, "label": n} for n in G.nodes],
                                              [{"source": e["source"], "target": e["target"], "weight": e["flow"]}
                                               for e in edges_out], directed=True))
        out.outputs["status"] = "optimal"
        return out


__all__ = ["OptimizationEngine", "hypervolume_2d", "nondominated"]
