"""Engine 26 — Symbolic Computing Engine: simplification, calculus, equation solving, polynomials,
series, limits, symbolic matrices, substitution and dimensional-consistency checking.

All user text goes through :mod:`ucip.core.expressions` (never ``sympify``). Potentially expensive
SymPy calls run in a killable child process (forkserver) with a wall-clock budget.
"""

from __future__ import annotations

import contextvars
import functools
import math
import os
import threading
from collections.abc import Callable
from fractions import Fraction
from typing import Any, Literal

import sympy as sp
from pydantic import Field
from sympy.core.facts import InconsistentAssumptions

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import parse_equation as _parse_equation_raw
from ucip.core.expressions import parse_expression as _parse_expression_raw
from ucip.core.schemas import ImplementationStatus

MAX_RESULT_CHARS = 200_000
MAX_MATRIX = 6


class BudgetExceeded(Exception):
    pass


_PROCESS_BROKEN = False  # set when worker processes cannot start in this interpreter


def _mp_context():
    """The shared UCIP worker context (forkserver with the registry, SymPy included, preloaded)."""
    from ucip.runtime.mp import worker_context

    return worker_context()


def _child(conn, fn, args) -> None:
    try:
        conn.send(("ok", fn(*args)))
    except BaseException as exc:  # report any failure to the parent
        try:
            conn.send(("err", exc))
        except Exception:
            conn.send(("err", RuntimeError(repr(exc))))
    finally:
        conn.close()


def _thread_budget(fn: Callable[..., Any], seconds: float, args: tuple) -> Any:
    box: dict[str, Any] = {}

    def target():
        try:
            box["value"] = fn(*args)
        except BaseException as exc:
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True, name="ucip-sympy")
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise BudgetExceeded(f"not found within the {seconds:g} s budget")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _with_budget(fn: Callable[..., Any], seconds: float, *args: Any) -> Any:
    """Run ``fn(*args)`` (module-level, picklable) in a child process killed after ``seconds``.

    Falls back to an abandonable daemon thread when child processes cannot be created (e.g. inside
    a daemonic worker, or when ``__main__`` cannot be re-imported) or when the environment variable
    ``UCIP_SYMBOLIC_ISOLATION=thread`` is set; a thread cannot be killed, so it may keep running.
    As with any ``multiprocessing`` use, scripts calling this engine should guard their entry point
    with ``if __name__ == "__main__":``.
    """
    global _PROCESS_BROKEN
    if _PROCESS_BROKEN or os.environ.get("UCIP_SYMBOLIC_ISOLATION", "process") == "thread":
        return _thread_budget(fn, seconds, args)
    try:
        ctx = _mp_context()
        parent, child = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_child, args=(child, fn, args), daemon=True)
        proc.start()
    except (AssertionError, OSError, ValueError, RuntimeError):
        return _thread_budget(fn, seconds, args)
    child.close()
    try:
        if not parent.poll(seconds):
            proc.kill()
            raise BudgetExceeded(f"not found within the {seconds:g} s budget")
        try:
            status, value = parent.recv()
        except EOFError:  # worker could not bootstrap (e.g. unimportable __main__): use threads from now on
            status, value = "broken", None
    finally:
        parent.close()
        proc.join(2)
    if status == "broken":
        _PROCESS_BROKEN = True
        return _thread_budget(fn, seconds, args)
    if status == "err":
        raise value
    return value


# Module-level operations (picklable for the worker process).
def _op_transform(op: str, e, var):
    if op == "apart":
        return sp.apart(e, var) if var is not None else sp.apart(e)
    if op == "logcombine":
        return sp.logcombine(e, force=True)
    if op == "collect":
        return sp.collect(sp.expand(e), var)
    return getattr(sp, op)(e)


def _op_difference(a, b):
    return sp.simplify(sp.expand(a - b))


def _op_is_antiderivative(r, e, x) -> bool:
    return bool(sp.simplify(sp.diff(r, x) - e) == 0)


def _op_solve_dict(eqs, syms):
    return sp.solve(eqs, syms, dict=True)


def _op_factor(P):
    return [[str(f.as_expr()), int(k)] for f, k in P.factor_list()[1]], str(sp.factor(P.as_expr()))


def _op_matrix(op: str, M):
    if op == "det":
        return sp.simplify(M.det())
    if op == "inverse":
        return sp.simplify(M.inv())
    if op == "eigenvals":
        return M.eigenvals()
    if op == "rank":
        return M.rank()
    if op == "transpose":
        return M.T
    if op == "charpoly":
        return M.charpoly(sp.Symbol("lambda")).as_expr()
    if op == "rref":
        return M.rref()[0]
    return M.trace()


Assumption = Literal["positive", "nonnegative", "negative", "nonpositive", "nonzero", "integer"]
# Symbol assumptions of the running algorithm call (set by _with_assumptions, reset when it returns).
_ASSUMED_VAR: contextvars.ContextVar[dict[str, sp.Symbol] | None] = contextvars.ContextVar("ucip_symbolic_assumed",
                                                                                          default=None)


def _assumed() -> dict[str, sp.Symbol]:
    return _ASSUMED_VAR.get() or {}


def _assumed_symbols(spec: dict[str, list[str]]) -> dict[str, sp.Symbol]:
    out = {}
    for name, flags in spec.items():
        try:
            out[name] = sp.Symbol(name, real=True, **{f: True for f in flags})
        except InconsistentAssumptions:
            raise InputValidationError(f"inconsistent assumptions for '{name}': {', '.join(flags)}") from None
    return out


def _with_assumptions(fn):
    """Run the algorithm with p.assumptions applied to every symbol it parses."""

    @functools.wraps(fn)
    def run(self, p, ctx):
        token = _ASSUMED_VAR.set(_assumed_symbols(getattr(p, "assumptions", {}) or {}))
        try:
            out = fn(self, p, ctx)
            if getattr(p, "assumptions", None):
                out.outputs["assumptions"] = {k: list(v) for k, v in p.assumptions.items()}
            return out
        finally:
            _ASSUMED_VAR.reset(token)

    return run


def _apply_assumptions(e):
    assumed = _assumed()
    if not assumed or not hasattr(e, "xreplace"):
        return e
    return e.xreplace({sp.Symbol(n, real=True): s for n, s in assumed.items()})


def parse_expression(text, allowed_symbols=None, **kw):
    return _apply_assumptions(_parse_expression_raw(text, allowed_symbols, **kw))


def parse_equation(text, allowed_symbols=None):
    return _apply_assumptions(_parse_equation_raw(text, allowed_symbols))


def _sym(name: str) -> sp.Symbol:
    return _assumed().get(name) or sp.Symbol(name, real=True)


def _assumption_domain(name: str) -> sp.Set:
    """Real set implied by the assumptions on a variable (solveset ignores symbol assumptions)."""
    s = _assumed().get(name)
    if s is None:
        return sp.S.Reals
    dom = sp.S.Integers if s.is_integer else sp.S.Reals
    if s.is_positive:
        dom = dom.intersect(sp.Interval.open(0, sp.oo))
    elif s.is_nonnegative:
        dom = dom.intersect(sp.Interval(0, sp.oo))
    elif s.is_negative:
        dom = dom.intersect(sp.Interval.open(-sp.oo, 0))
    elif s.is_nonpositive:
        dom = dom.intersect(sp.Interval(-sp.oo, 0))
    if s.is_nonzero and not (s.is_positive or s.is_negative):
        dom = dom - sp.FiniteSet(0)
    return dom


def _render(expr: Any) -> dict[str, Any]:
    s = str(expr)
    if len(s) > MAX_RESULT_CHARS:
        raise InputValidationError(f"result too large to return ({len(s)} characters)")
    return {"result": s, "latex": sp.latex(expr)}


def _point(text: str) -> sp.Expr:
    return parse_expression(text, allowed_symbols=[])


class _Budget(Inputs):
    timeout_s: float = Field(10.0, gt=0, le=60, description="wall-clock budget for the SymPy computation")
    assumptions: dict[str, list[Assumption]] = Field(
        {}, max_length=50, description="symbol -> assumptions, e.g. {'x': ['positive'], 'n': ['integer']}; symbols "
                                       "are real by default. Simplification, integration and limits use them; "
                                       "solve restricts the solution set to them")


class TransformInputs(_Budget):
    expression: str
    operation: Literal["simplify", "expand", "factor", "together", "apart", "cancel", "trigsimp", "expand_trig",
                       "powsimp", "logcombine", "radsimp", "collect", "nsimplify"] = "simplify"
    variable: str | None = Field(None, description="variable for collect / apart")


class DiffInputs(_Budget):
    expression: str
    variables: list[tuple[str, int] | str] = Field(..., min_length=1, max_length=10,
                                                   description="['x'] or [['x', 2], ['y', 1]] for mixed partials")
    simplify: bool = True


class IntegrateInputs(_Budget):
    expression: str
    variable: str = "x"
    lower: str | None = Field(None, description="lower limit expression, e.g. '0' or '-oo'")
    upper: str | None = None


class SolveInputs(_Budget):
    equations: list[str] = Field(..., min_length=1, max_length=10, description="'lhs = rhs' or expressions equal to 0")
    variables: list[str] = Field(..., min_length=1, max_length=10)
    domain: Literal["real", "complex"] = "complex"


class PolyInputs(_Budget):
    expression: str
    variables: list[str] = Field(..., min_length=1, max_length=5, description="polynomial generators")
    other: str | None = Field(None, description="second polynomial for gcd/lcm/division")


class SeriesInputs(_Budget):
    expression: str
    variable: str = "x"
    point: str = "0"
    order: int = Field(6, ge=1, le=30)


class LimitInputs(_Budget):
    expression: str
    variable: str = "x"
    point: str = "0"
    direction: Literal["+", "-", "+-"] = "+-"


class MatrixInputs(_Budget):
    matrix: list[list[str]] = Field(..., description="rows of expression strings")
    operations: list[Literal["det", "inverse", "eigenvals", "rank", "transpose", "charpoly", "rref", "trace"]] = ["det", "rank"]


class SubsInputs(_Budget):
    expression: str
    substitutions: dict[str, str] = Field(..., description="symbol -> replacement expression")
    simplify: bool = True


class DimInputs(Inputs):
    expression: str = Field(..., description="expression or equation 'lhs = rhs'")
    dimensions: dict[str, dict[str, float]] = Field(..., description="symbol -> {base dimension: exponent}, e.g. {'v': {'L': 1, 'T': -1}}")


Dim = dict[str, Fraction]


def _dim_str(d: Dim) -> str:
    if not d:
        return "1 (dimensionless)"
    return " ".join(f"{k}^{v}" if v != 1 else k for k, v in sorted(d.items()))


def _dmul(a: Dim, b: Dim, s: Fraction = Fraction(1)) -> Dim:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, Fraction(0)) + s * v
        if out[k] == 0:
            del out[k]
    return out


def _real_on_domain(expr, x, value, tol: float = 1e-12) -> bool:
    """True when every function application and fractional power in ``expr`` is real and finite at x = value.

    Checking only the final value is not enough: sqrt(x)**2 is real at x = -1 although sqrt(-1) is not."""
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Function) or (isinstance(node, sp.Pow) and not node.exp.is_integer):
            v = complex(sp.N(node.subs(x, value), 30))
            if not math.isfinite(v.real) or abs(v.imag) > tol * max(1.0, abs(v.real)):
                return False
    return True


class SymbolicComputingEngine(Engine):
    id = "symbolic_computing"
    number = 26
    name = "Symbolic Computing Engine"
    description = ("Computer algebra on safely parsed expressions: simplification and rewriting, differentiation, "
                   "integration, equation and system solving, polynomial algebra, series, limits, symbolic matrices, "
                   "substitution and dimensional-consistency checking, with LaTeX for every result.")
    subsystem = "mathematical-foundations"
    domains = ["mathematics", "physics", "engineering", "chemistry", "education"]
    primary_packages = ["sympy"]
    optional_packages = ["symengine"]
    data_modalities = ["expressions", "equations", "symbolic-matrices"]
    assumptions = ["All symbols are real-valued (parser convention); results may differ from complex-domain identities."]
    limitations = ["Budgeted SymPy calls run in a forkserver child process killed on timeout; where processes are unavailable "
                   "(or UCIP_SYMBOLIC_ISOLATION=thread) a daemon thread is used, which cannot be killed.",
                   f"Symbolic matrices are limited to {MAX_MATRIX}x{MAX_MATRIX}.",
                   "Dimensional analysis uses user-declared base-dimension exponents (no unit conversion).",
                   "Differential-equation solving (dsolve) is not exposed."]
    planned = ["symbolic ODE solving (dsolve)", "unit conversion via sympy.physics.units", "Groebner bases", "symengine backend"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("d/dx sin(x^2) = 2x cos(x^2); simplify(sin^2 x + cos^2 x) = 1; integral of exp(-x^2) over R = sqrt(pi); "
                 "x^2 - 5x + 6 = 0 has roots {2, 3}; E = m c^2 is dimensionally consistent while E = m c is not.")

    @algorithm("transform", inputs=TransformInputs, capabilities=["simplification", "expansion", "factorization", "rewriting"],
               backend="sympy", complexity="heuristic; can be exponential in expression size")
    @_with_assumptions
    def transform(self, p: TransformInputs, ctx) -> Out:
        """Simplify, expand, factor or otherwise rewrite an expression."""
        e = parse_expression(p.expression)
        op = p.operation
        var = _sym(p.variable) if p.variable else None
        if op == "collect" and var is None:
            raise InputValidationError("collect needs 'variable'")
        try:
            r = _with_budget(_op_transform, p.timeout_s, op, e, var)
        except BudgetExceeded as exc:
            return Out({"input": str(e), "operation": op, "found": False, "message": str(exc)},
                       warnings=[f"{op} {exc}"]).check("within_budget", False, str(exc), severity="warning")
        res = {"input": str(e), "input_latex": sp.latex(e), "operation": op, "found": True, **_render(r),
               "ops_before": int(sp.count_ops(e)), "ops_after": int(sp.count_ops(r))}
        out = Out(res)
        try:
            diff = _with_budget(_op_difference, p.timeout_s, e, r) if op not in ("logcombine", "nsimplify") else None
        except BudgetExceeded:
            diff = None
        if diff is not None:
            out.check("equivalent_to_input", diff == 0, str(diff), severity="warning")
        if op == "logcombine":
            out.warnings.append("logcombine(force=True) assumes positive arguments.")
        out.visualizations.append(viz.latex(f"{op}", [sp.latex(e), sp.latex(r)]))
        return out

    @algorithm("differentiate", inputs=DiffInputs, capabilities=["symbolic_differentiation", "partial_derivatives"], backend="sympy.diff")
    @_with_assumptions
    def differentiate(self, p: DiffInputs, ctx) -> Out:
        """Exact (partial) derivatives of any order."""
        spec: list[tuple[str, int]] = []
        for v in p.variables:
            name, n = (v, 1) if isinstance(v, str) else v
            if not 1 <= n <= 20:
                raise InputValidationError("derivative order must be between 1 and 20")
            spec.append((name, n))
        e = parse_expression(p.expression)
        args = [a for name, n in spec for a in (_sym(name), n)]
        d = sp.diff(e, *args)
        try:
            d2 = _with_budget(sp.simplify, p.timeout_s, d) if p.simplify else d
        except BudgetExceeded:
            d2 = d
        out = Out({"input": str(e), "derivative_of": spec, **_render(d2), "unsimplified": str(d)})
        out.visualizations.append(viz.latex("Derivative", [sp.latex(sp.Derivative(e, *args)) + " = " + sp.latex(d2)]))
        return out

    @algorithm("integrate", inputs=IntegrateInputs, capabilities=["symbolic_integration", "definite_integrals"],
               backend="sympy.integrate (Risch / heuristics / Meijer G)", complexity="unbounded; guarded by timeout_s")
    @_with_assumptions
    def integrate(self, p: IntegrateInputs, ctx) -> Out:
        """Indefinite or definite integral; reports 'not found within budget' instead of hanging."""
        e = parse_expression(p.expression)
        x = _sym(p.variable)
        definite = p.lower is not None or p.upper is not None
        if definite and (p.lower is None or p.upper is None):
            raise InputValidationError("give both lower and upper for a definite integral")
        target = (x, _point(p.lower), _point(p.upper)) if definite else x
        try:
            r = _with_budget(sp.integrate, p.timeout_s, e, target)
        except BudgetExceeded as exc:
            out = Out({"input": str(e), "found": False, "message": f"antiderivative {exc}"})
            out.warnings.append("SymPy did not finish; try numerical quadrature (numerical engine) or a larger budget.")
            return out.check("within_budget", False, str(exc), severity="warning")
        found = not r.has(sp.Integral)
        # A definite result can be a value that is not a number: nan (no value, e.g. a non-integrable pole inside
        # the interval whose two sides cancel only as a principal value), +-oo (divergent), zoo, or AccumBounds
        # (the integral oscillates without converging). Only a finite value counts as found.
        behaviour = None
        if definite and found:
            if r is sp.nan or r.has(sp.nan):
                behaviour = "undefined"
            elif r.has(sp.zoo):
                behaviour = "undefined"
            elif isinstance(r, sp.AccumBounds) or r.has(sp.AccumBounds):
                behaviour = "oscillating"
            elif r in (sp.oo, -sp.oo) or r.has(sp.oo, -sp.oo):
                behaviour = "divergent"
            else:
                behaviour = "convergent"
        res = {"input": str(e), "variable": p.variable, "definite": definite,
               "found": found and behaviour in (None, "convergent"), **_render(r)}
        if behaviour is not None:
            res["convergence"] = behaviour
        if behaviour == "convergent" and r.is_number:
            try:
                res["numeric"] = complex(sp.N(r, 17)).real if sp.im(sp.N(r)) == 0 else str(sp.N(r, 17))
            except (TypeError, ValueError):
                res["numeric"] = None
        out = Out(res)
        if not found:
            out.warnings.append("SymPy returned an unevaluated integral: no closed form found.")
        elif behaviour == "undefined":
            out.warnings.append("The integral has no value (SymPy returned nan/zoo): typically a non-integrable "
                                "singularity inside the interval. A principal value, if wanted, is a different "
                                "quantity and is not reported.")
        elif behaviour == "oscillating":
            out.warnings.append(f"The integral does not converge: it oscillates within {sp.sstr(r)}.")
        elif behaviour == "divergent":
            out.warnings.append(f"The integral diverges ({sp.sstr(r)}).")
        if behaviour is not None:
            out.check("integral_converges", behaviour == "convergent", behaviour, severity="warning")
        if not definite and found:
            try:
                ok = _with_budget(_op_is_antiderivative, p.timeout_s, r, e, x)
                out.check("derivative_of_result_equals_integrand", ok, None, severity="warning")
            except BudgetExceeded:
                pass
            res["note"] = "constant of integration omitted"
        out.visualizations.append(viz.latex("Integral", [sp.latex(sp.Integral(e, target)) + " = " + sp.latex(r)]))
        return out

    @algorithm("solve", inputs=SolveInputs, capabilities=["equation_solving", "systems_of_equations"],
               backend="sympy.solveset (single equation) / sympy.solve (systems)")
    @_with_assumptions
    def solve(self, p: SolveInputs, ctx) -> Out:
        """Solve an equation (solveset over R or C) or a system of equations (solve)."""
        eqs = [parse_equation(t) for t in p.equations]
        xs = [_sym(v) for v in p.variables]
        out = Out({"equations": [str(e) + " = 0" for e in eqs], "variables": p.variables, "domain": p.domain})
        try:
            if len(eqs) == 1 and len(xs) == 1:
                dom = sp.S.Reals if p.domain == "real" else sp.S.Complexes
                assumed_var = p.variables[0] in _assumed()
                if assumed_var:  # every assumption implies a real variable: solve over the set it allows
                    dom = _assumption_domain(p.variables[0])
                    out.outputs["solution_domain"] = str(dom)
                    out.outputs["domain"] = "real"
                    if p.domain == "complex":
                        out.warnings.append(f"'{p.variables[0]}' has assumptions, which make it real: solved over "
                                            f"{dom} rather than the complex plane")
                if p.domain == "complex" and not assumed_var:
                    x_c = sp.Symbol(p.variables[0])
                    eq = eqs[0].subs(xs[0], x_c)
                    s = _with_budget(sp.solveset, p.timeout_s, eq, x_c, dom)
                else:
                    s = _with_budget(sp.solveset, p.timeout_s, eqs[0], xs[0], dom)
                out.outputs.update({"solution_set": str(s), "latex": sp.latex(s), "finite": isinstance(s, sp.FiniteSet)})
                if isinstance(s, sp.FiniteSet):
                    sols = list(s)
                    if p.domain == "real" or assumed_var:
                        outside = [v for v in sols if not _real_on_domain(eqs[0], xs[0], v)]
                        if outside:
                            sols = [v for v in sols if v not in outside]
                            out.outputs["excluded_outside_real_domain"] = [str(v) for v in outside]
                            out.outputs["solution_set"] = str(sp.FiniteSet(*sols))
                            out.warnings.append(f"excluded {', '.join(map(str, outside))}: a subexpression is not real "
                                                "there (for example the log of a negative number), so it is not a real "
                                                "solution")
                    out.outputs["solutions"] = [str(v) for v in sols]
                    out.outputs["numeric"] = [str(sp.N(v, 15)) for v in sols]
                    resid = [sp.simplify(eqs[0].subs(xs[0], v)) for v in sols]
                    out.check("solutions_satisfy_equation", all(r == 0 for r in resid), [str(r) for r in resid], severity="warning")
                elif isinstance(s, sp.ConditionSet):
                    out.warnings.append("solveset returned a ConditionSet: no explicit solution found.")
            else:
                syms = xs if p.domain == "real" else [sp.Symbol(v) for v in p.variables]
                eqs2 = eqs if p.domain == "real" else [e.subs(dict(zip(xs, syms, strict=True))) for e in eqs]
                sols = _with_budget(_op_solve_dict, p.timeout_s, eqs2, syms)
                out.outputs["solutions"] = [{str(k): str(v) for k, v in s.items()} for s in sols]
                out.outputs["latex"] = [", ".join(f"{sp.latex(k)} = {sp.latex(v)}" for k, v in s.items()) for s in sols]
                if not sols:
                    out.warnings.append("No solution found (system may be inconsistent or beyond SymPy's solvers).")
                ok = all(sp.simplify(e.subs(s)) == 0 for s in sols for e in eqs2)
                out.check("solutions_satisfy_system", ok, None, severity="warning")
        except BudgetExceeded as exc:
            out.outputs["found"] = False
            out.warnings.append(f"solve {exc}")
            out.check("within_budget", False, str(exc), severity="warning")
        except NotImplementedError as exc:
            out.outputs["found"] = False
            out.warnings.append(f"SymPy cannot solve this equation type: {exc}")
        return out

    @algorithm("polynomial", inputs=PolyInputs, capabilities=["polynomial_manipulation", "polynomial_gcd", "polynomial_roots"],
               backend="sympy.Poly")
    @_with_assumptions
    def polynomial(self, p: PolyInputs, ctx) -> Out:
        """Degree, coefficients, factorization, roots, discriminant and gcd/lcm/division with a second polynomial."""
        gens = [_sym(v) for v in p.variables]
        e = parse_expression(p.expression)
        try:
            P = sp.Poly(e, *gens)
        except sp.PolynomialError as exc:
            raise InputValidationError(f"not a polynomial in {p.variables}: {exc}") from None
        res: dict = {"expression": str(P.as_expr()), "latex": sp.latex(P.as_expr()), "generators": p.variables,
                     "total_degree": int(P.total_degree()), "degree": {v: int(P.degree(g)) for v, g in zip(p.variables, gens, strict=True)},
                     "terms": [{"monomial": list(m), "coefficient": str(c)} for m, c in P.terms()][:500],
                     "domain": str(P.get_domain())}
        try:
            res["factor_list"], res["factored"] = _with_budget(_op_factor, p.timeout_s, P)
        except BudgetExceeded:
            res["factor_list"] = None
        if len(gens) == 1:
            res["coefficients_descending"] = [str(c) for c in P.all_coeffs()]
            if P.degree() >= 1:
                rts = _with_budget(sp.roots, p.timeout_s, P)
                res["roots"] = {str(k): int(v) for k, v in rts.items()}
                if sum(rts.values()) < P.degree():
                    res["numeric_roots"] = [str(r) for r in P.nroots(n=15)]
                    res["roots_note"] = "not all roots expressible in radicals; numeric_roots via nroots"
                res["discriminant"] = str(P.discriminant()) if P.degree() >= 2 else None
        if p.other:
            Q = sp.Poly(parse_expression(p.other), *gens)
            q, r = sp.div(P, Q) if not Q.is_zero else (None, None)
            res.update({"gcd": str(sp.gcd(P, Q).as_expr()), "lcm": str(sp.lcm(P, Q).as_expr()),
                        "quotient": str(q.as_expr()) if q is not None else None,
                        "remainder": str(r.as_expr()) if r is not None else None})
        return Out(res)

    @algorithm("series", inputs=SeriesInputs, capabilities=["series_expansion", "taylor_series"], backend="sympy.series")
    @_with_assumptions
    def series(self, p: SeriesInputs, ctx) -> Out:
        """Taylor/Laurent/Puiseux series about a point up to O((x-a)^n)."""
        e = parse_expression(p.expression)
        x = _sym(p.variable)
        a = _point(p.point)
        try:
            s = _with_budget(sp.series, p.timeout_s, e, x, a, p.order)
        except BudgetExceeded as exc:
            return Out({"found": False, "message": str(exc)}).check("within_budget", False, str(exc), severity="warning")
        return Out({"input": str(e), "point": str(a), "order": p.order, **_render(s),
                    "polynomial_part": str(s.removeO())})

    @algorithm("limit", inputs=LimitInputs, capabilities=["limits"], backend="sympy.limit (Gruntz algorithm)")
    @_with_assumptions
    def limit(self, p: LimitInputs, ctx) -> Out:
        """One- or two-sided limit of an expression."""
        e = parse_expression(p.expression)
        x = _sym(p.variable)
        a = _point(p.point)
        d = "+" if a in (sp.oo, -sp.oo) else p.direction
        try:
            r = _with_budget(sp.limit, p.timeout_s, e, x, a, d)
        except BudgetExceeded as exc:
            return Out({"found": False, "message": str(exc)}).check("within_budget", False, str(exc), severity="warning")
        except ValueError as exc:  # two-sided limit does not exist
            return Out({"input": str(e), "point": str(a), "exists": False, "message": str(exc)})
        # sympy returns AccumBounds(lo, hi) when the expression oscillates without settling (sin(1/x) at 0): that is
        # the range of accumulation points, not a limit. NaN is likewise no limit.
        oscillates = isinstance(r, sp.AccumBounds) or bool(getattr(r, "has", lambda *_: False)(sp.AccumBounds))
        undefined = r is sp.nan or bool(getattr(r, "has", lambda *_: False)(sp.nan))
        exists = not oscillates and not undefined and (bool(r.is_finite) or r in (sp.oo, -sp.oo))
        out = Out({"input": str(e), "point": str(a), "direction": d, "exists": exists,
                   "infinite": r in (sp.oo, -sp.oo, sp.zoo),
                   **({"accumulation_range": [str(r.min), str(r.max)]} if isinstance(r, sp.AccumBounds) else {}),
                   **_render(r)})
        if oscillates:
            out.warnings.append(f"no limit: the expression oscillates near {a}; {sp.sstr(r)} is the range of its "
                                "accumulation points")
        out.visualizations.append(viz.latex("Limit", [rf"\lim_{{{sp.latex(x)} \to {sp.latex(a)}}} {sp.latex(e)} = {sp.latex(r)}"]))
        return out

    @algorithm("matrix", inputs=MatrixInputs, capabilities=["symbolic_matrices", "symbolic_linear_algebra"], backend="sympy.Matrix",
               complexity="symbolic det/inverse grow combinatorially; size capped")
    @_with_assumptions
    def matrix(self, p: MatrixInputs, ctx) -> Out:
        """Determinant, inverse, eigenvalues, rank, characteristic polynomial, RREF of a symbolic matrix."""
        if not p.matrix or len({len(r) for r in p.matrix}) != 1:
            raise InputValidationError("matrix must be a non-empty rectangular list of rows")
        if max(len(p.matrix), len(p.matrix[0])) > MAX_MATRIX:
            raise InputValidationError(f"symbolic matrices limited to {MAX_MATRIX}x{MAX_MATRIX}")
        M = sp.Matrix([[parse_expression(c) for c in row] for row in p.matrix])
        res: dict = {"matrix": str(M.tolist()), "latex": sp.latex(M), "shape": list(M.shape)}
        out = Out(res)
        square = M.shape[0] == M.shape[1]
        for op in p.operations:
            if op in ("det", "inverse", "eigenvals", "charpoly", "trace") and not square:
                res[op] = {"error": "requires a square matrix"}
                continue
            try:
                v = _with_budget(_op_matrix, p.timeout_s, op, M)
            except BudgetExceeded as exc:
                res[op] = {"found": False, "message": str(exc)}
                continue
            except ValueError as exc:  # includes NonInvertibleMatrixError
                res[op] = {"error": str(exc)}
                continue
            if op == "eigenvals":
                res[op] = {"values": {str(k): int(m) for k, m in v.items()}, "latex": [sp.latex(k) for k in v]}
            elif op == "rank":
                res[op] = int(v)
            else:
                res[op] = _render(v)
        return out

    @algorithm("substitute", inputs=SubsInputs, capabilities=["substitution", "expression_evaluation"], backend="sympy.subs")
    @_with_assumptions
    def substitute(self, p: SubsInputs, ctx) -> Out:
        """Substitute symbols by expressions (simultaneously), optionally simplify; numeric value if fully bound."""
        e = parse_expression(p.expression)
        subs = {_sym(k): parse_expression(v) for k, v in p.substitutions.items()}
        r = e.subs(subs, simultaneous=True)
        if p.simplify:
            try:
                r = _with_budget(sp.simplify, p.timeout_s, r)
            except BudgetExceeded:
                pass
        res = {"input": str(e), **_render(r), "free_symbols": sorted(str(s) for s in r.free_symbols)}
        if r.is_number:
            v = sp.N(r, 17)
            res["numeric"] = float(v) if v.is_real else str(v)
        return Out(res)

    @algorithm("dimensional_analysis", inputs=DimInputs, capabilities=["dimensional_analysis", "consistency_checking"],
               backend="exact rational exponent algebra over SymPy expression trees",
               assumptions=["Numbers and the constants pi, E are dimensionless",
                            "Transcendental functions (exp, log, sin, ...) require dimensionless arguments"])
    def dimensional_analysis(self, p: DimInputs, ctx) -> Out:
        """Check that every additive term (and both sides of an equation) share the same dimension."""
        reserved = sorted(set(p.dimensions) & {"E", "e", "I", "pi", "oo", "inf"})
        if reserved:
            raise InputValidationError(f"{reserved} are reserved constants in expressions; rename these symbols")
        dims: dict[str, Dim] = {k: {b: Fraction(v).limit_denominator(1000) for b, v in d.items() if v != 0}
                                for k, d in p.dimensions.items()}
        issues: list[str] = []
        unknown: set[str] = set()

        def dim(e: sp.Basic) -> Dim:
            if e.is_Number or e in (sp.pi, sp.E, sp.I):
                return {}
            if e.is_Symbol:
                if e.name not in dims:
                    unknown.add(e.name)
                    return {}
                return dims[e.name]
            if e.is_Mul:
                acc: Dim = {}
                for a in e.args:
                    acc = _dmul(acc, dim(a))
                return acc
            if e.is_Pow:
                b, x = e.args
                dx = dim(x)
                if dx:
                    issues.append(f"exponent '{x}' has dimension {_dim_str(dx)}")
                db = dim(b)
                if not db:
                    return {}
                if not x.is_Rational:
                    issues.append(f"dimensional base '{b}' raised to non-numeric power '{x}'")
                    return {}
                return _dmul({}, db, Fraction(int(x.p), int(x.q)))
            if e.is_Add:
                terms = [(t, dim(t)) for t in e.args]
                ref = terms[0][1]
                for t, d in terms[1:]:
                    if d != ref:
                        issues.append(f"terms '{terms[0][0]}' [{_dim_str(ref)}] and '{t}' [{_dim_str(d)}] differ in dimension")
                return ref
            if isinstance(e, (sp.Abs, sp.Min, sp.Max, sp.floor, sp.ceiling, sp.sign)):
                ds = [dim(a) for a in e.args]
                if any(d != ds[0] for d in ds[1:]):
                    issues.append(f"arguments of {e.func.__name__} differ in dimension")
                return {} if isinstance(e, sp.sign) else ds[0]
            if isinstance(e, sp.Heaviside):
                return {}
            if isinstance(e, sp.Function):
                for a in e.args:
                    d = dim(a)
                    if d:
                        issues.append(f"argument of {e.func.__name__}('{a}') has dimension {_dim_str(d)}; must be dimensionless")
                return {}
            issues.append(f"unsupported construct {type(e).__name__}")
            return {}

        text = p.expression
        sides = None
        if text.count("=") == 1 and not any(t in text for t in ("==", "<=", ">=")):
            lhs, rhs = text.split("=")
            sides = (parse_expression(lhs), parse_expression(rhs))
            dl, dr = dim(sides[0]), dim(sides[1])
            if dl != dr:
                issues.append(f"left side [{_dim_str(dl)}] and right side [{_dim_str(dr)}] differ")
            result_dim = dl
        else:
            e = parse_expression(text)
            result_dim = dim(e)
        if unknown:
            raise InputValidationError(f"no dimensions declared for symbols {sorted(unknown)} (use {{}} for dimensionless)")
        consistent = not issues
        out = Out({"consistent": consistent, "issues": issues, "dimension": {k: float(v) for k, v in result_dim.items()},
                   "dimension_string": _dim_str(result_dim),
                   "latex": (sp.latex(sides[0]) + " = " + sp.latex(sides[1])) if sides else sp.latex(parse_expression(text))})
        out.check("dimensionally_consistent", consistent, issues, severity="warning")
        if sides is None:
            out.warnings.append("SymPy canonicalizes expressions on parsing (e.g. x - x -> 0), so cancelled terms are not checked.")
        return out
