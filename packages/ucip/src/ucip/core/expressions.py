"""Safe parsing of untrusted mathematical expressions.

``sympy.sympify``/``parse_expr`` call Python ``eval`` and must never see untrusted text.
This module parses with :mod:`ast`, accepts only a whitelist of node types, names and
functions, bounds size and exponent magnitude, and builds SymPy objects directly.

Beyond arithmetic and the whitelisted functions it supports, for system-dynamics style models:

* ``if_then_else(condition, a, b)`` (also ``IF_THEN_ELSE``): a ``Piecewise``. The condition may use
  comparisons (``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``) joined by ``and``/``or``/``not``.
* ``MIN``/``MAX`` and the other upper-case Vensim/XMILE spellings of whitelisted functions.
* Lookup (graphical) functions: pass ``lookups={"name": (xs, ys)}`` and call ``name(x)``. The call becomes a
  clamped piecewise-linear interpolation (flat outside ``[xs[0], xs[-1]]``), built as a ``Piecewise`` so it
  stays symbolic, differentiable almost everywhere and compiles to NumPy.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import sympy as sp

from ucip.core.errors import InputValidationError, UnsafeExpressionError

MAX_EXPR_LENGTH = 2000
MAX_NODES = 400
MAX_INT_EXPONENT = 1000
MAX_LOOKUP_POINTS = 1000

_FUNCS: dict[str, Callable[..., Any]] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "atan2": sp.atan2, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "exp": sp.exp, "log": sp.log,
    "ln": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "sign": sp.sign, "floor": sp.floor,
    "ceiling": sp.ceiling, "Min": sp.Min, "Max": sp.Max, "min": sp.Min, "max": sp.Max,
    "erf": sp.erf, "gamma": sp.gamma, "factorial": sp.factorial, "Heaviside": sp.Heaviside,
}
# Upper-case spellings used by Vensim / XMILE.
_FUNCS.update({"MIN": sp.Min, "MAX": sp.Max, "ABS": sp.Abs, "EXP": sp.exp, "LN": sp.log, "SQRT": sp.sqrt,
               "SIN": sp.sin, "COS": sp.cos, "TAN": sp.tan, "SIGN": sp.sign})
_CONDITIONAL = {"if_then_else", "IF_THEN_ELSE"}
_BOOLOPS = {ast.And: sp.And, ast.Or: sp.Or}
_CONSTS: dict[str, Any] = {"pi": sp.pi, "E": sp.E, "e": sp.E, "I": sp.I, "oo": sp.oo, "inf": sp.oo}
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a**b, ast.Mod: lambda a, b: sp.Mod(a, b)}
_CMPOPS = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge, ast.Eq: sp.Eq, ast.NotEq: sp.Ne}


def _identifier_ok(name: str) -> bool:
    return name.isidentifier() and not name.startswith("_") and len(name) <= 40


def check_lookup(name: str, xs: Any, ys: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate a lookup table: 2..MAX_LOOKUP_POINTS finite points with strictly increasing x."""
    x, y = np.asarray(xs, dtype=float).ravel(), np.asarray(ys, dtype=float).ravel()
    if x.size != y.size or not 2 <= x.size <= MAX_LOOKUP_POINTS:
        raise UnsafeExpressionError(f"lookup '{name}': need 2..{MAX_LOOKUP_POINTS} (x, y) points of equal length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise UnsafeExpressionError(f"lookup '{name}': non-finite values")
    if np.any(np.diff(x) <= 0):
        raise UnsafeExpressionError(f"lookup '{name}': x values must be strictly increasing")
    return x, y


def lookup_expression(xs: Any, ys: Any, arg: Any, name: str = "lookup") -> sp.Expr:
    """Clamped piecewise-linear interpolation of the table (xs, ys) at ``arg``, as a SymPy ``Piecewise``."""
    x, y = check_lookup(name, xs, ys)
    X = [sp.Float(v) for v in x]
    Y = [sp.Float(v) for v in y]
    pieces = [(Y[0], arg <= X[0])]
    for i in range(len(X) - 1):
        slope = (Y[i + 1] - Y[i]) / (X[i + 1] - X[i])
        pieces.append((Y[i] + slope * (arg - X[i]), arg <= X[i + 1]))
    pieces.append((Y[-1], True))
    return sp.Piecewise(*pieces)


def parse_expression(text: str, allowed_symbols: Iterable[str] | None = None, *, allow_relational: bool = False,
                     lookups: dict[str, tuple[Any, Any]] | None = None) -> sp.Expr:
    """Parse ``text`` into a SymPy expression without ``eval``.

    ``^`` is accepted as exponentiation. Unknown identifiers become real-valued symbols,
    unless ``allowed_symbols`` is given, in which case others are rejected. ``lookups`` maps
    names to (xs, ys) tables callable as one-argument functions.
    """
    if not isinstance(text, str):
        raise UnsafeExpressionError("expression must be a string")
    if len(text) > MAX_EXPR_LENGTH:
        raise UnsafeExpressionError(f"expression longer than {MAX_EXPR_LENGTH} characters")
    src = text.replace("^", "**").strip()
    if not src:
        raise UnsafeExpressionError("empty expression")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"syntax error: {exc.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise UnsafeExpressionError("expression too complex")
    allowed = set(allowed_symbols) if allowed_symbols is not None else None
    symbols: dict[str, sp.Symbol] = {}
    tables = {}
    for name, (xs, ys) in (lookups or {}).items():
        if not _identifier_ok(name) or name in _FUNCS or name in _CONDITIONAL:
            raise UnsafeExpressionError(f"invalid lookup name '{name}'")
        tables[name] = check_lookup(name, xs, ys)

    def condition(node: ast.AST) -> Any:
        """A boolean condition: comparisons combined with and/or/not."""
        if isinstance(node, ast.BoolOp) and type(node.op) in _BOOLOPS:
            return _BOOLOPS[type(node.op)](*[condition(v) for v in node.values])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return sp.Not(condition(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOPS:
            return _CMPOPS[type(node.ops[0])](build(node.left), build(node.comparators[0]))
        raise UnsafeExpressionError("a condition must be a comparison, optionally combined with and/or/not")

    def build(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return build(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeExpressionError("only numeric literals are allowed")
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
        if isinstance(node, ast.Name):
            n = node.id
            if n in _CONSTS:
                return _CONSTS[n]
            if not _identifier_ok(n):
                raise UnsafeExpressionError(f"invalid identifier '{n}'")
            if allowed is not None and n not in allowed:
                raise UnsafeExpressionError(f"unknown symbol '{n}'; allowed: {sorted(allowed)}")
            return symbols.setdefault(n, sp.Symbol(n, real=True))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = build(node.left), build(node.right)
            if isinstance(node.op, ast.Pow) and right.is_number and abs(complex(right)) > MAX_INT_EXPONENT:
                raise UnsafeExpressionError("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = build(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CONDITIONAL:
            if node.keywords or len(node.args) != 3:
                raise UnsafeExpressionError("if_then_else takes exactly (condition, value_if_true, value_if_false)")
            cond = condition(node.args[0])
            a, b = build(node.args[1]), build(node.args[2])
            if cond is sp.true:
                return a
            if cond is sp.false:
                return b
            return sp.Piecewise((a, cond), (b, True))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in tables:
            if node.keywords or len(node.args) != 1:
                raise UnsafeExpressionError(f"lookup '{node.func.id}' takes exactly one argument")
            xs, ys = tables[node.func.id]
            return lookup_expression(xs, ys, build(node.args[0]), node.func.id)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise UnsafeExpressionError(f"function not allowed: {ast.unparse(node.func)}")
            if node.keywords or len(node.args) > 4:
                raise UnsafeExpressionError("keyword arguments / too many arguments not allowed")
            args = [build(a) for a in node.args]
            if node.func.id == "factorial" and args and args[0].is_number and args[0] > 170:
                raise UnsafeExpressionError("factorial argument too large")
            return _FUNCS[node.func.id](*args)
        if allow_relational and isinstance(node, (ast.Compare, ast.BoolOp)) or (
                allow_relational and isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
            return condition(node)
        raise UnsafeExpressionError(f"syntax not allowed: {type(node).__name__}")

    return build(tree)


def parse_equation(text: str, allowed_symbols: Iterable[str] | None = None) -> sp.Expr:
    """Parse 'lhs = rhs' (or a bare expression meaning expr = 0) into ``lhs - rhs``."""
    if text.count("=") == 1 and "==" not in text and "<=" not in text and ">=" not in text:
        lhs, rhs = text.split("=")
        return parse_expression(lhs, allowed_symbols) - parse_expression(rhs, allowed_symbols)
    return parse_expression(text, allowed_symbols)


def compile_numeric(expr: sp.Expr, variables: list[str]) -> Callable[..., np.ndarray]:
    """Compile a parsed SymPy expression into a NumPy function of ``variables``.

    Safe because the expression tree was built only from whitelisted constructs.
    """
    syms = [sp.Symbol(v, real=True) for v in variables]
    extra = expr.free_symbols - set(syms)
    if extra:
        raise UnsafeExpressionError(f"expression has unbound symbols: {sorted(str(s) for s in extra)}")
    if expr.has(sp.zoo, sp.nan):
        # e.g. a parameter of 0 substituted into a denominator: k/K with K = 0 becomes zoo*k
        raise InputValidationError(f"expression is undefined for the given values (division by zero?): {expr}")
    return sp.lambdify(syms, expr, modules="numpy")


def safe_compare(text: str, variables: dict[str, float]) -> bool:
    """Evaluate a numeric comparison such as ``'r2 > 0.9'`` (used by workflow conditions)."""
    rel = parse_expression(text, allowed_symbols=variables.keys(), allow_relational=True)
    subs = {sp.Symbol(k, real=True): sp.Float(v) for k, v in variables.items()}
    val = rel.subs(subs)
    if val in (sp.true, sp.false):
        return bool(val)
    if isinstance(val, sp.Basic) and val.is_number:
        return bool(val != 0)
    raise UnsafeExpressionError(f"condition did not evaluate to a boolean: {val}")
