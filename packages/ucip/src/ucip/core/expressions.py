"""Safe parsing of untrusted mathematical expressions.

``sympy.sympify``/``parse_expr`` call Python ``eval`` and must never see untrusted text.
This module parses with :mod:`ast`, accepts only a whitelist of node types, names and
functions, bounds size and exponent magnitude, and builds SymPy objects directly.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import sympy as sp

from ucip.core.errors import UnsafeExpressionError

MAX_EXPR_LENGTH = 2000
MAX_NODES = 400
MAX_INT_EXPONENT = 1000

_FUNCS: dict[str, Callable[..., Any]] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "atan2": sp.atan2, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "exp": sp.exp, "log": sp.log,
    "ln": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "sign": sp.sign, "floor": sp.floor,
    "ceiling": sp.ceiling, "Min": sp.Min, "Max": sp.Max, "min": sp.Min, "max": sp.Max,
    "erf": sp.erf, "gamma": sp.gamma, "factorial": sp.factorial, "Heaviside": sp.Heaviside,
}
_CONSTS: dict[str, Any] = {"pi": sp.pi, "E": sp.E, "e": sp.E, "I": sp.I, "oo": sp.oo, "inf": sp.oo}
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a**b, ast.Mod: lambda a, b: sp.Mod(a, b)}
_CMPOPS = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge, ast.Eq: sp.Eq, ast.NotEq: sp.Ne}


def _identifier_ok(name: str) -> bool:
    return name.isidentifier() and not name.startswith("_") and len(name) <= 40


def parse_expression(text: str, allowed_symbols: Iterable[str] | None = None, *, allow_relational: bool = False) -> sp.Expr:
    """Parse ``text`` into a SymPy expression without ``eval``.

    ``^`` is accepted as exponentiation. Unknown identifiers become real-valued symbols,
    unless ``allowed_symbols`` is given, in which case others are rejected.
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
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise UnsafeExpressionError(f"function not allowed: {ast.unparse(node.func)}")
            if node.keywords or len(node.args) > 4:
                raise UnsafeExpressionError("keyword arguments / too many arguments not allowed")
            args = [build(a) for a in node.args]
            if node.func.id == "factorial" and args and args[0].is_number and args[0] > 170:
                raise UnsafeExpressionError("factorial argument too large")
            return _FUNCS[node.func.id](*args)
        if allow_relational and isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMPOPS:
            return _CMPOPS[type(node.ops[0])](build(node.left), build(node.comparators[0]))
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
