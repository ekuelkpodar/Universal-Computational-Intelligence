"""Helpers shared by engine implementations (not an engine)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression

MAX_ELEMENTS = 5_000_000

__all__ = ["MAX_ELEMENTS", "as_array", "downsample", "ode_jacobian", "ode_rhs", "r2_score"]


def as_array(x: Any, name: str = "array", ndim: int | None = None, finite: bool = True) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{name}: not numeric ({exc})") from None
    if a.size > MAX_ELEMENTS:
        raise InputValidationError(f"{name}: too large ({a.size} elements > {MAX_ELEMENTS}); use artifact storage")
    if ndim is not None and a.ndim != ndim:
        raise InputValidationError(f"{name}: expected {ndim}-D array, got shape {a.shape}")
    if finite and a.size and not np.all(np.isfinite(a)):
        raise InputValidationError(f"{name}: contains NaN or infinite values")
    return a


def ode_rhs(equations: dict[str, str], state_vars: list[str], params: dict[str, float], time_var: str = "t"):
    """Compile a dict of safe expressions into f(t, y) for scipy.integrate.solve_ivp."""
    names = [time_var, *state_vars, *params.keys()]
    funcs = []
    for v in state_vars:
        if v not in equations:
            raise InputValidationError(f"missing equation for state variable '{v}'")
        expr = parse_expression(equations[v], allowed_symbols=names)
        funcs.append(compile_numeric(expr, names))
    pvals = list(params.values())

    def f(t: float, y: np.ndarray) -> np.ndarray:
        args = [t, *y, *pvals]
        shape = np.broadcast(t, *y).shape if len(y) else np.shape(t)
        return np.array([np.broadcast_to(np.asarray(fn(*args), dtype=float), shape) for fn in funcs], dtype=float)

    return f


def ode_structure(equations: dict[str, str], state_vars: list[str], params: dict[str, float],
                  time_var: str = "t") -> np.ndarray:
    """Structural Jacobian pattern: S[i, j] = 1 when state j appears in the RHS of state i.

    A superset of the non-zero entries of df/dy (a symbol that appears can still have zero derivative)."""
    names = [time_var, *state_vars, *params.keys()]
    idx = {v: k for k, v in enumerate(state_vars)}
    S = np.zeros((len(state_vars), len(state_vars)), dtype=np.int8)
    for i, v in enumerate(state_vars):
        expr = parse_expression(equations[v], allowed_symbols=names)
        for sym in expr.free_symbols:
            j = idx.get(str(sym))
            if j is not None:
                S[i, j] = 1
    return S


def ode_jacobian(equations: dict[str, str], state_vars: list[str], params: dict[str, float], time_var: str = "t"):
    """Exact Jacobian df_i/dy_j of the same safe expressions, by symbolic differentiation, as J(t, y) -> (n, n).

    Refused (InputValidationError) when an expression cannot be differentiated in closed form, e.g. a lookup table."""
    import sympy as sp

    names = [time_var, *state_vars, *params.keys()]
    syms = [sp.Symbol(v, real=True) for v in state_vars]
    entries = []
    for v in state_vars:
        expr = parse_expression(equations[v], allowed_symbols=names)
        row = []
        for s in syms:
            d = sp.diff(expr, s)
            if d.has(sp.Derivative) or d.has(sp.Subs):
                raise InputValidationError(f"jacobian='symbolic': d({v})/d({s}) has no closed form; use "
                                           "jacobian='finite_difference'")
            row.append(compile_numeric(d, names))
        entries.append(row)
    pvals = list(params.values())
    n = len(state_vars)

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        args = [t, *y, *pvals]
        J = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                J[i, j] = float(entries[i][j](*args))
        return J

    return jac


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def downsample(*arrays: np.ndarray, max_points: int = 2000) -> list[np.ndarray]:
    """Reduce aligned arrays to at most ``max_points`` rows for display.

    One array (a sample for a histogram or box plot): uniform stride, which keeps the sample unbiased.
    Several arrays (an x axis followed by series): per bucket, the minimum, the maximum and the first missing (NaN)
    sample of every series, plus the first and last row, so peaks, troughs and gaps all survive. Rows stay in their
    original order."""
    n = len(arrays[0])
    if n <= max_points:
        return list(arrays)
    if len(arrays) == 1:
        idx = np.linspace(0, n - 1, max_points).astype(int)
        return [np.asarray(arrays[0])[idx]]
    series = [np.asarray(a, dtype=float) for a in arrays[1:]]
    per_bucket = 3 * len(series)
    k = max(1, (max_points - 2) // per_bucket)
    edges = np.linspace(0, n, k + 1).astype(int)
    keep = {0, n - 1}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi <= lo:
            continue
        for y in series:
            seg = y[lo:hi]
            nan = np.isnan(seg)
            if nan.any():
                keep.add(int(lo + np.argmax(nan)))  # keep a gap visible
            if nan.all():
                continue
            keep.add(int(lo + np.nanargmin(seg)))
            keep.add(int(lo + np.nanargmax(seg)))
    idx = np.array(sorted(keep))[:max_points] if len(keep) > max_points else np.array(sorted(keep))
    return [np.asarray(a)[idx] for a in arrays]
