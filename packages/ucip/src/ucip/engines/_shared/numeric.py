"""Helpers shared by engine implementations (not an engine)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression

MAX_ELEMENTS = 5_000_000

__all__ = ["MAX_ELEMENTS", "as_array", "downsample", "ode_rhs", "r2_score"]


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


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def downsample(*arrays: np.ndarray, max_points: int = 2000) -> list[np.ndarray]:
    n = len(arrays[0])
    if n <= max_points:
        return list(arrays)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return [np.asarray(a)[idx] for a in arrays]
