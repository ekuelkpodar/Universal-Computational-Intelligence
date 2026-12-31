"""Conversion of scientific Python objects into JSON-safe structures, and stable hashing."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from datetime import date, datetime
from enum import Enum
from typing import Any

import numpy as np

MAX_OUTPUT_ELEMENTS = int(os.environ.get("UCIP_MAX_OUTPUT_ELEMENTS", "1000000"))
SUMMARY_SAMPLE_ELEMENTS = 1000

LargeArrayHandler = Callable[[np.ndarray, str], Any]


def array_summary(arr: np.ndarray, path: str = "") -> dict[str, Any]:
    """Deterministic description of an array too large to inline: shape, dtype, statistics and a strided sample.

    The sample takes every ``sample_stride``-th entry along axis 0 and is labelled as such; it is not the data."""
    a = np.asarray(arr)
    out: dict[str, Any] = {"$large_array": True, "path": path, "shape": list(a.shape), "dtype": str(a.dtype),
                           "n_elements": int(a.size)}
    if a.size and np.issubdtype(a.dtype, np.number) and not np.iscomplexobj(a):
        finite = a[np.isfinite(a)] if np.issubdtype(a.dtype, np.floating) else a.reshape(-1)
        out["stats"] = {"n_finite": int(finite.size), "n_nan": int(np.isnan(a).sum()) if np.issubdtype(a.dtype, np.floating) else 0}
        if finite.size:
            out["stats"].update(min=float(finite.min()), max=float(finite.max()), mean=float(finite.mean()),
                                std=float(finite.std()))
    row = int(np.prod(a.shape[1:])) if a.ndim > 1 else 1
    if a.ndim and a.shape[0] and row <= SUMMARY_SAMPLE_ELEMENTS:
        stride = max(1, math.ceil(a.shape[0] / max(1, SUMMARY_SAMPLE_ELEMENTS // row)))
        out["sample_stride"] = stride
        out["sample"] = _clean_list(a[::stride].real.tolist() if np.iscomplexobj(a) else a[::stride].tolist())
    return out


def to_jsonable(obj: Any, _depth: int = 0, *, max_elements: int | None = None,
                on_large: LargeArrayHandler | None = None) -> Any:
    """Convert ``obj`` into JSON-safe structures.

    With ``max_elements``, NumPy arrays larger than that are not inlined: ``on_large(array, path)`` decides what
    replaces them (the engine stores them as artifacts); without a handler they become :func:`array_summary`.
    """
    if max_elements is None:
        return _convert(obj, _depth, None, None, "")
    return _convert(obj, _depth, max_elements, on_large or (lambda a, path: array_summary(a, path)), "")


def _convert(obj: Any, _depth: int, limit: int | None, on_large: LargeArrayHandler | None, path: str) -> Any:
    if _depth > 60:
        raise ValueError("object nesting too deep to serialize")
    d = _depth + 1
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else (None if math.isnan(obj) else ("Infinity" if obj > 0 else "-Infinity"))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _convert(float(obj), d, None, None, path)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, complex) or isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        if limit is not None and on_large is not None and obj.dtype != object and obj.size > limit:
            return on_large(obj, path)
        if np.iscomplexobj(obj):
            return {"real": _convert(obj.real, d, limit, on_large, path), "imag": _convert(obj.imag, d, limit, on_large, path)}
        return [_convert(x, d, limit, on_large, path) for x in obj.tolist()] if obj.dtype == object else _clean_list(obj.tolist())
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "model_dump"):
        return _convert(obj.model_dump(mode="json"), d, limit, on_large, path)
    if isinstance(obj, dict):
        return {str(k): _convert(v, d, limit, on_large, f"{path}.{k}" if path else str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_convert(x, d, limit, on_large, f"{path}[{i}]") for i, x in enumerate(obj)]
    try:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            return {"columns": [str(c) for c in obj.columns], "data": _convert(obj.to_numpy().tolist(), d, limit, on_large, path)}
        if isinstance(obj, pd.Series):
            return _convert(obj.to_list(), d, limit, on_large, path)
    except ImportError:  # pragma: no cover
        pass
    try:
        import sympy

        if isinstance(obj, sympy.Basic):
            return str(obj)
    except ImportError:  # pragma: no cover
        pass
    return str(obj)


def _clean_list(x: Any) -> Any:
    if isinstance(x, list):
        return [_clean_list(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else ("Infinity" if x > 0 else "-Infinity")
    return x


def stable_hash(obj: Any) -> str:
    payload = json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def ordered_hash(obj: Any) -> str:
    """Like :func:`stable_hash` but keeps the order of object keys. Use it for request inputs: algorithms read
    key order (the variable order of a VAR, which sets its Cholesky ordering; the order in which a Monte Carlo
    assigns draws to variables), so {"x": .., "y": ..} and {"y": .., "x": ..} are different requests and must
    not share a cache entry or an input hash."""
    payload = json.dumps(to_jsonable(obj), sort_keys=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()
