"""Conversion of scientific Python objects into JSON-safe structures, and stable hashing."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from enum import Enum
from typing import Any

import numpy as np


def to_jsonable(obj: Any, _depth: int = 0) -> Any:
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
        return to_jsonable(float(obj))
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, complex) or isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"real": to_jsonable(obj.real, d), "imag": to_jsonable(obj.imag, d)}
        return [to_jsonable(x, d) for x in obj.tolist()] if obj.dtype == object else _clean_list(obj.tolist())
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "model_dump"):
        return to_jsonable(obj.model_dump(mode="json"), d)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, d) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(x, d) for x in obj]
    try:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            return {"columns": [str(c) for c in obj.columns], "data": to_jsonable(obj.to_numpy().tolist(), d)}
        if isinstance(obj, pd.Series):
            return to_jsonable(obj.to_list(), d)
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
