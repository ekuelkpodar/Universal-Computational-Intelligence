"""Training-only preprocessing.

``fit`` takes the rows it may learn from (the outer-training positions, or an inner fold's training
positions) and refuses rows outside the allowed set. The fitted state records the statistics and a
digest of the rows used, so an audit can show that no held-out row influenced it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.serialization import stable_hash
from ucip.evaluation.splits import LeakageError

STEPS = ("impute_mean", "standardize")


def fit(frame, columns: list[str], rows: list[int], steps: list[str], *, allowed_rows: list[int]) -> dict[str, Any]:
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise ValueError(f"unknown preprocessing steps {unknown}; supported: {list(STEPS)}")
    extra = np.setdiff1d(np.asarray(rows, int), np.asarray(allowed_rows, int))
    if extra.size:
        raise LeakageError(f"preprocessing would be fitted on {extra.size} rows outside the allowed training rows")
    sub = frame.iloc[list(rows)]
    stats: dict[str, dict[str, float]] = {}
    for c in columns:
        x = sub[c].to_numpy(float)
        fin = x[np.isfinite(x)]
        mean = float(fin.mean()) if fin.size else 0.0
        sd = float(fin.std()) if fin.size > 1 else 0.0
        stats[c] = {"mean": mean, "std": sd if sd > 0 else 1.0, "n_fit": int(fin.size)}
    state = {"steps": list(steps), "columns": list(columns), "stats": stats, "rows_digest": stable_hash(sorted(rows)),
             "n_rows": len(rows)}
    state["digest"] = stable_hash({k: state[k] for k in ("steps", "columns", "stats", "rows_digest")})
    return state


def transform(state: dict[str, Any], frame) -> Any:
    out = frame.copy()
    for c in state["columns"]:
        x = out[c].to_numpy(float).copy()
        st = state["stats"][c]
        if "impute_mean" in state["steps"]:
            x[~np.isfinite(x)] = st["mean"]
        if "standardize" in state["steps"]:
            x = (x - st["mean"]) / st["std"]
        out[c] = x
    return out
