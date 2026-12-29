"""Leakage-safe split generation and disjointness checks.

Every split is a dict of integer row positions (0-based, into the frame the plan was made for):

* ``outer_train`` / ``outer_test``: the confirmatory split. ``outer_gap`` rows between them are in neither.
* ``inner``: folds inside ``outer_train`` used for model selection only.

Schemes:

* ``rolling_origin``: time-ordered, regular sampling. The outer test is the final block; inner folds
  are rolling origins inside the training block, each with the same declared gap.
* ``elapsed_time``: as rolling_origin, but cut points are placed by elapsed time, not row count
  (for irregularly sampled series).
* ``grouped``: rows sharing an entity id never straddle a split (outer or inner).
* ``iid``: seeded random rows; allowed only with a written justification in the plan.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.errors import InputValidationError


class LeakageError(InputValidationError):
    """A split, feature or preprocessing step would let held-out information into fitting or selection."""


def _check_time(times: np.ndarray) -> None:
    if not np.all(np.isfinite(times)):
        raise InputValidationError("time key contains non-finite values")
    if np.any(np.diff(times) <= 0):
        raise InputValidationError("time key must be strictly increasing (sort and de-duplicate first)")


def _cut_positions(times: np.ndarray, frac: float, by_time: bool) -> int:
    n = times.size
    if by_time:
        cut_t = times[0] + (1 - frac) * (times[-1] - times[0])
        return int(np.searchsorted(times, cut_t, side="right"))
    return int(round(n * (1 - frac)))


def temporal_split(times: Any, *, holdout_fraction: float, gap: int = 0, inner_folds: int = 2,
                   by_time: bool = False, min_train: int = 5, inner_fraction: float = 0.2) -> dict[str, Any]:
    t = np.asarray(times, float)
    _check_time(t)
    n = t.size
    n_train = max(min_train, _cut_positions(t, holdout_fraction, by_time))
    test_start = n_train + gap
    if test_start >= n:
        raise InputValidationError(f"{n} observations leave no held-out future point after {n_train} training points "
                                   f"and a gap of {gap}; collect more data or lower holdout_fraction")
    inner = []
    tr_t = t[:n_train]
    span = tr_t[-1] - tr_t[0]
    b = max(3, int(round(inner_fraction * n_train / max(inner_folds, 1))))  # validation block length (rows)
    for j in range(inner_folds):
        # consecutive validation blocks at the end of the training block; fold j ends (k-1-j) blocks early
        if by_time:
            w = inner_fraction * span / inner_folds
            end_t = tr_t[-1] - (inner_folds - 1 - j) * w
            v_end = int(np.searchsorted(tr_t, end_t, side="right"))
            v_start = int(np.searchsorted(tr_t, end_t - w, side="right"))
        else:
            v_end = n_train - (inner_folds - 1 - j) * b
            v_start = v_end - b
        o = v_start - gap  # this fold trains on rows [0, o)
        if o < min_train or v_start >= v_end:
            continue
        inner.append({"train": list(range(o)), "validation": list(range(v_start, v_end)), "origin": o - 1})
    return {"scheme": "elapsed_time" if by_time else "rolling_origin", "outer_train": list(range(n_train)),
            "outer_test": list(range(test_start, n)), "outer_gap": list(range(n_train, test_start)),
            "origin": n_train - 1, "inner": inner, "n_rows": n}


def grouped_split(entities: Any, *, holdout_fraction: float, inner_folds: int = 3, seed: int = 0) -> dict[str, Any]:
    ent = np.asarray(entities, dtype=object)
    if any(e is None or (isinstance(e, float) and np.isnan(e)) for e in ent):
        raise InputValidationError("entity key has missing values")
    groups = sorted({str(e) for e in ent})
    if len(groups) < 3:
        raise InputValidationError(f"grouped evaluation needs at least 3 entities, got {len(groups)}")
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(groups))
    n_test = max(1, int(round(len(groups) * holdout_fraction)))
    test_g, train_g = set(order[:n_test]), order[n_test:]
    if len(train_g) < 2:
        raise InputValidationError("too few entities left for training and inner validation")
    k = min(inner_folds, len(train_g))
    folds = [set(train_g[i::k]) for i in range(k)]
    s = np.array([str(e) for e in ent])
    inner = [{"train": np.flatnonzero(np.isin(s, list(set(train_g) - f))).tolist(),
              "validation": np.flatnonzero(np.isin(s, list(f))).tolist()} for f in folds]
    return {"scheme": "grouped", "outer_train": np.flatnonzero(np.isin(s, train_g)).tolist(),
            "outer_test": np.flatnonzero(np.isin(s, list(test_g))).tolist(), "outer_gap": [],
            "inner": inner, "n_rows": int(ent.size), "test_entities": sorted(test_g)}


def iid_split(n: int, *, holdout_fraction: float, inner_folds: int = 3, seed: int = 0, min_train: int = 5) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = max(min_train, int(round(n * (1 - holdout_fraction))))
    if n_train >= n:
        raise InputValidationError(f"{n} rows leave no held-out rows after {n_train} training rows")
    tr = idx[:n_train]
    k = max(2, min(inner_folds, n_train // 3))
    folds = [tr[i::k] for i in range(k)]
    inner = [{"train": np.setdiff1d(tr, f).tolist(), "validation": f.tolist()} for f in folds]
    return {"scheme": "iid", "outer_train": tr.tolist(), "outer_test": idx[n_train:].tolist(), "outer_gap": [],
            "inner": inner, "n_rows": int(n)}


def assert_disjoint(split: dict[str, Any], *, times: Any = None, entities: Any = None, gap: int = 0) -> dict[str, Any]:
    """Verify a stored split against the data it is applied to. Raises LeakageError on any violation."""
    tr, te = np.asarray(split["outer_train"], int), np.asarray(split["outer_test"], int)
    report: dict[str, Any] = {"row_overlap": 0, "entity_overlap": [], "time_order": None}
    if np.intersect1d(tr, te).size:
        raise LeakageError(f"outer train and test share {np.intersect1d(tr, te).size} rows")
    for f in split.get("inner", []):
        a, b = np.asarray(f["train"], int), np.asarray(f["validation"], int)
        if np.intersect1d(a, b).size:
            raise LeakageError("an inner fold's train and validation rows overlap")
        if np.intersect1d(np.r_[a, b], te).size:
            raise LeakageError("an inner fold uses outer-test rows")
    if entities is not None:
        s = np.array([str(e) for e in np.asarray(entities, dtype=object)])
        shared = sorted(set(s[tr]) & set(s[te]))
        if shared:
            raise LeakageError(f"entities appear in both outer train and test: {shared[:5]}")
        for f in split.get("inner", []):
            sh = sorted(set(s[f["train"]]) & set(s[f["validation"]]))
            if sh:
                raise LeakageError(f"entities appear in both inner train and validation: {sh[:5]}")
        report["entity_overlap"] = []
    if times is not None and split["scheme"] in ("rolling_origin", "elapsed_time"):
        t = np.asarray(times, float)
        if tr.size and te.size and not t[tr].max() < t[te].min():
            raise LeakageError("outer training rows are not strictly before the outer test rows")
        if tr.size and te.size and te.min() - tr.max() - 1 < gap:
            raise LeakageError(f"declared gap of {gap} rows between training and test is not respected")
        for f in split.get("inner", []):
            if f["train"] and f["validation"] and not t[f["train"]].max() < t[f["validation"]].min():
                raise LeakageError("an inner fold validates on rows that precede its training rows")
        report["time_order"] = "train strictly precedes test"
    return report


def check_features(allowed: list[str], *, targets: list[str], availability_lag: dict[str, float] | None = None,
                   target_derived: list[str] | None = None) -> None:
    """Reject features that are targets, derived from targets, or not available at prediction time."""
    bad = sorted(set(allowed) & set(targets))
    if bad:
        raise LeakageError(f"features include target columns: {bad}")
    bad = sorted(set(allowed) & set(target_derived or []))
    if bad:
        raise LeakageError(f"features derived from the target are not allowed: {bad}")
    late = sorted(f for f, lag in (availability_lag or {}).items() if f in allowed and lag > 0)
    if late:
        raise LeakageError(f"features become available only after the prediction time: {late} "
                           "(lag the feature or drop it)")
