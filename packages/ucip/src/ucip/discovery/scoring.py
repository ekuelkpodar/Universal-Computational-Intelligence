"""Held-out scoring for discovery candidates (scoring policy ``ucip.scoring/2``).

Policy 2 corrects a defect in the original (``ucip.scoring/1``, now *legacy*) dynamics scorer, which
scored the training endpoint, the ODE initial condition and therefore a zero-residual point, as if
it were a held-out observation. That inflated R² and deflated RMSE.

Under policy 2:

* The training endpoint stays the ODE initial condition but is recorded separately as the
  *forecast origin*; it is never scored.
* One ordered index set, the strictly future observations ``n_train .. n-1``, is shared by the
  candidate predictions, the persistence baseline, residuals, metrics, plots, stored predictions and
  exports.
* Native-unit errors are kept per state. Cross-state aggregation uses training-only scales (or scales
  the caller declares), never raw sums of different units.
* Undefined diagnostics are ``None`` (JSON null) with a machine-readable ``reason``. A missing
  diagnostic is never treated as a pass.
* Residual dependence is checked per state, at every lag up to a declared maximum, in both signs.

Static relationship scoring (random IID split of rows) is unchanged between the two policies.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ucip.core.errors import InputValidationError

SCORING_POLICY = "ucip.scoring/2"
LEGACY_SCORING_POLICY = "ucip.scoring/1"

#: Declared parameters of policy 2. Stored in every investigation so a reader can see the exact rules.
POLICY_2 = {
    "id": SCORING_POLICY,
    "dynamics_scored_indices": "strictly future observations n_train..n-1; the training endpoint is the forecast origin "
                               "(initial condition) and is not scored",
    "aggregate_error": "single state: native RMSE; several states: mean over states of RMSE / training-only standard "
                       "deviation (or a declared per-state scale)",
    "r2": "per state, about the mean of the scored observations; undefined for constant targets or fewer than 2 points",
    "residual_dependence": {"statistic": "sample autocorrelation of residuals, per state",
                            "lags": "1..max_lag, max_lag = min(5, max(1, n_scored // 10)); a lag is used only when "
                                    "at least 4 residual pairs exist",
                            "fail_if": "|autocorrelation| >= 0.8 at any used lag, either sign"},
    "relationship": "unchanged from policy 1 (random row split, native units)",
}

RESIDUAL_DEPENDENCE_LIMIT = 0.8
MAX_LAG = 5
MIN_PAIRS = 4


@dataclass(frozen=True)
class ForecastSplit:
    """Positions (0-based, in time order) of the forecast origin and of the scored future points."""

    origin: int
    future: tuple[int, ...]
    times: tuple[float, ...]

    @property
    def origin_time(self) -> float:
        return self.times[self.origin]

    @property
    def future_times(self) -> list[float]:
        return [self.times[i] for i in self.future]

    @property
    def solver_times(self) -> list[float]:
        """Times the solver must report: the origin (initial condition) followed by every future point."""
        return [self.times[self.origin], *self.future_times]


def forecast_split(times: Any, n_train: int) -> ForecastSplit:
    """Validate a time axis and return the origin and strictly-future index set.

    Raises InputValidationError for non-finite, unordered or duplicated timestamps, or when the split
    leaves no future observation.
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1:
        raise InputValidationError(f"time column must be one-dimensional, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise InputValidationError("time column contains non-finite values")
    dt = np.diff(t)
    if np.any(dt == 0):
        dup = sorted({float(x) for x in t[1:][dt == 0]})[:5]
        raise InputValidationError(f"time column has duplicate timestamps (e.g. {dup}); aggregate or de-duplicate them "
                                   "before fitting dynamics")
    if np.any(dt < 0):
        raise InputValidationError("time column is not increasing")
    n = t.size
    if n_train < 2:
        raise InputValidationError(f"need at least 2 training observations, got {n_train}")
    if n_train >= n:
        raise InputValidationError(f"{n} observations leave no held-out future point after {n_train} training points; "
                                   "collect more data or lower holdout_fraction")
    return ForecastSplit(origin=n_train - 1, future=tuple(range(n_train, n)), times=tuple(float(x) for x in t))


# ----------------------------------------------------------------- diagnostics
def _nan_safe(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def r2_score(y: np.ndarray, yh: np.ndarray) -> tuple[float | None, str | None]:
    if y.size < 2:
        return None, "too_few_points"
    ss = float(np.sum((y - y.mean()) ** 2))
    if ss == 0.0:
        return None, "constant_target"
    return 1.0 - float(np.sum((y - yh) ** 2)) / ss, None


def residual_dependence(r: np.ndarray, *, limit: float = RESIDUAL_DEPENDENCE_LIMIT) -> dict[str, Any]:
    """Autocorrelation of one state's residuals at every justified lag, in both signs.

    status is ``passed``, ``failed``, ``inapplicable`` (residuals identically zero: nothing left to
    explain) or ``unavailable`` (too few points, or every lagged slice has zero variance).
    """
    n = int(r.size)
    max_lag = min(MAX_LAG, max(1, n // 10))
    lags = []
    for k in range(1, max_lag + 1):
        if n - k < MIN_PAIRS:
            lags.append({"lag": k, "value": None, "reason": "too_few_pairs"})
            continue
        a, b = r[:-k], r[k:]
        if np.ptp(a) == 0 or np.ptp(b) == 0:  # exact: std of a repeated 0.1 is ~1e-17
            lags.append({"lag": k, "value": None, "reason": "zero_variance_lagged_slice"})
            continue
        lags.append({"lag": k, "value": float(np.corrcoef(a, b)[0, 1]), "reason": None})
    used = [x for x in lags if x["value"] is not None]
    out: dict[str, Any] = {"lags": lags, "limit": limit, "max_lag": max_lag}
    if n and np.all(r == 0):
        return {**out, "status": "inapplicable", "reason": "zero_residuals", "max_abs": None, "max_abs_lag": None}
    if not used:
        reasons = sorted({x["reason"] for x in lags})
        return {**out, "status": "unavailable", "reason": reasons[0] if len(reasons) == 1 else ",".join(reasons),
                "max_abs": None, "max_abs_lag": None}
    worst = min(used, key=lambda x: (-round(abs(x["value"]), 12), x["lag"]))  # ties go to the shortest lag
    return {**out, "status": "failed" if abs(worst["value"]) >= limit else "passed", "reason": None,
            "max_abs": abs(worst["value"]), "max_abs_lag": worst["lag"], "sign": "positive" if worst["value"] > 0 else "negative"}


def training_scales(train: dict[str, np.ndarray], declared: dict[str, float] | None = None) -> dict[str, dict[str, Any]]:
    """Per-state scales for cross-state aggregation: declared value if given, else training-only std (ddof 0)."""
    out = {}
    for s, x in train.items():
        if declared and s in declared:
            v = float(declared[s])
            out[s] = {"value": v if v > 0 else None, "source": "declared", "reason": None if v > 0 else "non_positive_declared_scale"}
            continue
        x = np.asarray(x, float)
        sd = float(np.std(x)) if x.size else 0.0
        out[s] = {"value": sd if sd > 0 else None, "source": "training_std", "reason": None if sd > 0 else "zero_training_variance"}
    return out


def score_dynamics(observed: dict[str, Any], predicted: dict[str, Any], scales: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score one candidate on the future index set. Inputs are aligned arrays per state (same order, same length)."""
    states = list(observed)
    per_state: dict[str, Any] = {}
    for s in states:
        y = np.asarray(observed[s], float)
        yh = np.asarray(predicted[s], float)
        if y.shape != yh.shape:
            raise InputValidationError(f"prediction for {s} has shape {yh.shape}, observations {y.shape}")
        if not np.all(np.isfinite(yh)):
            raise InputValidationError(f"prediction for {s} contains non-finite values")
        r = y - yh
        r2, r2_reason = r2_score(y, yh)
        per_state[s] = {"rmse": float(np.sqrt(np.mean(r ** 2))), "mae": float(np.mean(np.abs(r))), "r2": r2,
                        "r2_reason": r2_reason, "n": int(y.size), "residual_dependence": residual_dependence(r)}
    out: dict[str, Any] = {"per_state": per_state, "n_scored": int(next(iter(per_state.values()))["n"]) if per_state else 0,
                           "scoring_policy": SCORING_POLICY}
    if len(states) == 1:
        out["holdout_rmse"] = per_state[states[0]]["rmse"]
        out["holdout_rmse_reason"] = None
        out["ranking_metric"] = "holdout_rmse"
    else:
        out["holdout_rmse"] = None
        out["holdout_rmse_reason"] = "multiple_states: native RMSE is per state; see per_state and holdout_nrmse"
        out["ranking_metric"] = "holdout_nrmse"
    missing = [s for s in states if scales.get(s, {}).get("value") is None]
    if missing:
        out["holdout_nrmse"], out["holdout_nrmse_reason"] = None, f"no_scale_for:{','.join(missing)}"
    else:
        out["holdout_nrmse"] = float(np.mean([per_state[s]["rmse"] / scales[s]["value"] for s in states]))
        out["holdout_nrmse_reason"] = None
    out["scales"] = {s: scales.get(s) for s in states}
    r2s = [per_state[s]["r2"] for s in states]
    if all(v is not None for v in r2s):
        out["holdout_r2"], out["holdout_r2_reason"] = float(np.mean(r2s)), None
    else:
        out["holdout_r2"] = None
        out["holdout_r2_reason"] = ";".join(f"{s}:{per_state[s]['r2_reason']}" for s in states if per_state[s]["r2"] is None)
    out["ranking_score"] = out[out["ranking_metric"]]
    out["residual_dependence"] = _combine_dependence({s: per_state[s]["residual_dependence"] for s in states})
    # legacy field kept for readers of policy-1 records: the worst lag-1 value by magnitude, sign preserved
    lag1 = [d["lags"][0]["value"] for d in (per_state[s]["residual_dependence"] for s in states)
            if d["lags"] and d["lags"][0]["value"] is not None]
    out["residual_lag1_autocorr"] = max(lag1, key=abs) if lag1 else None
    return out


def _combine_dependence(per: dict[str, dict[str, Any]]) -> dict[str, Any]:
    statuses = {s: d["status"] for s, d in per.items()}
    if any(v == "failed" for v in statuses.values()):
        status = "failed"
    elif any(v == "unavailable" for v in statuses.values()):
        status = "unavailable"
    elif all(v == "inapplicable" for v in statuses.values()):
        status = "inapplicable"
    else:
        status = "passed"
    return {"status": status, "per_state": statuses,
            "failing_states": sorted(s for s, v in statuses.items() if v == "failed"),
            "unavailable_states": sorted(s for s, v in statuses.items() if v == "unavailable")}


def skill(candidate_score: float | None, baseline_score: float | None) -> tuple[float | None, str | None]:
    if candidate_score is None:
        return None, "candidate_score_unavailable"
    if baseline_score is None:
        return None, "baseline_score_unavailable"
    if baseline_score == 0:
        return None, "zero_baseline_error"
    return 1.0 - candidate_score / baseline_score, None


def per_state_skill(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for s, v in (cand.get("per_state") or {}).items():
        b = (base.get("per_state") or {}).get(s)
        val, reason = skill(v["rmse"], b["rmse"] if b else None)
        out[s] = {"value": val, "reason": reason}
    return out


# --------------------------------------------------------- full-resolution evidence
def evidence_payload(holdout_full: dict[str, Any], predictions: dict[str, dict[str, list[float]]]) -> bytes:
    """Canonical JSON for the full-resolution held-out evidence (before any chart downsampling)."""
    body = {"scoring_policy": SCORING_POLICY, "holdout": holdout_full, "predictions": predictions}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def recompute_from_evidence(payload: bytes, validations: dict[str, dict[str, Any]], *, rel: float = 1e-9) -> dict[str, Any]:
    """Recompute every candidate's aggregate score from full-resolution evidence and compare with the record.

    Returns {"agrees": bool, "checked": n, "mismatches": [...] , "sha256": ...}.
    """
    body = json.loads(payload)
    ho = body["holdout"]
    scales = ho.get("scales") or {}
    mismatches, checked = [], 0
    for name, pred in body["predictions"].items():
        v = validations.get(name)
        if not v or v.get("ranking_score") is None:
            continue
        if ho.get("objective") == "relationship":
            tgt = ho["variables"][0]
            y, yh = np.asarray(ho["observed"][tgt], float), np.asarray(pred[tgt], float)
            got = float(np.sqrt(np.mean((y - yh) ** 2)))
        else:
            got = score_dynamics({s: ho["observed"][s] for s in ho["variables"]}, pred, scales)["ranking_score"]
        checked += 1
        want = v["ranking_score"]
        if got is None or not math.isclose(got, want, rel_tol=rel, abs_tol=1e-12):
            mismatches.append({"candidate": name, "recorded": want, "recomputed": got})
    return {"agrees": not mismatches, "checked": checked, "mismatches": mismatches,
            "sha256": hashlib.sha256(payload).hexdigest()}


def json_safe(x: Any) -> Any:
    """Replace NaN/inf with None recursively (JSON has no NaN)."""
    if isinstance(x, float):
        return _nan_safe(x)
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


# ----------------------------------------------------------------- status rule
def meets_support_criteria(v: dict[str, Any]) -> bool:
    """Policy-2 held-out criteria. A missing diagnostic is not a pass."""
    sk, r2 = v.get("skill_vs_baseline"), v.get("holdout_r2")
    dep = (v.get("residual_dependence") or {}).get("status")
    return sk is not None and sk > 0.5 and r2 is not None and r2 > 0.8 and dep in ("passed", "inapplicable")


def status_under_policy(v: dict[str, Any]) -> str:
    if meets_support_criteria(v) and v.get("robust_to_1pct_noise") is not False:
        return "provisionally_supported"
    sk = v.get("skill_vs_baseline")
    return "contradicted" if sk is not None and sk <= 0 else "inconclusive"
