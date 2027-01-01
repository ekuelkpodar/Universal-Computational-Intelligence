"""Scoring policy 2: edge cases, undefined diagnostics and residual dependence (hand-computed oracles)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from ucip.core.errors import InputValidationError
from ucip.discovery import scoring


def _scales(**kw):
    return {k: {"value": v, "source": "declared", "reason": None} for k, v in kw.items()}


# ------------------------------------------------------------------ time axis
def test_split_keeps_origin_separate_and_first_future_point():
    sp = scoring.forecast_split([0, 1, 2, 3, 4], n_train=3)
    assert sp.origin == 2 and sp.future == (3, 4)
    assert sp.solver_times == [2.0, 3.0, 4.0] and sp.future_times == [3.0, 4.0]


@pytest.mark.parametrize("times,msg", [([0, 1, 1, 2, 3], "duplicate"), ([0, 2, 1, 3, 4], "not increasing"),
                                       ([0, 1, float("nan"), 3, 4], "non-finite"), ([0, 1, 2], "no held-out")])
def test_split_rejects_bad_time_axes(times, msg):
    with pytest.raises(InputValidationError, match=msg):
        scoring.forecast_split(times, n_train=3)


def test_irregular_times_are_kept_exactly():
    sp = scoring.forecast_split([0, 0.5, 2, 2.1, 9], n_train=3)
    assert sp.solver_times == [2.0, 2.1, 9.0]


# ---------------------------------------------------------------- diagnostics
def test_constant_target_has_null_r2_with_reason():
    out = scoring.score_dynamics({"x": [5.0, 5, 5, 5]}, {"x": [5.0, 5, 5, 4]}, _scales(x=1.0))
    assert out["per_state"]["x"]["r2"] is None and out["per_state"]["x"]["r2_reason"] == "constant_target"
    assert out["holdout_r2"] is None and "constant_target" in out["holdout_r2_reason"]
    assert out["holdout_rmse"] == pytest.approx(0.5)


def test_single_future_point():
    out = scoring.score_dynamics({"x": [3.0]}, {"x": [1.0]}, _scales(x=1.0))
    assert out["holdout_rmse"] == 2.0 and out["holdout_r2"] is None
    assert out["per_state"]["x"]["r2_reason"] == "too_few_points"
    assert out["residual_dependence"]["status"] == "unavailable"


def test_perfect_prediction_is_inapplicable_not_passed_or_failed():
    y = [1.0, 2, 4, 8, 16, 32]
    out = scoring.score_dynamics({"x": y}, {"x": y}, _scales(x=1.0))
    assert out["holdout_rmse"] == 0.0 and out["holdout_r2"] == 1.0
    assert out["residual_dependence"]["status"] == "inapplicable"
    assert out["per_state"]["x"]["residual_dependence"]["reason"] == "zero_residuals"


def test_zero_baseline_error_gives_null_skill():
    assert scoring.skill(0.0, 0.0) == (None, "zero_baseline_error")
    assert scoring.skill(1.0, None) == (None, "baseline_score_unavailable")
    assert scoring.skill(1.0, 4.0) == (0.75, None)


def test_missing_scale_blocks_aggregate_but_keeps_native_errors():
    sc = scoring.training_scales({"a": np.zeros(5), "b": np.arange(5.0)})
    assert sc["a"]["value"] is None and sc["a"]["reason"] == "zero_training_variance"
    out = scoring.score_dynamics({"a": [1.0, 2], "b": [1.0, 2]}, {"a": [0.0, 0], "b": [1.0, 2]}, sc)
    assert out["holdout_nrmse"] is None and out["holdout_nrmse_reason"] == "no_scale_for:a"
    assert out["per_state"]["a"]["rmse"] == pytest.approx(math.sqrt(2.5))
    assert out["ranking_score"] is None and out["holdout_rmse"] is None


def test_non_finite_or_misaligned_predictions_are_rejected():
    with pytest.raises(InputValidationError, match="non-finite"):
        scoring.score_dynamics({"x": [1.0, 2]}, {"x": [1.0, float("inf")]}, _scales(x=1.0))
    with pytest.raises(InputValidationError, match="shape"):
        scoring.score_dynamics({"x": [1.0, 2]}, {"x": [1.0]}, _scales(x=1.0))


def test_json_safety_of_full_result():
    out = scoring.score_dynamics({"x": [5.0, 5, 5]}, {"x": [5.0, 5, 6]}, _scales(x=1.0))
    json.dumps(out, allow_nan=False)  # raises if any NaN/inf escaped


# ---------------------------------------------------------- residual dependence
def test_alternating_residuals_fail_with_negative_sign():
    r = np.array([1.0, -1] * 20)
    d = scoring.residual_dependence(r)
    assert d["status"] == "failed" and d["sign"] == "negative" and d["max_abs"] == pytest.approx(1.0)


def test_opposing_correlations_are_not_averaged_away():
    """State a has strongly positive, state b strongly negative lag-1 residual correlation; the legacy
    scorer averaged the two lag-1 values (about 0) and passed both."""
    n = 40
    t = np.arange(n, dtype=float)
    ya = np.sin(t / 6.0)  # smooth -> positive autocorrelation of residuals against a zero forecast
    yb = np.array([1.0, -1] * (n // 2))
    out = scoring.score_dynamics({"a": ya, "b": yb}, {"a": np.zeros(n), "b": np.zeros(n)}, _scales(a=1.0, b=1.0))
    ps = out["per_state"]
    assert ps["a"]["residual_dependence"]["sign"] == "positive"
    assert ps["b"]["residual_dependence"]["sign"] == "negative"
    assert out["residual_dependence"]["status"] == "failed"
    assert out["residual_dependence"]["failing_states"] == ["a", "b"]
    legacy_mean = np.mean([np.corrcoef(ya[:-1], ya[1:])[0, 1], np.corrcoef(yb[:-1], yb[1:])[0, 1]])
    assert abs(legacy_mean) < 0.8  # what the legacy check saw


def test_dependence_at_a_later_lag_is_detected():
    # period-2 at lag 2 only: lag-1 correlation near zero, lag-2 correlation +1
    r = np.array([1.0, 1, -1, -1] * 15)
    d = scoring.residual_dependence(r)
    vals = {x["lag"]: x["value"] for x in d["lags"]}
    assert abs(vals[1]) < 0.1 and vals[2] < -0.9
    assert d["status"] == "failed" and d["max_abs_lag"] == 2


def test_zero_variance_lagged_slice_is_reported():
    r = np.array([0.0, 0, 0, 0, 0, 1])
    lag1 = scoring.residual_dependence(r)["lags"][0]
    assert lag1["value"] is None and lag1["reason"] == "zero_variance_lagged_slice"


def test_white_noise_passes():
    r = np.random.default_rng(0).normal(size=200)
    assert scoring.residual_dependence(r)["status"] == "passed"


# ----------------------------------------------------------------- unit changes
def test_unit_conversion_preserves_native_errors_and_aggregate():
    rng = np.random.default_rng(1)
    tr = {"a": rng.normal(size=30), "b": rng.normal(size=30)}
    obs = {"a": rng.normal(size=10), "b": rng.normal(size=10)}
    pred = {"a": obs["a"] + 0.1, "b": obs["b"] - 0.2}
    base = scoring.score_dynamics(obs, pred, scoring.training_scales(tr))
    k = 1000.0  # e.g. b converted from kilometres to metres
    tr2, obs2, pred2 = ({**x, "b": x["b"] * k} for x in (tr, obs, pred))
    conv = scoring.score_dynamics(obs2, pred2, scoring.training_scales(tr2))
    assert conv["per_state"]["b"]["rmse"] == pytest.approx(base["per_state"]["b"]["rmse"] * k)
    assert conv["per_state"]["a"]["rmse"] == pytest.approx(base["per_state"]["a"]["rmse"])
    assert conv["holdout_nrmse"] == pytest.approx(base["holdout_nrmse"], rel=1e-12)
    assert conv["holdout_r2"] == pytest.approx(base["holdout_r2"], rel=1e-12)


def test_declared_scales_override_training_std():
    sc = scoring.training_scales({"a": np.arange(5.0)}, {"a": 2.0})
    assert sc["a"] == {"value": 2.0, "source": "declared", "reason": None}


# ---------------------------------------------------------------- evidence
def test_full_resolution_recomputation_detects_tampering():
    obs = {"x": [1.0, 2, 3, 4]}
    pred = {"x": [1.0, 2, 3, 5]}
    v = scoring.score_dynamics(obs, pred, _scales(x=1.0))
    full = {"objective": "dynamics", "x": [1, 2, 3, 4], "variables": ["x"], "observed": obs, "scales": _scales(x=1.0)}
    payload = scoring.evidence_payload(full, {"0:c": pred})
    assert scoring.recompute_from_evidence(payload, {"0:c": v})["agrees"]
    bad = {**v, "ranking_score": v["ranking_score"] * 0.9}
    chk = scoring.recompute_from_evidence(payload, {"0:c": bad})
    assert not chk["agrees"] and chk["mismatches"][0]["candidate"] == "0:c"
