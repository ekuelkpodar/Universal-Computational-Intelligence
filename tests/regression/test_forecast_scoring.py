"""M1 regression: dynamics candidates are scored on strictly future observations only.

The fixture is independent of model fitting: a fixed candidate whose solver output (including the
initial condition at the training endpoint) is [0, 9, 10, 11, 12] against observations
[0, 10, 11, 12, 13] at timestamps 19..23, after twenty zeros (n_train = 20).

The expected constants are computed by hand, not by the production scorer:

* legacy scorer (scored the training endpoint as if it were held out):
  residuals [0, 1, 1, 1, 1] -> RMSE = sqrt(4/5) = 0.8944271909999159,
  R^2 = 1 - 4 / 110.8 = 0.9638989169675091 (110.8 = sum of squares about the mean 9.2).
* corrected, future-only scorer (timestamps 20..23):
  residuals [1, 1, 1, 1] -> RMSE = 1, R^2 = 1 - 4 / 5 = 0.2 (5 = sum of squares about 11.5).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

LEGACY_RMSE = 0.8944271909999159
LEGACY_R2 = 0.9638989169675091
FUTURE_RMSE = 1.0
FUTURE_R2 = 0.2
FUTURE_TIMES = [20.0, 21.0, 22.0, 23.0]


def test_hand_computed_constants():
    """Guard the oracle itself: the constants above follow from the definitions, not from UCIP code."""
    assert math.sqrt(4 / 5) == pytest.approx(LEGACY_RMSE, abs=1e-15)
    assert 1 - 4 / 110.8 == pytest.approx(LEGACY_R2, abs=1e-15)
    assert 1 - 4 / 5 == pytest.approx(FUTURE_R2, abs=1e-15)


def _fixture_ctx():
    t = np.arange(24, dtype=float)
    x = np.r_[np.zeros(20), [10.0, 11.0, 12.0, 13.0]]
    d = pd.DataFrame({"t": t, "x": x})
    cand = {"name": "fixed candidate", "kind": "ode", "family": "sindy", "equations": {"x": "1"}, "complexity": 1,
            "degree": 1, "threshold": 0.05}
    base = {"name": "Persistence baseline (x(t+dt) = x(t))", "kind": "baseline", "family": "baseline",
            "equations": {"x": "0"}, "complexity": 0}
    return {"df": d, "d": d, "objective": "dynamics", "time_column": "t", "states": ["x"], "n_train": 20,
            "candidates": [cand, base]}


class _FakeSolverPipeline:
    """Drives the real simulation and validation stages with a fixed solver output (no fitting)."""

    def __init__(self, solver_y):
        from ucip.discovery.pipeline import DiscoveryPipeline

        self.pipe = DiscoveryPipeline.__new__(DiscoveryPipeline)
        self.solver_y = solver_y
        self.calls: list[dict] = []
        self.pipe._call = self._call

    def _call(self, doc, stage, engine_id, algorithm_id, inputs, seed=0, timeout_s=300):
        self.calls.append({"stage": stage, "engine": engine_id, "algorithm": algorithm_id, "inputs": inputs})
        if (engine_id, algorithm_id) != ("numerical", "ode_solve"):
            return None  # robustness refits etc. are not part of this fixture
        t = inputs.get("t_eval") or np.linspace(*inputs["t_span"], inputs["n_points"]).tolist()
        return {"outputs": {"success": True, "t": list(t), "y": {"x": list(self.solver_y)}}}

    def run(self, ctx):
        from ucip.discovery.pipeline import InvestigationRequest

        doc = {"id": "inv_fixture", "jobs": [], "stages": {s: {} for s in ("simulation", "validation")}}
        req = InvestigationRequest(question="fixture", data={"t": [0.0], "x": [0.0]})
        self.pipe._stage_simulation(doc, req, ctx)
        self.pipe._stage_validation(doc, req, ctx)
        return ctx


def test_future_only_scoring_of_fixed_candidate():
    ctx = _FakeSolverPipeline([0.0, 9.0, 10.0, 11.0, 12.0]).run(_fixture_ctx())
    cand = ctx["candidates"][0]
    v = cand["validation"]
    assert v["holdout_rmse"] == pytest.approx(FUTURE_RMSE, abs=1e-12)
    assert v["holdout_r2"] == pytest.approx(FUTURE_R2, abs=1e-12)
    assert v["holdout_rmse"] != pytest.approx(LEGACY_RMSE, abs=1e-6)
    assert v["holdout_r2"] != pytest.approx(LEGACY_R2, abs=1e-6)
    assert v["n_scored"] == 4
    assert ctx["test_times"] == FUTURE_TIMES
    # the training endpoint is the initial condition, kept as separate origin metadata
    assert ctx["forecast_origin"]["time"] == 19.0 and ctx["forecast_origin"]["state"] == {"x": 0.0}
    # stored prediction is aligned with the scored timestamps (the initial condition is not a prediction)
    assert cand["prediction"]["x"] == [9.0, 10.0, 11.0, 12.0]
    assert v["scoring_policy"] == ctx["scoring_policy"]


def test_persistence_baseline_and_skill_use_same_index_set():
    ctx = _FakeSolverPipeline([0.0, 9.0, 10.0, 11.0, 12.0]).run(_fixture_ctx())
    cand, base = ctx["candidates"]
    assert base["prediction"]["x"] == [0.0, 0.0, 0.0, 0.0]
    # persistence residuals [10, 11, 12, 13] -> RMSE sqrt(534/4)
    assert base["validation"]["holdout_rmse"] == pytest.approx(math.sqrt((100 + 121 + 144 + 169) / 4), abs=1e-12)
    assert cand["validation"]["skill_vs_baseline"] == pytest.approx(1 - 1 / math.sqrt(534 / 4), abs=1e-12)


def test_solver_receives_observation_times_not_a_uniform_grid():
    """Irregular timestamps are integrated at the observed times, never interpolated from a uniform grid."""
    ctx = _fixture_ctx()
    ctx["d"] = ctx["df"] = pd.DataFrame({"t": np.r_[np.arange(20.0), [20.5, 22.0, 25.0, 31.0]],
                                         "x": ctx["d"]["x"].to_numpy()})
    fp = _FakeSolverPipeline([0.0, 9.0, 10.0, 11.0, 12.0])
    fp.run(ctx)
    solve = next(c for c in fp.calls if c["algorithm"] == "ode_solve")
    assert solve["inputs"]["t_eval"] == [19.0, 20.5, 22.0, 25.0, 31.0]
    assert ctx["test_times"] == [20.5, 22.0, 25.0, 31.0]
