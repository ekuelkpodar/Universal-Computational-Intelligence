"""M1 integration: simulation -> validation -> comparison -> stored record -> API export, on a real platform.

The candidate is fixed (no model fitting) and simulated by a real ``numerical.ode_solve`` job, so the
whole production path runs. The expected values are hand-computed, not taken from the scorer.

Fixture: t = 0..23, x = 0 for t <= 19, then [10, 11, 12, 13]; n_train = 20. Candidate dx/dt = 1 from
the origin x(19) = 0 predicts [1, 2, 3, 4] at t = 20..23, residuals [9, 9, 9, 9]:
RMSE = 9, R^2 = 1 - 324 / 5 = -63.8. (The legacy scorer would have included t = 19 with residual 0:
RMSE = sqrt(324/5) = 8.0498..., R^2 = 1 - 324/110.8 = -1.924...)
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ucip.discovery import scoring
from ucip.discovery.pipeline import InvestigationRequest
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store


@pytest.fixture(scope="module")
def plat(tmp_path_factory):
    return Platform(store=Store(tmp_path_factory.mktemp("m1")), isolation="thread", max_workers=2)


def _run_fixed(plat, df, eqs, n_train, monkeypatch=None, max_points=None):
    pipe = plat.discovery
    ds = plat.datasets.register_dataframe(df, name="m1-fixture")
    req = InvestigationRequest(question="fixed-candidate scoring fixture", dataset_id=ds["id"], objective="dynamics",
                               time_column="t", target_columns=[c for c in df.columns if c != "t"])
    doc = pipe.create(req, owner="tester")
    d = df.sort_values("t")
    ctx = {"df": df, "d": d, "objective": "dynamics", "time_column": "t", "states": list(req.target_columns),
           "n_train": n_train, "split": scoring.forecast_split(d["t"].to_numpy(float), n_train),
           "candidates": [{"name": "fixed", "kind": "ode", "family": "sindy", "equations": eqs, "complexity": 1,
                           "degree": 1, "threshold": 0.05},
                          {"name": "Persistence baseline", "kind": "baseline", "family": "baseline",
                           "equations": {s: "0" for s in req.target_columns}, "complexity": 0}]}
    for stage in ("simulation", "validation", "comparison", "report"):
        doc["stages"][stage]["summary"] = getattr(pipe, f"_stage_{stage}")(doc, req, ctx)
        doc["stages"][stage]["status"] = "completed"
    doc["status"] = "succeeded"
    pipe._save(doc)
    return doc, ctx


def test_full_path_with_real_solver(plat):
    df = pd.DataFrame({"t": np.arange(24.0), "x": np.r_[np.zeros(20), [10.0, 11, 12, 13]]})
    doc, ctx = _run_fixed(plat, df, {"x": "1"}, 20)
    cand = next(c for c in doc["candidates"] if c["name"] == "fixed")
    v = cand["validation"]
    assert v["holdout_rmse"] == pytest.approx(9.0, abs=1e-5)
    assert v["holdout_r2"] == pytest.approx(1 - 324 / 5, abs=1e-4)
    assert v["n_scored"] == 4 and v["scoring_policy"] == "ucip.scoring/2"
    assert cand["holdout_prediction"]["x"] == pytest.approx([1, 2, 3, 4], abs=1e-5)
    ho = doc["holdout"]
    assert ho["x"] == [20.0, 21.0, 22.0, 23.0] and ho["observed"]["x"] == [10, 11, 12, 13]
    assert ho["origin"]["time"] == 19.0 and ho["origin"]["state"] == {"x": 0.0}
    # the solver job was asked for exactly origin + future times
    job = plat.jobs.get(doc["jobs"][0])
    assert job["request"]["inputs"]["t_eval"] == [19.0, 20.0, 21.0, 22.0, 23.0]
    # full-resolution artifact exists, its digest matches, and recomputation agrees
    ev = ho["evidence"]
    data = plat.store.get_artifact_bytes(ev["artifact_id"])
    assert scoring.recompute_from_evidence(data, {"0:fixed": v, "1:Persistence baseline":
                                                  next(c for c in doc["candidates"] if c["family"] == "baseline")["validation"]})["agrees"]
    assert ev["recomputed_from_full_resolution"]["agrees"] and ev["recomputed_from_full_resolution"]["checked"] == 2
    # ranking and report carry the policy
    rank = doc["stages"]["comparison"]["summary"]
    assert rank["scoring_policy"] == "ucip.scoring/2"
    assert "ucip.scoring/2" in doc["report_markdown"] and "Forecast origin" in doc["report_markdown"]


def test_api_export_is_json_safe_and_carries_policy(plat, monkeypatch):
    from ucip.api.app import create_app

    # constant future target: R^2 undefined -> JSON null with a reason
    df = pd.DataFrame({"t": np.arange(30.0), "x": np.r_[np.linspace(0, 1, 25), [5.0] * 5]})
    doc, _ = _run_fixed(plat, df, {"x": "0"}, 25)
    monkeypatch.delenv("UCIP_API_KEYS", raising=False)
    client = TestClient(create_app(plat, serve_web=False))
    r = client.get(f"/api/v1/discovery/runs/{doc['id']}")
    assert r.status_code == 200
    body = json.loads(r.text)  # strict JSON: no NaN tokens
    assert "NaN" not in r.text
    assert body["scoring_policy"] == "ucip.scoring/2"
    v = next(c for c in body["candidates"] if c["name"] == "fixed")["validation"]
    assert v["holdout_r2"] is None and "constant_target" in v["holdout_r2_reason"]


def test_large_export_downsampled_preview_matches_full_artifact(plat, monkeypatch):
    import ucip.discovery.pipeline as pl

    monkeypatch.setattr(pl, "MAX_STORED_POINTS", 50)
    n = 400
    t = np.arange(n, dtype=float) * 0.05
    df = pd.DataFrame({"t": t, "x": np.exp(-0.1 * t) + 0.001 * np.sin(7 * t)})
    doc, _ = _run_fixed(plat, df, {"x": "-0.1*x"}, 300)
    ho = doc["holdout"]
    assert ho["downsampled"] and ho["stored_points"] == 50 and ho["n_points"] == 100
    full = json.loads(plat.store.get_artifact_bytes(ho["evidence"]["artifact_id"]))
    assert len(full["holdout"]["x"]) == 100 and full["holdout"]["x"][0] == pytest.approx(t[300])
    assert ho["evidence"]["recomputed_from_full_resolution"]["agrees"]
    cand = next(c for c in doc["candidates"] if c["name"] == "fixed")
    pred = np.asarray(full["predictions"]["0:fixed"]["x"])
    obs = np.asarray(full["holdout"]["observed"]["x"])
    assert math.sqrt(np.mean((obs - pred) ** 2)) == pytest.approx(cand["validation"]["holdout_rmse"], rel=1e-12)


def test_incomplete_integration_is_not_extrapolated(plat):
    # x' = x^2 from x(19)=1 blows up at t=20: the solver stops early; the candidate must not be scored
    df = pd.DataFrame({"t": np.arange(24.0), "x": np.r_[np.linspace(0, 1, 20), [2.0, 3, 4, 5]]})
    doc, ctx = _run_fixed(plat, df, {"x": "x^2"}, 20)
    cand = next(c for c in ctx["candidates"] if c["name"] == "fixed")
    assert cand.get("simulation_failed") and cand.get("prediction") is None
    v = cand["validation"]
    assert v["status"] == "solver_failed" and v.get("holdout_rmse") is None
    # promotion policy: a numerical failure is "not_evaluated", never contradiction (roadmap M2)
    assert cand["promotion"]["decision"] == "not_evaluated" and cand["status"] == "not_evaluated"
    assert not cand.get("hypothesis_id")
    assert "fixed" not in [r["name"] for r in doc["stages"]["comparison"]["summary"]["ranking"]]
