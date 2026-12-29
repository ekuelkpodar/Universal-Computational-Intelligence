"""M2 gate: selection, preprocessing and the frozen candidate list depend only on outer-training rows."""

import numpy as np
import pandas as pd
import pytest
from ucip.discovery.pipeline import InvestigationRequest
from ucip.engines.scientific_discovery import lotka_volterra_data
from ucip.runtime.platform import Platform


@pytest.fixture(scope="module")
def plat(tmp_path_factory):
    from ucip.runtime.store import Store

    return Platform(store=Store(tmp_path_factory.mktemp("store")), isolation="thread", max_workers=2)


def _run(plat, df, **kw):
    ds = plat.datasets.register_dataframe(df, name="d")
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(question="What governs this?", dataset_id=ds["id"],
                                                                        **kw))["id"])
    assert res["status"] == "succeeded", res.get("error")
    return res


def _selection_view(res):
    sel = {k: v for k, v in res["selection"].items() if k != "evaluation_plan_id"}
    cands = [{k: c.get(k) for k in ("name", "config_id", "equations", "calibrated_equations", "expression")}
             for c in res["candidates"]]
    plan_rec = res["stages"]["plan"]["summary"]
    return sel, cands, plan_rec["split_digest"], res["stages"]["profiling"]["summary"], res.get("preprocessing")


def test_dynamics_outer_target_change_cannot_change_selection(plat):
    t = np.linspace(0, 12, 241)
    X = lotka_volterra_data(t)
    df = pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]})
    a = _run(plat, df)
    n_test = a["stages"]["plan"]["summary"]["n_outer_test"]
    df2 = df.copy()
    df2.loc[df2.index[-n_test:], ["x", "y"]] += 7.0  # perturb only outer-test targets
    b = _run(plat, df2)
    assert a["evaluation_plan_id"] != b["evaluation_plan_id"]  # different data revision -> different plan
    assert _selection_view(a) == _selection_view(b)
    sa = {c["name"]: c["validation"].get("ranking_score") for c in a["candidates"]}
    sb = {c["name"]: c["validation"].get("ranking_score") for c in b["candidates"]}
    assert sa != sb  # the outer evaluation itself does see the change
    assert a["selection"]["frozen"] and len(a["selection"]["frozen"]) <= 4


def test_relationship_outer_target_change_cannot_change_preprocessing_or_selection(plat):
    rng = np.random.default_rng(5)
    x1, x2 = rng.uniform(0, 5, 160), rng.uniform(0, 5, 160)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": 2 * x1 + x2 ** 2 + rng.normal(0, 0.1, 160)})
    kw = dict(target_columns=["y"], preprocessing=["standardize"],
              iid_justification="rows are independent synthetic draws from one distribution")
    a = _run(plat, df, **kw)
    test_rows = plat.store.evaluation_plans.get(a["evaluation_plan_id"])["split"]["outer_test"]
    df2 = df.copy()
    df2.loc[df2.index[test_rows], "y"] = -df2.loc[df2.index[test_rows], "y"] * 3 + 11
    b = _run(plat, df2, **kw)
    assert _selection_view(a) == _selection_view(b)
    assert a["preprocessing"]["digest"] == b["preprocessing"]["digest"]
    assert a["preprocessing"]["n_rows"] == len(plat.store.evaluation_plans.get(a["evaluation_plan_id"])["split"]["outer_train"])
    plan = plat.store.evaluation_plans.get(a["evaluation_plan_id"])["plan"]
    assert plan["split"]["iid_justification"].startswith("rows are independent")


def test_grouped_relationship_keeps_entities_out_of_training(plat):
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(12), 10)
    x = rng.uniform(0, 3, g.size)
    df = pd.DataFrame({"site": g, "x": x, "y": 1.5 * x + rng.normal(0, 0.05, g.size)})
    res = _run(plat, df, target_columns=["y"], feature_columns=["x"], entity_column="site")
    rec = plat.store.evaluation_plans.get(res["evaluation_plan_id"])
    sp = rec["split"]
    assert sp["scheme"] == "grouped"
    assert not set(df["site"].iloc[sp["outer_train"]]) & set(df["site"].iloc[sp["outer_test"]])


def test_late_and_target_derived_features_are_refused(plat):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "z": rng.normal(size=60), "y": rng.normal(size=60)})
    ds = plat.datasets.register_dataframe(df, name="late")
    for kw in ({"feature_availability_lag": {"z": 2.0}}, {"target_derived_features": ["z"]}):
        res = plat.discovery.run(plat.discovery.create(InvestigationRequest(
            question="What drives y?", dataset_id=ds["id"], target_columns=["y"], feature_columns=["x", "z"],
            iid_justification="independent synthetic draws", **kw))["id"])
        assert res["status"] == "failed" and ("after the prediction time" in res["error"] or "derived" in res["error"])
        assert res["stages"]["mechanism"]["status"] == "pending"  # nothing was fitted


def test_insufficient_data_fails_before_fitting(plat):
    df = pd.DataFrame({"t": np.arange(8.0), "x": np.arange(8.0) ** 2})
    ds = plat.datasets.register_dataframe(df, name="short")
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(question="How does x evolve?",
                                                                        dataset_id=ds["id"], gap=4))["id"])
    assert res["status"] == "failed" and "no held-out future point" in res["error"]
    assert res["jobs"] == []


def test_random_walk_null_model_is_not_supported_and_repeat_access_is_exploratory(plat):
    rng = np.random.default_rng(11)
    t = np.arange(300.0) * 0.05
    df = pd.DataFrame({"t": t, "a": rng.normal(0, 0.1, 300).cumsum(), "b": rng.normal(0, 0.1, 300).cumsum()})
    first = _run(plat, df)
    assert not [c for c in first["candidates"] if c.get("status") == "provisionally_supported"]
    second = _run(plat, df, max_outer_candidates=2)
    access = plat.store.evaluation_plans.get(second["evaluation_plan_id"])["test_access"]
    assert access[0]["purpose"] == "exploratory" and first["evaluation_plan_id"] in access[0]["prior_access_by"]
