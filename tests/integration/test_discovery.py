"""Discovery pipeline and research orchestrator (deterministic, no LLM)."""

import numpy as np
import pandas as pd
import pytest
from ucip.discovery.pipeline import InvestigationRequest
from ucip.discovery.research import ResearchRequest
from ucip.runtime.platform import Platform


@pytest.fixture(scope="module")
def plat(tmp_path_factory):
    from ucip.runtime.store import Store

    return Platform(store=Store(tmp_path_factory.mktemp("store")), isolation="thread", max_workers=2)


def _linear(seed=0, n=200):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 5, n), rng.uniform(0, 5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 3 * x1 - 2 * x2 + 0.5 + rng.normal(0, 0.1, n)})


def test_relationship_investigation_supports_true_law_and_never_proves(plat):
    df = _linear()
    ds = plat.datasets.register_dataframe(df, name="linear")
    inv = plat.discovery.create(InvestigationRequest(question="What determines y?", dataset_id=ds["id"], target_columns=["y"]))
    res = plat.discovery.run(inv["id"])
    assert res["status"] == "succeeded", res.get("error")
    assert all(s["status"] == "completed" for s in res["stages"].values())
    ranking = res["stages"]["comparison"]["summary"]["ranking"]
    supported = [r for r in ranking if r["status"] == "provisionally_supported"]
    assert supported and all(r["holdout_r2"] > 0.99 for r in supported)
    # policy ucip.promotion.relationship/1: nested supersets that fit no better are blocked by parsimony, so every
    # supported candidate has exactly the true support {1, x1, x2}
    by_name = {c["name"]: c for c in res["candidates"]}
    for r in supported:
        assert "x1*x2" not in (by_name[r["name"]]["expression"] or "")
    blocked = [r for r in ranking if r["status"] == "inconclusive"]
    assert all("distinct_from_alternatives" in r["blocking_checks"] for r in blocked)
    # the plan and split were stored before fitting and the outer test was accessed once (confirmatory)
    plan = plat.store.evaluation_plans.get(res["evaluation_plan_id"])
    assert plan["plan"]["split"]["scheme"] == "iid" and plan["plan"]["split"]["iid_justification"]
    assert [a["purpose"] for a in plan["test_access"]] == ["confirmatory"]
    statuses = {plat.hypotheses.get(h)["status"] for h in res["hypothesis_ids"]}
    assert "proven" not in statuses and statuses <= {"provisionally_supported", "inconclusive", "contradicted"}
    assert "Limitations" in res["report_markdown"]
    assert len(res["jobs"]) >= 3
    _assert_stored_predictions_match_validation(res)


def test_noise_only_is_not_supported(plat):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(size=150), "b": rng.normal(size=150), "y": rng.normal(size=150)})
    ds = plat.datasets.register_dataframe(df, name="noise")
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(question="What drives y?", dataset_id=ds["id"],
                                                                        target_columns=["y"]))["id"])
    assert res["status"] == "succeeded"
    for h in res["hypothesis_ids"]:
        assert plat.hypotheses.get(h)["status"] != "provisionally_supported"


def test_research_orchestrator_with_approvals_and_budget(plat):
    ds = plat.datasets.register_dataframe(_linear(1), name="linear2")
    req = ResearchRequest(question="What determines y?", dataset_ids=[ds["id"]], objective="relationship", target_columns=["y"],
                          approval_checkpoints=["plan"], reproduce_top_k=1)
    rec = plat.research.create(req, owner="tester")
    r1 = plat.research.run(rec["id"])
    assert r1["status"] == "awaiting_approval" and r1["pending_approval"]["checkpoint"] == "plan"
    assert r1["usage"]["jobs"] == 0
    plat.research.approve(rec["id"], {"plan": True})
    r2 = plat.research.run(rec["id"])
    assert r2["status"] == "completed", r2.get("error")
    assert r2["hypothesis_ids"] and r2["findings"]["skeptic"]
    assert all(c["identical_outputs"] for c in r2["findings"]["reproducibility"])
    assert "Research report" in r2["report_markdown"]
    assert r2["findings"]["experiments"]["design_job"] and len(r2["findings"]["experiments"]["candidate_conditions"]) == 8
    roles = {s["role"] for s in r2["steps"]}
    assert {"research_planner", "skeptic", "report_writer"} <= roles

    # rejected plan -> cancelled
    rec2 = plat.research.create(req, owner="tester")
    plat.research.run(rec2["id"])
    plat.research.approve(rec2["id"], {"plan": False})
    assert plat.research.run(rec2["id"])["status"] == "cancelled"

    # tiny budget -> budget_exhausted with partial report
    rec3 = plat.research.create(ResearchRequest(question="What drives y?", dataset_ids=[ds["id"]], objective="relationship",
                                                target_columns=["y"], budget={"max_jobs": 1}), owner="tester")
    r3 = plat.research.run(rec3["id"])
    assert r3["status"] == "budget_exhausted"
    assert "PARTIAL" in r3["report_markdown"]


def test_external_llm_requires_approval(plat, monkeypatch):
    from ucip.discovery import llm

    class Fake:
        name, external = "fake", True
        calls = 0

        def complete(self, system, prompt, max_tokens=4000):
            Fake.calls += 1
            return llm.LLMReply(text="H1: y increases with x1\nH2: y decreases with x2", provider="fake", model="m")

    monkeypatch.setattr(llm, "get_provider", lambda name=None: Fake())
    rec = plat.research.create(ResearchRequest(question="Why?", use_llm=True), owner="t")
    r = plat.research.run(rec["id"])
    assert r["status"] == "awaiting_approval" and r["pending_approval"]["checkpoint"] == "external_llm"
    assert Fake.calls == 0
    plat.research.approve(rec["id"], {"external_llm": True})
    r = plat.research.run(rec["id"])
    assert r["status"] == "completed" and Fake.calls == 1
    hs = [plat.hypotheses.get(h) for h in r["hypothesis_ids"]]
    assert len(hs) == 2 and all(h["status"] == "proposed" and h["origin"] == "llm" for h in hs)


def test_dynamics_investigation_recovers_lotka_volterra(plat):
    from pathlib import Path

    from ucip.discovery.pipeline import _support

    df = pd.read_csv(Path(__file__).resolve().parents[2] / "domains" / "biology" / "datasets" / "predator_prey.csv")
    ds = plat.datasets.register_dataframe(df, name="lv")
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(question="What governs predator-prey dynamics?",
                                                                        dataset_id=ds["id"]))["id"])
    assert res["status"] == "succeeded", res.get("error")
    supported = [c for c in res["candidates"] if c.get("status") == "provisionally_supported"]
    assert supported, res["stages"]["comparison"]["summary"]
    eqs = supported[0]["equations"]
    assert _support(eqs["prey"]) == {"prey", "prey*predator"}
    assert _support(eqs["predator"]) == {"predator", "prey*predator"}
    # baseline-only / degree-1 linear candidates must not be supported (residual structure)
    assert all(c["family"] != "baseline" for c in supported)
    _assert_stored_predictions_match_validation(res)


def _assert_stored_predictions_match_validation(res):
    """The stored held-out record reproduces every candidate's reported scores exactly (no re-simulation needed)."""
    ho = res["holdout"]
    assert ho and not ho["downsampled"] and ho["stored_points"] == ho["n_points"] == len(ho["x"])
    assert ho["scoring_policy"] == res["scoring_policy"] == "ucip.scoring/2"
    assert ho["evidence"]["recomputed_from_full_resolution"]["agrees"] is True
    if ho.get("origin"):  # dynamics: the forecast origin (initial condition) is never a scored point
        assert ho["origin"]["time"] < ho["x"][0]
    checked = 0
    for c in res["candidates"]:
        pred, v = c.get("holdout_prediction"), (c.get("validation") or {})
        if pred is None or v.get("ranking_score") is None:
            continue
        per_var = {var: float(np.sqrt(np.mean((np.asarray(ho["observed"][var]) - np.asarray(pred[var])) ** 2)))
                   for var in ho["variables"]}
        if v.get("per_state"):
            for var, rmse in per_var.items():
                assert v["per_state"][var]["rmse"] == pytest.approx(rmse, rel=1e-9), c["name"]
            if len(per_var) == 1:
                assert v["holdout_rmse"] == pytest.approx(next(iter(per_var.values())), rel=1e-9)
            else:
                assert v["holdout_rmse"] is None
                nrmse = np.mean([per_var[var] / v["scales"][var]["value"] for var in ho["variables"]])
                assert v["holdout_nrmse"] == pytest.approx(nrmse, rel=1e-9)
        else:
            assert v["holdout_rmse"] == pytest.approx(per_var[ho["variables"][0]], rel=1e-9), c["name"]
        checked += 1
    assert checked >= 2


def test_allowed_engines_is_enforced(plat):
    from ucip.core.errors import InputValidationError

    ds = plat.datasets.register_dataframe(_linear(4), name="linear-allow")
    with pytest.raises(InputValidationError):
        plat.discovery.create(InvestigationRequest(question="What is y?", dataset_id=ds["id"], allowed_engines=["no_such_engine"]))
    with pytest.raises(InputValidationError):
        plat.research.create(ResearchRequest(question="What is y?", dataset_ids=[ds["id"]], allowed_engines=["no_such_engine"]))
    allowed = ["statistical", "machine_learning"]
    inv = plat.discovery.create(InvestigationRequest(question="What determines y?", dataset_id=ds["id"],
                                                     target_columns=["y"], allowed_engines=allowed))
    res = plat.discovery.run(inv["id"])
    calls = [c for s in res["stages"].values() for c in s.get("calls", [])]
    ran = {c["engine"] for c in calls if c.get("status") != "not_allowed"}
    assert ran <= set(allowed)
    assert any(c.get("status") == "not_allowed" for c in calls)
    for jid in res["jobs"]:
        assert plat.jobs.get(jid)["engine_id"] in allowed


def test_dynamics_investigation_includes_weak_form_candidates(plat):
    from ucip.engines.scientific_discovery import lotka_volterra_data

    t = np.linspace(0, 20, 801)
    X = lotka_volterra_data(t)
    X = X + 0.03 * X.std(axis=0) * np.random.default_rng(3).standard_normal(X.shape)
    ds = plat.datasets.register_dataframe(pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]}), name="lv-noisy")
    inv = plat.discovery.create(InvestigationRequest(question="What dynamics govern x and y?", dataset_id=ds["id"],
                                                     max_polynomial_degree=2))
    res = plat.discovery.run(inv["id"])
    assert res["status"] == "succeeded", res.get("error")
    cands = res["candidates"]
    weak = [c for c in cands if c.get("variant") == "weak_form"]
    assert weak, [c["name"] for c in cands]
    true_support = {"x": ["x", "x*y"], "y": ["x*y", "y"]}
    import re

    def support(eqs):
        return {v: sorted(re.findall(r"\*([\w^*]+)", e)) + (["c"] if re.match(r"^-?[\d.]+( |$)", e) else [])
                for v, e in eqs.items()}

    assert any(support(c["equations"]) == true_support for c in weak)
