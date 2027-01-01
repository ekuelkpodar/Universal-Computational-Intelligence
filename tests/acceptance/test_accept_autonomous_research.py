"""Acceptance tests for autonomous_research: an injected failure of the winning run, evidence coverage, stop conditions
and audit-trail completeness of the research orchestrator, plus the engine's ranking and POM algorithms."""

import itertools

import numpy as np
import pandas as pd
import pytest
from ucip.discovery.research import ResearchRequest
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store

E = "autonomous_research"


@pytest.fixture(scope="module")
def plat(tmp_path_factory):
    p = Platform(store=Store(tmp_path_factory.mktemp("accept_research"), database_url=""), isolation="thread", max_workers=2)
    yield p
    p.jobs.close()


def _linear(seed, n=200):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 5, n), rng.uniform(0, 5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 3 * x1 - 2 * x2 + 0.5 + rng.normal(0, 0.1, n)})


def _req(ds_ids, **kw):
    return ResearchRequest(question="What determines y?", dataset_ids=ds_ids, objective="relationship",
                           target_columns=["y"], reproduce_top_k=2, **kw)


def _ranking(inv):
    return inv["stages"]["comparison"]["summary"]["ranking"]


def _calls(inv):
    return [c for st in inv["stages"].values() for c in st.get("calls", [])]


@pytest.mark.acceptance(engine="autonomous_research", kind="metamorphic",
                        reference="baseline run vs the same run with the winning run's algorithm forced to fail: the "
                                  "failure is recorded, nothing rests on it, the other candidates' scores are unchanged, "
                                  "every claim is covered by evidence and an exact replay, and job accounting adds up")
def test_injected_failure_of_winning_run(plat, monkeypatch):
    ds = plat.datasets.register_dataframe(_linear(0), name="accept-linear")
    base = plat.research.run(plat.research.create(_req([ds["id"]]), owner="acc")["id"])
    assert base["status"] == "completed", base.get("error")
    inv0 = plat.store.research_projects.get(base["investigation_ids"][0])
    winner = _ranking(inv0)[0]
    assert winner["name"].startswith("Symbolic regression")  # the winning run comes from symbolic_regression

    spec = plat.registry.get("scientific_discovery")._algo("symbolic_regression")

    def boom(self, p, ctx):
        raise RuntimeError("injected failure of the winning run")

    monkeypatch.setattr(spec, "func", boom)
    # a different owner, so that no job is served from the baseline run's (owner-scoped) result cache
    doc = plat.research.run(plat.research.create(_req([ds["id"]]), owner="acc-injected")["id"])
    assert doc["status"] == "completed", doc.get("error")
    inv = plat.store.research_projects.get(doc["investigation_ids"][0])

    # 1. the failure is recorded, with its cause, in the investigation's audit trail and in the job store
    failed = [c for c in _calls(inv) if c["status"] == "failed"]
    assert failed and all(c["algorithm"] == "symbolic_regression" for c in failed)
    assert all("injected failure" in c["error"] for c in failed)
    failed_ids = {c["job_id"] for c in failed}
    assert all(plat.store.jobs.get(j)["status"] == "failed" for j in failed_ids)

    # 2. nothing rests on the failed run: no candidate from it, no evidence citing it, no replay of it
    names = [r["name"] for r in _ranking(inv)]
    assert not any(n.startswith("Symbolic regression") for n in names)
    ols0 = next(r for r in _ranking(inv0) if r["name"] == "Linear regression (OLS)")
    ols1 = next(r for r in _ranking(inv) if r["name"] == "Linear regression (OLS)")
    assert ols1["holdout_rmse"] == pytest.approx(ols0["holdout_rmse"], rel=1e-12)  # surviving evidence unchanged
    hyps = [plat.hypotheses.get(h) for h in doc["hypothesis_ids"]]
    for h in hyps:
        for e in h["evidence"]:
            assert e["execution_id"] not in failed_ids
            assert plat.store.jobs.get(e["execution_id"])["status"] == "succeeded"
    reruns = doc["findings"]["reproducibility"]
    assert not failed_ids & {c["job_id"] for c in reruns}

    # 3. evidence coverage: every supported claim has supporting evidence and an exact replay of its chain
    supported = [h for h in hyps if h["status"] == "provisionally_supported"]
    assert supported
    replayed_claims = {c["claim"] for c in reruns if c["verdict"] == "exact"}
    for h in supported:
        assert any(e["kind"] == "supporting" for e in h["evidence"])
        assert h["id"] in replayed_claims
    assert "proven" not in {h["status"] for h in hyps}

    # 4. complete audit trail: every investigation job is in a stage log, orchestrator usage adds up, report covers all
    assert set(inv["jobs"]) == {c["job_id"] for c in _calls(inv) if c.get("job_id")}
    direct = [s for s in doc["steps"] if s.get("job_id")]
    n_reruns = next(s["reruns"] for s in doc["steps"] if s["action"] == "evidence chains replayed")
    assert doc["usage"]["jobs"] == len(inv["jobs"]) + len(direct) + n_reruns
    roles = [s["role"] for s in doc["steps"]]
    assert roles[0] == "research_planner" and roles[-1] == "report_writer"
    assert {"skeptic", "reproducibility_auditor", "safety_reviewer"} <= set(roles)
    for h in hyps:
        assert h["id"] in doc["report_markdown"]
    assert inv["id"] in doc["report_markdown"]


@pytest.mark.acceptance(engine="autonomous_research", kind="edge",
                        reference="stop conditions: max_investigations caps datasets processed; max_jobs stops the "
                                  "project as budget_exhausted with only a partial report after the stop; cancellation "
                                  "before running spends no jobs")
def test_stop_conditions(plat):
    a = plat.datasets.register_dataframe(_linear(1), name="accept-a")
    b = plat.datasets.register_dataframe(_linear(2), name="accept-b")
    capped = plat.research.run(plat.research.create(
        _req([a["id"], b["id"]], budget={"max_investigations": 1}), owner="acc")["id"])
    assert capped["status"] == "completed"
    assert capped["usage"]["investigations"] == 1 and len(capped["investigation_ids"]) == 1
    assert [i["dataset_id"] for i in capped["findings"]["investigations"]] == [a["id"]]

    tiny = plat.research.run(plat.research.create(_req([a["id"]], budget={"max_jobs": 1}), owner="acc")["id"])
    assert tiny["status"] == "budget_exhausted" and "ended_at" in tiny
    stop = next(i for i, s in enumerate(tiny["steps"]) if s["action"] == "stopped")
    assert "budget exhausted" in tiny["steps"][stop]["reason"]
    # after the stop only the (partial) report is written: no further jobs, replays or reviews
    assert [s["role"] for s in tiny["steps"][stop + 1:]] == ["report_writer"]
    assert "reproducibility" not in tiny["findings"] and "PARTIAL" in tiny["report_markdown"]

    rec = plat.research.create(_req([a["id"]]), owner="acc")
    plat.research.cancel(rec["id"])
    c = plat.research.run(rec["id"])
    assert c["status"] == "cancelled" and c["usage"]["jobs"] == 0 and c["steps"] == []


@pytest.mark.acceptance(engine="autonomous_research", kind="reference",
                        reference="Pareto front equals brute-force non-dominance on random candidates and is invariant "
                                  "under permutation and strictly increasing rescaling of both criteria")
def test_rank_candidates_against_brute_force(run):
    rng = np.random.default_rng(4)
    err, cx = rng.integers(0, 12, 40).astype(float), rng.integers(0, 8, 40).astype(float)  # ties included
    cands = [{"name": f"m{i}", "error": e, "complexity": c} for i, (e, c) in enumerate(zip(err, cx, strict=True))]
    brute = {f"m{i}" for i in range(40) if not any(
        err[j] <= err[i] and cx[j] <= cx[i] and (err[j] < err[i] or cx[j] < cx[i]) for j in range(40))}
    o = run(E, "rank_candidates", candidates=cands).outputs
    assert set(o["pareto_front"]) == brute and o["knee_candidate"] in brute
    perm = rng.permutation(40)
    shuffled = [{**cands[i], "error": float(np.exp(cands[i]["error"] / 5)), "complexity": 3 * cands[i]["complexity"] + 1}
                for i in perm]
    assert set(run(E, "rank_candidates", candidates=shuffled).outputs["pareto_front"]) == brute
    ranks = {r["name"]: r["rank_by_error"] for r in o["candidates"]}
    for (i, j) in itertools.combinations(range(40), 2):
        if err[i] < err[j]:
            assert ranks[f"m{i}"] < ranks[f"m{j}"]


@pytest.mark.acceptance(engine="autonomous_research", kind="edge",
                        reference="a failed winning candidate (NaN or inf held-out error) is rejected, not ranked first; "
                                  "POM with an unattainable pattern reports zero joint acceptance, warns, fails validation "
                                  "and reports no credible intervals")
def test_failed_candidates_and_unattainable_patterns(run):
    for bad in (float("nan"), float("inf")):
        r = run(E, "rank_candidates", expect_success=False,
                candidates=[{"name": "winner_failed", "error": bad, "complexity": 1}, {"name": "ok", "error": 1.0, "complexity": 2}])
        assert r.status.value == "failed" and "finite" in r.errors[0]
    # logistic growth with K in [50, 150] can never end at N = 1000
    p = run(E, "pattern_oriented_modeling", equations={"N": "r*N*(1 - N/K)"}, initial_conditions={"N": 5.0}, t_span=[0, 15],
            priors={"r": {"low": 0.1, "high": 2.0}, "K": {"low": 50, "high": 150}},
            patterns=[{"name": "cap", "variable": "N", "statistic": "final", "observed": 1000.0, "tolerance": 1.0}],
            n_samples=100, n_points=50)
    o = p.outputs
    assert o["n_joint_accepted"] == 0 and o["per_pattern_acceptance"]["cap"] == 0.0 and o["pom_posterior"] == {}
    assert any("No parameter set reproduced all patterns" in w for w in p.warnings)
    assert o["best_fit"]["parameters"]["K"] <= 150  # the nearest sample stays inside the prior, far from the pattern
    assert o["best_fit"]["distance"] > 800
    # the nearest-quantile ABC draws are not a posterior: no credible intervals, a failed check, failed validation
    assert "not a posterior" in o["abc_posterior_note"] and p.uncertainty == []
    assert {c["name"]: c["passed"] for c in p.validation.checks}["patterns_reproduced"] is False
    assert p.validation.state.value == "failed"


@pytest.mark.acceptance(engine="autonomous_research", kind="edge",
                        reference="a job budget is a hard cap: an investigation that needs 14 jobs with max_jobs = 10 "
                                  "starts exactly 10 and stops with stop_reason budget_exhausted (before, max_jobs was "
                                  "recorded but not enforced); a research project never uses more than its max_jobs, "
                                  "counting investigation jobs and replay reruns, and passes the remainder down")
def test_job_budget_is_a_hard_cap(plat):
    from ucip.discovery.pipeline import InvestigationRequest

    ds = plat.datasets.register_dataframe(_linear(5), name="accept-budget")
    common = dict(question="What determines y?", dataset_id=ds["id"], objective="relationship", target_columns=["y"])
    full = plat.discovery.run(plat.discovery.create(InvestigationRequest(**common), owner="acc")["id"])
    need = len(full["jobs"])
    assert full["status"] == "succeeded" and need > 10
    capped = plat.discovery.run(plat.discovery.create(InvestigationRequest(max_jobs=10, **common), owner="acc")["id"])
    assert len(capped["jobs"]) == 10 and capped["status"] == "failed" and capped["stop_reason"] == "budget_exhausted"
    assert "JobBudgetExhausted" in capped["error"]
    assert any(c.get("status") == "budget_exhausted" for st in capped["stages"].values() for c in st.get("calls", []))

    for budget in (12, need + 3):
        doc = plat.research.run(plat.research.create(_req([ds["id"]], budget={"max_jobs": budget}), owner="acc")["id"])
        assert doc["usage"]["jobs"] <= budget, (budget, doc["usage"])
        inv = plat.store.research_projects.get(doc["investigation_ids"][0])
        assert inv["request"]["max_jobs"] == budget  # nothing used before the investigation: it gets everything
        if budget == 12:
            assert inv.get("stop_reason") == "budget_exhausted" and doc["status"] == "budget_exhausted"
