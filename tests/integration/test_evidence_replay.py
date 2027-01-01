"""M3 gate: evidence chains, chain replay, cache identity and the portable research bundle."""

import dataclasses
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from ucip.core.access import Principal, can_read
from ucip.core.schemas import EngineRequest
from ucip.discovery.pipeline import InvestigationRequest
from ucip.engines.scientific_discovery import lotka_volterra_data
from ucip.evidence import compare as C
from ucip.evidence.bundle import export_bundle
from ucip.evidence.chain import build_chains
from ucip.evidence.replay import replay_investigation
from ucip.runtime.platform import Platform


@pytest.fixture(scope="module")
def plat(tmp_path_factory, isolated_database_url_module):
    from ucip.runtime.store import Store

    # A cold cache of its own: an identical investigation elsewhere in a shared database would serve these jobs from
    # cache, and a cached original can never be independently replicated.
    store = Store(tmp_path_factory.mktemp("store"), database_url=isolated_database_url_module)
    platform = Platform(store=store, isolation="thread", max_workers=2)
    yield platform
    assert platform.close(wait_s=30)  # before the database is dropped


@pytest.fixture(scope="module")
def inv(plat):
    t = np.linspace(0, 12, 241)
    X = lotka_volterra_data(t)
    ds = plat.datasets.register_dataframe(pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]}), name="lv", owner="alice",
                                          license="CC0-1.0")
    rec = plat.discovery.create(InvestigationRequest(question="What governs the populations?", dataset_id=ds["id"]),
                                owner="alice")
    res = plat.discovery.run(rec["id"])
    assert res["status"] == "succeeded", res.get("error")
    return res


def _alice(rec):
    return can_read(Principal(name="alice", role="researcher"), rec)


def _top_supported(chains):
    """The highest-priority claim (whatever its status: replay audits it the same way)."""
    top = chains["chains"][0]
    assert top["claim"]["access"] == "ok" and top["prediction"]["simulation"], top
    return top


def test_chain_links_claim_to_immutable_dataset(plat, inv):
    chains = build_chains(plat, inv, can_read=_alice)
    top = _top_supported(chains)
    assert top["complete"], top["missing"]
    assert top["dataset"]["content_hash"] == plat.store.datasets.get(inv["dataset_id"])["content_hash"]
    assert top["plan"]["split_digest"] == inv["stages"]["plan"]["summary"]["split_digest"]
    sim = top["prediction"]["simulation"]
    assert sim["access"] == "ok" and sim["engine"] == "numerical" and sim["implementation"]
    assert sim["seed_given"] is True and top["model_fit"]["fit"]["access"] == "ok"
    assert top["validation"]["promotion_policy"] and top["validation"]["scoring_policy"]


def test_winning_simulation_preceded_by_ten_jobs_is_replayed(plat, inv):
    top = _top_supported(build_chains(plat, inv, can_read=_alice))
    sim_job = top["prediction"]["simulation"]["id"]
    assert inv["jobs"].index(sim_job) >= 10  # the old first-k replay never reached it
    rep = replay_investigation(plat, inv, budget=3, owner="alice", can_read=_alice)
    first = rep["audits"][0]
    assert first["hypothesis_id"] == top["claim"]["hypothesis_id"] and first["audit"] == "passed", first
    assert sim_job in [j["job_id"] for j in first["jobs"]]
    assert all(j["comparison"]["independent_replication"] for j in first["jobs"])
    assert rep["reruns_used"] <= 3 and rep["evidence_recompute"]["status"] == "passed"
    # a tiny budget leaves later claims uncovered, with the cause
    small = replay_investigation(plat, inv, budget=0, owner="alice", can_read=_alice)
    assert not small["audits"] and small["uncovered"] and "budget" in small["uncovered"][0]["cause"]


def test_changed_winning_prediction_fails_audit(plat, inv, monkeypatch):
    eng = plat.registry.get("numerical")
    spec = type(eng)._algorithms["ode_solve"]

    def drifted(self, p, ctx, _f=spec.func):
        out = _f(self, p, ctx)
        out.outputs["y"] = {k: np.asarray(v, float) * (1 + 1e-4) for k, v in out.outputs["y"].items()}
        return out

    monkeypatch.setitem(type(eng)._algorithms, "ode_solve", dataclasses.replace(spec, func=drifted))
    rep = replay_investigation(plat, inv, budget=3, owner="alice", can_read=_alice)
    first = rep["audits"][0]
    assert first["audit"] == "failed"
    assert any(d["verdict"] == "different" for d in first["differences"])


def test_failed_job_and_partial_evidence_are_incomplete(plat, inv):
    top = _top_supported(build_chains(plat, inv, can_read=_alice))
    sim_job = top["prediction"]["simulation"]["id"]
    saved = plat.store.jobs.get(sim_job)
    try:
        plat.store.jobs.update(sim_job, status="failed")
        rep = replay_investigation(plat, inv, budget=3, owner="alice", can_read=_alice)
        a = next(x for x in rep["audits"] if x["hypothesis_id"] == top["claim"]["hypothesis_id"])
        assert a["audit"] == "incomplete" and any("failed" in m for m in a["missing_evidence"])
    finally:
        plat.store.jobs.put(saved)
    partial = json.loads(json.dumps(inv))
    partial["holdout"]["evidence"] = {}
    ch = _top_supported(build_chains(plat, partial, can_read=_alice))
    assert not ch["complete"] and any("evidence artifact" in m for m in ch["missing"])
    assert replay_investigation(plat, partial, budget=0, owner="alice")["evidence_recompute"]["status"] == "unavailable"


def test_cross_owner_access_is_enforced_on_every_link(plat, inv):
    bob = lambda rec: can_read(Principal(name="bob", role="researcher"), rec)  # noqa: E731
    chains = build_chains(plat, inv, can_read=bob)
    assert chains["chains"] and all(not c["complete"] for c in chains["chains"])
    assert all(c["claim"]["access"] == "denied" for c in chains["chains"])
    rep = replay_investigation(plat, inv, budget=5, owner="bob", can_read=bob)
    assert rep["reruns_used"] == 0 and all(a["audit"] == "incomplete" for a in rep["audits"])
    assert rep["evidence_recompute"]["status"] in ("skipped", "unavailable")


def _req(**kw):
    return EngineRequest(engine_id="numerical", algorithm_id="ode_solve",
                         inputs={"equations": {"x": "-0.5*x"}, "initial_conditions": {"x": 1.0}, "t_span": [0, 2],
                                 "t_eval": [0, 0.5, 1, 1.5, 2]}, **kw)


def test_cache_identity_seed_policy_and_scope(plat, monkeypatch):
    a = plat.jobs.run_sync(_req(seed=0), owner="alice", project_id="p1")
    assert a["status"] == "succeeded", a.get("error")
    assert plat.jobs.run_sync(_req(seed=0), owner="alice", project_id="p1").get("cached_from") == a["id"]
    hit = plat.jobs.run_sync(_req(seed=0), owner="alice", project_id="p1")
    assert hit["produced_by"] == a["id"]  # producing-run identity preserved
    assert C.compare_runs(a, hit)["independent_replication"] is False
    none_seed = plat.jobs.run_sync(_req(seed=None), owner="alice", project_id="p1")
    assert none_seed["cache_key"] != a["cache_key"] and not none_seed.get("cached_from")
    assert not plat.jobs.run_sync(_req(seed=0), owner="bob", project_id="p1").get("cached_from")  # other owner
    assert not plat.jobs.run_sync(_req(seed=0), owner="alice", project_id="p2").get("cached_from")  # other project
    monkeypatch.setattr("ucip.discovery.scoring.SCORING_POLICY", "ucip.scoring/test-changed")
    changed = plat.jobs.run_sync(_req(seed=0), owner="alice", project_id="p1")
    assert changed["cache_key"] != a["cache_key"] and not changed.get("cached_from")
    for k in ("implementation", "dependencies", "backend", "precision", "scientific_policy", "scope"):
        assert k in a["identity"]


def test_large_externalized_outputs_reproduce_by_value(plat):
    req = EngineRequest(engine_id="numerical", algorithm_id="ode_solve",
                        inputs={"equations": {"x": "y", "y": "-x"}, "initial_conditions": {"x": 1.0, "y": 0.0},
                                "t_span": [0, 50], "t_eval": np.linspace(0, 50, 90_000).tolist()}, seed=0)
    a = plat.jobs.run_sync(req, owner="alice")
    assert a["status"] == "succeeded" and "$artifact" in a["result"]["outputs"]
    r = plat.jobs.wait(plat.jobs.reproduce(a["id"], owner="alice")["id"])
    rep = plat.store.jobs.get(r["id"])["reproduction"]
    assert rep["verdict"] in ("exact", "numerically_equivalent") and rep["comparison"]["n_values"] > 100_000


def test_bundle_exports_and_verifies_offline_in_clean_directory(plat, inv, tmp_path):
    out = tmp_path / "bundle"
    summary = export_bundle(plat, inv["id"], out, can_read=_alice, include_data=True)
    assert summary["n_jobs"] >= 2 and summary["n_chains"] >= 1
    crate = json.loads((out / "ro-crate-metadata.json").read_text())
    root = next(e for e in crate["@graph"] if e["@id"] == "./")
    assert {"@id": "https://w3id.org/ro/wfrun/process/0.5"} in root["conformsTo"] and root["ucip:profileGaps"]
    assert any(e.get("@type") == "CreateAction" and e.get("instrument") for e in crate["@graph"])
    assert list((out / "data").iterdir())  # dataset declares a licence and data were requested
    blob = "\n".join(p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())
    assert "api_key" not in blob.lower().replace('"<removed>"', "")
    clean = tmp_path / "elsewhere" / "copy"
    shutil.copytree(out, clean)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "UCIP_HOME")}
    ok = subprocess.run([sys.executable, "-I", "verify.py", ".", "--deep"], cwd=clean, capture_output=True, text=True, env=env,
                        timeout=120)
    res = json.loads(ok.stdout)
    assert ok.returncode == 0, res
    assert res["checks"]["recompute_scores"]["status"] == "passed"
    assert all(c["status"] == "passed" for c in res["checks"].values())
    # tampering is detected
    (clean / "investigation.json").write_text((clean / "investigation.json").read_text().replace("succeeded", "SUCCEEDED", 1))
    bad = subprocess.run([sys.executable, "-I", "verify.py", "."], cwd=clean, capture_output=True, text=True, env=env, timeout=120)
    assert bad.returncode == 1 and json.loads(bad.stdout)["checks"]["manifest"]["mismatched"]


def test_bundle_without_licence_keeps_data_out(plat, inv, tmp_path):
    ds = plat.store.datasets.get(inv["dataset_id"])
    plat.store.datasets.put({**ds, "license": "unspecified"})
    try:
        s = export_bundle(plat, inv["id"], tmp_path / "b", can_read=_alice, include_data=True)
        assert not (tmp_path / "b" / "data").exists()
        assert any("no licence" in e["why"] for e in s["excluded"])
    finally:
        plat.store.datasets.put(ds)
    with pytest.raises(PermissionError):
        export_bundle(plat, inv["id"], tmp_path / "c", can_read=lambda r: can_read(Principal("bob", "researcher"), r))


def test_cache_served_investigation_is_audited_against_the_producing_jobs(plat, inv):
    """An identical investigation is served from cache. Replay compares each rerun with the job that computed the
    cached result (independent), and requires the cache hit to be an exact copy of it."""
    again = plat.discovery.run(plat.discovery.create(InvestigationRequest(question="What governs the populations?",
                                                                          dataset_id=inv["dataset_id"]),
                                                     owner="alice")["id"])
    assert again["status"] == "succeeded"
    hits = [j for j in again["jobs"] if (plat.store.jobs.get(j) or {}).get("cached_from")]
    assert hits, "the identical investigation should reuse cached results"
    rep = replay_investigation(plat, again, budget=3, owner="alice", can_read=_alice)
    first = rep["audits"][0]
    assert first["audit"] == "passed", first
    linked = [j for j in first["jobs"] if j["cache_link"]]
    assert linked, first["jobs"]
    for j in linked:
        assert j["compared_against"] != j["job_id"] and j["cache_link"]["verdict"] == "exact"
        assert j["compared_against"] == j["cache_link"]["producer_job_id"]
        assert plat.store.jobs.get(j["job_id"])["cached_from"] == j["compared_against"]
    assert all(j["comparison"]["independent_replication"] for j in first["jobs"])

    # a cache hit whose stored result no longer matches its producer fails the audit
    victim = linked[0]["job_id"]
    doc = plat.store.jobs.get(victim)
    outs = doc["result"]["outputs"]
    key = next(k for k, v in outs.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0)
    plat.store.jobs.modify(victim, lambda d: {"result": {**d["result"], "outputs": {**outs, key: outs[key] * 1.5}}})
    bad = replay_investigation(plat, again, budget=3, owner="alice", can_read=_alice)
    entry = next(j for a in bad["audits"] for j in a["jobs"] if j["job_id"] == victim)
    assert entry["cache_link"]["verdict"] != "exact" and entry["comparison"]["independent_replication"] is False
    assert "differs from its producer" in entry["comparison"]["independence_reason"]
    assert any(a["audit"] == "failed" for a in bad["audits"] if victim in [j["job_id"] for j in a["jobs"]])
