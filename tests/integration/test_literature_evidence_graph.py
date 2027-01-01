"""Local literature retrieval with passage grounding, and the evidence graph (M7)."""

import copy
import json

import pytest
from ucip.knowledge import evidence_graph as EG
from ucip.knowledge import literature as L


@pytest.fixture(scope="module")
def corpus():
    return L.load()


def test_fixture_is_licensed_and_declared_synthetic(corpus):
    assert corpus["license"] == "CC0-1.0" and "invented" in corpus["notice"]
    assert all(s["id"].startswith("SYN-") for s in corpus["sources"])


def test_grounded_answer_cites_passage_version_date_and_correction(corpus):
    a = L.answer(corpus, "does inlet pressure increase outlet flow in the Kestrel pump network?")
    assert a["status"] == "grounded" and a["generated_text"] is None
    top = a["passages"][0]
    assert (top["source_id"], top["version"], top["correction_status"]) == ("SYN-001", "2", "corrected")
    assert top["published"] == "2024-09-15" and top["locator"]["section"] == "results"
    assert top["text"] in json.dumps(corpus)  # verbatim passage, not a paraphrase
    assert a["near_conflicts"] and not a["contradictions"]  # conditional claim vs unconditional claim: flagged only
    assert any("RETRACTED" in r["citation"] for r in a["retracted_matches"])


def test_superseded_versions_only_on_request(corpus):
    latest = {(p["source_id"], p["version"]) for p in L.passages(corpus)}
    assert ("SYN-001", "1") not in latest
    assert ("SYN-001", "1") in {(p["source_id"], p["version"]) for p in L.passages(corpus, all_versions=True)}
    assert len(L.contradictions(corpus)) == 1 and len(L.contradictions(corpus, all_versions=True)) == 2


def test_irrelevant_and_retracted_only_questions_abstain(corpus):
    for q in ("what is the boiling point of mercury", "stock price forecast for next quarter"):
        a = L.answer(corpus, q)
        assert a["status"] == "abstained" and a["passages"] == [] and a["reason"]
    a = L.answer(corpus, "valve wear outlet flow variance")  # only a retracted source covers it
    assert a["status"] == "abstained" and a["retracted_matches"]


def test_contradictory_evidence_is_reported_not_resolved(corpus):
    a = L.answer(corpus, "does impeller speed change outlet flow?")
    assert a["status"] == "contested"
    (c,) = a["contradictions"]
    assert {x["direction"] for x in c["claims"]} == {"increases", "no_effect"}
    assert {p["source_id"] for p in a["passages"]} == {"SYN-005", "SYN-006"}


def test_retrieval_is_pure(corpus):
    before = copy.deepcopy(corpus)
    L.answer(corpus, "does impeller speed change outlet flow?")
    EG.build(corpus)
    assert corpus == before


def test_graph_contradictions_citations_and_traversal(corpus):
    inv = {"id": "inv_x", "question": "q", "dataset_id": "ds_1", "jobs": ["job_a", "job_b"],
           "holdout": {"variables": ["x"]},
           "candidates": [{"name": "fixed", "status": "provisionally_supported", "equations": {"x": "1"}},
                          {"name": "other", "status": "contradicted"}]}
    appr = {"decision_id": "dec_1", "decision": "approve", "request_digest": "a" * 64,
            "approver": {"id": "duty", "authority": "aegis-t2a-fixture"}}
    g = EG.build(corpus, investigations=[inv], approvals=[appr])
    cons = EG.contradictions(g)
    assert len(cons) == 2  # current (SYN-005 vs SYN-006) and historical (SYN-001 v1 vs SYN-002)
    cl = EG._id("claim", "SYN-001", "v2", "0")
    (cit,) = EG.citation(g, cl)
    assert cit["version"] == "2" and cit["published"] == "2024-09-15" and cit["correction_status"] == "corrected"
    ins = {(d["type"], d["node"].rsplit("/", 1)[-1]) for d in EG.claim_inputs(g, EG._id("claim", "inv_x", "fixed"))}
    assert {("Experiment", "inv_x"), ("Dataset", "ds_1"), ("Observation", "holdout")} <= ins
    assert {n for t, n in ins if t is None} >= {"job_a", "job_b"}
    assert (EG._id("claim", "inv_x", "other"), None, None) not in g  # only supported candidates become claims


def test_graph_conforms_to_shapes(corpus):
    pyshacl = pytest.importorskip("pyshacl")
    from rdflib import Graph
    from ucip.engines.knowledge_graph import UCIP_SHAPES_TTL

    g = EG.build(corpus)
    ok, _, text = pyshacl.validate(g, shacl_graph=Graph().parse(data=UCIP_SHAPES_TTL, format="turtle"))
    assert ok, text
    bad = EG.build(corpus)
    bad.add((EG._id("claim", "orphan"), __import__("rdflib").RDF.type, EG.U.Claim))
    assert not pyshacl.validate(bad, shacl_graph=Graph().parse(data=UCIP_SHAPES_TTL, format="turtle"))[0]


def test_literature_cannot_alter_results_approvals_or_hypotheses(tmp_path, corpus, capsys):
    import hashlib
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from ucip.cli import main
    from ucip.runtime.platform import Platform
    from ucip.runtime.store import Store

    sys.path.insert(0, str(Path(__file__).parent))
    from test_forecast_scoring_e2e import _run_fixed

    plat = Platform(store=Store(tmp_path, database_url=""), isolation="thread", max_workers=2)
    try:
        df = pd.DataFrame({"t": np.arange(24.0), "x": np.r_[np.zeros(20), [10.0, 11, 12, 13]]})
        doc, _ = _run_fixed(plat, df, {"x": "1"}, 20)

        def fingerprint():
            cols = ("research_projects", "hypotheses", "jobs", "settings")
            return {c: hashlib.sha256(json.dumps(getattr(plat.store, c).list(limit=10_000), sort_keys=True,
                                                 default=str).encode()).hexdigest() for c in cols}

        before = fingerprint()
        a = L.answer(corpus, "does impeller speed change outlet flow?")
        EG.claim_inputs(EG.build(corpus, investigations=[plat.store.research_projects.get(doc["id"])]),
                        EG._id("claim", doc["id"], "fixed"))
        assert a["status"] == "contested" and fingerprint() == before
    finally:
        plat.jobs.close()
    assert main(["literature", "boiling point of mercury"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "abstained"
