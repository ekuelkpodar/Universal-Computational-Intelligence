"""Versioned JSON Schema contracts and the Network Dynamics → UCIP → Critical Infrastructure Intelligence fixture
with an independent approval boundary (M7)."""

import copy
import json
from datetime import UTC, datetime, timedelta

import pytest
from ucip.contracts import NAMES, ContractError, schema, validate
from ucip.integrations import critical_infrastructure as cii
from ucip.integrations.approval_boundary import ApprovalAuthority
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store


def test_every_contract_is_a_valid_versioned_schema():
    import jsonschema

    for n in NAMES:
        s = schema(n)
        jsonschema.Draft202012Validator.check_schema(s)
        assert s["$id"].endswith(f"/v1/{n}.schema.json") and s["version"] == "1.0.0"


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    a, b, stream = cii.snapshots_from_study()
    plat = Platform(store=Store(tmp_path_factory.mktemp("cii"), database_url=""), isolation="thread", max_workers=2)
    req = cii.run_request(a, b)
    finding = cii.ucip_finding(plat, req)
    yield {"a": a, "b": b, "stream": stream, "req": req, "finding": finding, "plat": plat}
    plat.jobs.close()


def test_inputs_and_outputs_conform(flow):
    validate("graph-snapshot", flow["a"])
    validate("event-stream", flow["stream"])
    validate("run-request", flow["req"])
    assert flow["finding"]["status"] == "succeeded"
    validate("result-summary", flow["finding"])
    assert flow["a"]["provenance"]["synthetic"] is True


def test_semantic_rules_beyond_the_schema(flow):
    bad = copy.deepcopy(flow["stream"])
    bad["events"][0]["ingest_time"] = bad["events"][0]["event_time"] - 1
    with pytest.raises(ContractError, match="ingested before"):
        validate("event-stream", bad)
    snap = copy.deepcopy(flow["a"])
    snap["edges"].append({"source": 10_000, "target": 0})
    with pytest.raises(ContractError, match="unlisted nodes"):
        validate("graph-snapshot", snap)
    with pytest.raises(ContractError):
        validate("run-request", {**flow["req"], "engine_id": "Bad Engine"})


def test_actions_are_gated_by_the_independent_boundary_and_stay_disabled(flow, monkeypatch):
    import socket

    def no_network(*a, **k):
        raise AssertionError("the fixture must not touch the network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    auth = ApprovalAuthority()
    prop = cii.propose_action(flow["finding"])
    assert cii.execute_with_approval(prop, None, auth.public_key)["status"] == "blocked"
    with pytest.raises(PermissionError, match="own request"):
        auth.decide(prop, approver=prop["requester"], approve=True, rationale="self")
    ok = auth.decide(prop, approver="duty-officer", approve=True, rationale="fixture review")
    validate("approval-decision", ok)
    assert cii.execute_with_approval(prop, ok, auth.public_key)["status"] == "dry_run"  # external actions disabled
    deny = auth.decide(prop, approver="duty-officer", approve=False, rationale="no")
    assert cii.execute_with_approval(prop, deny, auth.public_key)["status"] == "denied"
    # UCIP cannot forge: a decision signed by another key, edited, for another request, or expired is refused
    other = ApprovalAuthority().decide(prop, approver="duty-officer", approve=True, rationale="x")
    assert "signature" in cii.execute_with_approval(prop, other, auth.public_key)["reason"]
    tampered = {**ok, "rationale": "edited after signing"}
    assert "signature" in cii.execute_with_approval(prop, tampered, auth.public_key)["reason"]
    assert "different request" in cii.execute_with_approval({**prop, "scope": "everything"}, ok, auth.public_key)["reason"]
    old = auth.decide(prop, approver="duty-officer", approve=True, rationale="x",
                      now=datetime.now(UTC) - timedelta(hours=2))
    assert "expired" in cii.execute_with_approval(prop, old, auth.public_key)["reason"]
    assert cii.EXTERNAL_ACTIONS_ENABLED is False


def test_discovery_summary_conforms(tmp_path):
    import sys

    import numpy as np
    import pandas as pd
    from ucip.evidence.summary import summarize

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_forecast_scoring_e2e import _run_fixed

    plat = Platform(store=Store(tmp_path, database_url=""), isolation="thread", max_workers=2)
    try:
        df = pd.DataFrame({"t": np.arange(24.0), "x": np.r_[np.zeros(20), [10.0, 11, 12, 13]]})
        doc, _ = _run_fixed(plat, df, {"x": "1"}, 20)
        s = summarize(doc)
        validate("result-summary", s)
        assert s["timeline"]["initialization"]["time"] == 19.0
        assert s["timeline"]["forecast"] == {"start": 20.0, "end": 23.0, "n": 4}
        fixed = next(c for c in s["candidates"] if c["name"] == "fixed")
        assert fixed["native_errors"]["x"]["rmse"] == pytest.approx(9.0, abs=1e-5)  # copied, not recomputed
        assert fixed["uncertainty"] is None and fixed["uncertainty_reason"]
        assert fixed["checks"]["failed"] >= 2 and not s["legacy"]
        legacy = summarize({**doc, "scoring_policy": None})
        assert legacy["legacy"] and legacy["warnings"]
        validate("result-summary", legacy)
        validate("result-summary", summarize({"id": "old", "status": "succeeded"}))  # minimal legacy record
        json.dumps(s)
    finally:
        plat.jobs.close()


def test_bundle_metadata_conforms(tmp_path):
    meta = {"@context": "https://w3id.org/ro/crate/1.1/context",
            "@graph": [{"@id": "ro-crate-metadata.json"},
                       {"@id": "./", "ucip:bundleSchema": "ucip.research-bundle/1", "hasPart": []}]}
    validate("evidence-bundle", meta)
    with pytest.raises(ContractError):
        validate("evidence-bundle", {"@context": "x", "@graph": [{"@id": "./"}, {"@id": "y"}]})
