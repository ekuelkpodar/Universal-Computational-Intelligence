"""REST API (auth, roles, jobs, datasets, workflows, provenance), SDK local backend, MCP tools, knowledge graph."""

import asyncio
import io
import json
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ucip.api.app import create_app
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store


@pytest.fixture(scope="module")
def plat(tmp_path_factory, isolated_database_url_module):
    # a database of its own: under UCIP_DATABASE_URL a shared result cache would serve some jobs from earlier runs
    store = Store(tmp_path_factory.mktemp("api"), database_url=isolated_database_url_module)
    platform = Platform(store=store, isolation="thread", max_workers=2)
    yield platform
    assert platform.close(wait_s=30)  # before the database is dropped


@pytest.fixture(scope="module")
def client(plat, monkeypatch_module):
    monkeypatch_module.setenv("UCIP_API_KEYS", "admin-key:admin:alice,res-key:researcher:bob,view-key:viewer:carol")
    return TestClient(create_app(plat, serve_web=False))


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


A = {"X-API-Key": "admin-key"}
R = {"X-API-Key": "res-key"}
V = {"X-API-Key": "view-key"}


def test_auth_and_roles(client):
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/engines").status_code == 401
    assert client.get("/api/v1/engines", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/engines", headers=V).status_code == 200
    body = {"algorithm_id": "quad", "inputs": {"expression": "x^2", "lower": 0, "upper": 3}}
    assert client.post("/api/v1/engines/numerical/execute", json=body, headers=V).status_code == 403
    assert client.get("/api/v1/admin/audit", headers=R).status_code == 403
    assert client.get("/api/v1/admin/audit", headers=A).status_code == 200


def test_execute_job_provenance_and_cache(client):
    body = {"algorithm_id": "quad", "inputs": {"expression": "x^2", "lower": 0, "upper": 3}}
    r = client.post("/api/v1/engines/numerical/execute?wait=30", json=body, headers=R)
    assert r.status_code == 202
    job = r.json()
    assert job["status"] == "succeeded"
    assert abs(job["result"]["outputs"]["value"] - 9.0) < 1e-10
    prov = client.get(f"/api/v1/jobs/{job['id']}/provenance", headers=R).json()
    assert "activity" in prov and "entity" in prov
    again = client.post("/api/v1/engines/numerical/execute?wait=30", json=body, headers=R).json()
    assert again["message"] == "cache hit"
    # viewer cannot read another user's job
    assert client.get(f"/api/v1/jobs/{job['id']}", headers=V).status_code in (403, 404)


def test_unsafe_expression_and_unknown_engine(client):
    bad = {"algorithm_id": "quad", "inputs": {"expression": "__import__('os').system('id')", "lower": 0, "upper": 1}}
    r = client.post("/api/v1/engines/numerical/execute?wait=30", json=bad, headers=R).json()
    assert r["status"] == "failed"
    assert client.get("/api/v1/engines/nope", headers=R).status_code == 404


def test_dataset_upload_preview_and_pickle_rejected(client):
    df = pd.DataFrame({"a": np.arange(50), "b": np.arange(50) * 2.0})
    buf = io.BytesIO(df.to_csv(index=False).encode())
    r = client.post("/api/v1/datasets", files={"file": ("d.csv", buf, "text/csv")}, data={"name": "d"}, headers=R)
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["profile"]["n_rows"] == 50
    assert len(client.get(f"/api/v1/datasets/{ds['id']}/preview", headers=R).json()["rows"]) > 0
    bad = client.post("/api/v1/datasets", files={"file": ("x.pkl", io.BytesIO(b"\x80\x04K\x01."), "application/octet-stream")},
                      headers=R)
    assert bad.status_code in (400, 422)
    # validate resolves dataset references exactly as execute does
    ref = {"algorithm_id": "descriptive", "inputs": {"data": {"b": {"$ref": f"dataset:{ds['id']}#b"}}}}
    v = client.post("/api/v1/engines/statistical/validate", json=ref, headers=R).json()
    assert v["valid"], v


def test_non_utf8_upload_says_how_to_fix_it(client):
    latin1 = "name,value\nZürich,1\n".encode("latin-1")  # a typical spreadsheet export in a legacy encoding
    r = client.post("/api/v1/datasets", files={"file": ("d.csv", io.BytesIO(latin1), "text/csv")}, headers=R)
    assert r.status_code == 422
    msg = r.json()["detail"]
    assert "not UTF-8 text (byte 0xfc at position 12, line 2)" in msg and "CSV UTF-8" in msg and "UnicodeDecodeError" not in msg


def test_recommend_rejects_unknown_objective(client):
    assert client.post("/api/v1/recommend", json={"objective": "astrology"}, headers=R).status_code == 422
    assert client.post("/api/v1/recommend", json={"objective": "regress"}, headers=R).status_code == 200


def test_workflow_save_execute(client):
    wf = {"name": "api wf", "nodes": [
        {"id": "q", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "x", "lower": 0, "upper": 2}}]}
    saved = client.post("/api/v1/workflows", json=wf, headers=R).json()
    run = client.post(f"/api/v1/workflows/{saved['id']}/execute", headers=R).json()
    for _ in range(100):
        doc = client.get(f"/api/v1/workflow-runs/{run['run_id']}", headers=R).json()
        if doc["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.1)
    assert doc["status"] == "succeeded"
    # replay runs in the background and reports whether outputs were reproduced
    r = client.post(f"/api/v1/workflow-runs/{run['run_id']}/replay", headers=R)
    assert r.status_code == 202 and r.json()["status"] == "queued"
    rid = r.json()["run_id"]
    for _ in range(100):
        rep = client.get(f"/api/v1/workflow-runs/{rid}", headers=R).json()
        if rep["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.1)
    assert rep["status"] == "succeeded" and rep["replay_of"] == run["run_id"] and rep["reproduced"] is True
    res = client.get("/api/v1/resources", headers=R).json()
    assert res["orchestrations"]["submitted"] >= 2 and res["orchestrations"]["failed"] == 0


def test_execute_memory_option_validated(client):
    body = {"algorithm_id": "quad", "inputs": {"expression": "x", "lower": 0, "upper": 1}, "memory_mb": 10**7}
    assert client.post("/api/v1/engines/numerical/execute", json=body, headers=R).status_code == 422
    body["memory_mb"] = 512
    job = client.post("/api/v1/engines/numerical/execute?wait=30", json=body, headers=R).json()
    assert job["status"] == "succeeded" and "limits" in job


def test_hypothesis_governance_via_api(client):
    h = client.post("/api/v1/hypotheses", json={"statement": "x drives y", "status": "under_investigation"}, headers=R).json()
    r = client.post(f"/api/v1/hypotheses/{h['id']}/status", json={"status": "provisionally_supported", "reason": "?"}, headers=R)
    assert r.status_code == 422  # no supporting evidence yet
    client.post(f"/api/v1/hypotheses/{h['id']}/evidence", json={"kind": "supporting", "description": "fit", "source": "s1"}, headers=R)
    r = client.post(f"/api/v1/hypotheses/{h['id']}/status", json={"status": "provisionally_supported", "reason": "fit"}, headers=R)
    assert r.status_code == 200
    r = client.post(f"/api/v1/hypotheses/{h['id']}/status", json={"status": "independently_replicated", "reason": "?"}, headers=R)
    assert r.status_code == 422  # one source only


def test_knowledge_graph(client):
    q = "SELECT ?e WHERE { ?e a <https://applied-insight.org/ucip#Engine> } LIMIT 100"
    r = client.post("/api/v1/knowledge/query", json={"sparql": q}, headers=V)
    assert r.status_code == 200, r.text
    assert len(r.json()["rows"]) >= 10
    bad = client.post("/api/v1/knowledge/query", json={"sparql": "DELETE WHERE { ?s ?p ?o }"}, headers=V)
    assert bad.status_code in (400, 422)
    g = client.get("/api/v1/knowledge/graph?limit=200", headers=V).json()
    assert g["nodes"]


def test_knowledge_graph_filtered_per_reader(client):
    """bob's hypothesis (and its link to bob's dataset) is invisible to carol, visible to bob and admins."""
    buf = io.BytesIO(pd.DataFrame({"a": [1, 2, 3]}).to_csv(index=False).encode())
    ds = client.post("/api/v1/datasets", files={"file": ("p.csv", buf, "text/csv")}, data={"name": "private"}, headers=R).json()
    private_statement = "zebrafish fin regrowth scales with cortisol"
    h = client.post("/api/v1/hypotheses", json={"statement": private_statement, "related_datasets": [ds["id"]]}, headers=R)
    assert h.status_code in (200, 201), h.text
    q = ("SELECT ?h ?d WHERE { ?h a <https://applied-insight.org/ucip#Hypothesis> . "
         "OPTIONAL { ?h <https://applied-insight.org/ucip#ANALYZES_DATASET> ?d } }")

    def seen(headers):
        rows = client.post("/api/v1/knowledge/query", json={"sparql": q}, headers=headers).json()["rows"]
        text = json.dumps(rows) + json.dumps(client.post("/api/v1/knowledge/query", json={"search": "zebrafish"},
                                                         headers=headers).json())
        return h.json()["id"].lower() in text.lower() or "zebrafish" in text, ds["id"].lower() in text.lower()

    assert seen(R) == (True, True)
    assert seen(A) == (True, True)
    assert seen(V) == (False, False)
    graph = client.get("/api/v1/knowledge/graph?limit=5000", headers=V).text
    assert "zebrafish" not in graph and ds["id"].lower() not in graph.lower()


def test_sdk_local(tmp_path):
    from ucip.sdk import UCIP

    u = UCIP.local(home=tmp_path, isolation="thread")
    res = u.run("numerical", "quad", expression="sin(x)", lower=0, upper=float(np.pi))
    assert res.ok and abs(res.outputs["value"] - 2.0) < 1e-10
    assert u.reproduce(res.job["id"])["identical_outputs"] is True


def test_mcp_tools(plat):
    from ucip.mcp.server import build_server

    srv = build_server(plat)
    tools = asyncio.run(srv.list_tools())
    names = {t.name for t in tools}
    assert {"list_engines", "run_algorithm", "investigate", "knowledge_query"} <= names
    assert not any("shell" in n or "exec" in n for n in names)


def test_mcp_tool_failures_reach_the_client(plat):
    """A deliberate failure comes back with its reason; the library would otherwise show only "Error executing tool"."""
    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
    from ucip.mcp.server import build_server

    srv = build_server(plat)
    cases = [
        ("describe_algorithm", {"engine_id": "nope", "algorithm_id": "x"}, "unknown engine 'nope'"),
        ("describe_algorithm", {"engine_id": "numerical", "algorithm_id": "nope"}, "has no algorithm 'nope'"),
        ("get_job", {"job_id": "job_missing"}, "job job_missing not found"),
    ]
    for name, args, reason in cases:
        with pytest.raises(ToolError) as err:
            asyncio.run(srv.call_tool(name, args))
        assert not isinstance(err.value, UnexpectedToolError), name
        assert str(err.value) == reason or reason in str(err.value), (name, str(err.value))


def test_external_connection_needs_approval(client, monkeypatch):
    monkeypatch.delenv("UCIP_INDUSTRIAL_ENDPOINTS", raising=False)
    body = {"algorithm_id": "opcua_read", "inputs": {"endpoint": "opc.tcp://127.0.0.1:4840", "nodes": {"t": "ns=2;i=2"}}}
    r = client.post("/api/v1/engines/digital_twin/execute", json=body, headers=R)
    assert r.status_code == 403 and "external_connection" in r.json()["detail"]
    assert client.post("/api/v1/engines/digital_twin/execute", json={**body, "approvals": ["paid_service"]},
                       headers=R).status_code == 422
    job = client.post("/api/v1/engines/digital_twin/execute?wait=30", json={**body, "approvals": ["external_connection"]},
                      headers=R).json()
    assert job["status"] == "failed" and "allow-list" in str(job["error"] if "error" in job else job["result"]["errors"])
    log = client.get("/api/v1/admin/audit", headers=A).json()
    entries = log if isinstance(log, list) else log.get("items", log.get("entries", []))
    assert any(e.get("action") == "approval_granted" for e in entries)


def test_malformed_request_is_not_echoed_back(client):
    """A 422 for a malformed body names each problem (type, loc, msg) without copying the request into the answer."""
    big = {"algorithm_oops": "quad", "inputs": {"rows": ["secret-looking-value"] * 500}}
    r = client.post("/api/v1/engines/numerical/execute", json=big, headers={"X-API-Key": "res-key"})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail == [{"type": "missing", "loc": ["body", "algorithm_id"], "msg": "Field required"}]
    assert "secret-looking-value" not in r.text


def test_remote_sdk_raises_the_error_the_server_named(client):
    """Remote mode raises the same error classes as local mode, with the server's message instead of raw JSON."""
    from ucip.core.errors import EngineNotFoundError, InputValidationError, UCIPError
    from ucip.sdk.client import UCIP, _Remote

    remote = _Remote.__new__(_Remote)
    remote.c = TestClient(client.app, base_url="http://testserver/api/v1", headers={"X-API-Key": "res-key"})
    sdk = UCIP(remote)
    with pytest.raises(EngineNotFoundError, match=r"^HTTP 404: unknown engine 'nope'$"):
        sdk.engine("nope")
    with pytest.raises(InputValidationError) as bad:
        sdk._b.upload("name,value\nZürich,1\n".encode("latin-1"), "d.csv")
    assert bad.value.status_code == 422 and "is not UTF-8 text" in str(bad.value) and "{" not in str(bad.value)
    # FastAPI's own 422 (a malformed body) has no error class: plain UCIPError, locations without "body"
    with pytest.raises(UCIPError) as malformed:
        remote._j(remote.c.post("/engines/numerical/execute", json={"inputs": {}}))
    assert type(malformed.value) is UCIPError and str(malformed.value) == "HTTP 422: algorithm_id: Field required"
