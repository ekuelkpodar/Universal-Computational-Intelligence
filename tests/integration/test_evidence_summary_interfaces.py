"""The evidence summary is served consistently by the REST API (and OpenAPI), SDK, CLI and MCP, and the web
client expects the same schema id (M7)."""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ucip.api.app import create_app
from ucip.evidence.summary import SCHEMA
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from test_forecast_scoring_e2e import _run_fixed  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    home = tmp_path_factory.mktemp("ev")
    plat = Platform(store=Store(home, database_url=""), isolation="thread", max_workers=2)
    df = pd.DataFrame({"t": np.arange(24.0), "x": np.r_[np.zeros(20), [10.0, 11, 12, 13]]})
    doc, _ = _run_fixed(plat, df, {"x": "1"}, 20)
    plat.store.research_projects.update(doc["id"], owner=None)  # visible to the MCP principal too
    yield plat, doc["id"], home
    plat.jobs.close()


def test_api_openapi_and_web_agree(setup):
    plat, rid, _ = setup
    c = TestClient(create_app(plat, serve_web=False))
    s = c.get(f"/api/v1/discovery/runs/{rid}/summary").json()
    assert s["schema"] == SCHEMA and s["run_id"] == rid
    assert "/api/v1/discovery/runs/{run_id}/summary" in c.get("/api/v1/openapi.json").json()["paths"]
    ts = (ROOT / "apps/web/src/lib/evidence.ts").read_text()
    assert f"SUPPORTED_SCHEMA = '{SCHEMA}'" in ts
    exp = s["series"]["full_resolution_export"]
    r = c.get(exp)
    assert r.status_code == 200 and r.headers["x-sha256"] == s["reproducibility"]["evidence_sha256"]
    assert c.get("/api/v1/discovery/runs/nope/summary").status_code == 404


def test_sdk_cli_and_mcp_agree(setup, monkeypatch, capsys):
    plat, rid, home = setup
    from ucip.cli import main
    from ucip.mcp.server import build_server
    from ucip.sdk.client import UCIP

    via_api = TestClient(create_app(plat, serve_web=False)).get(f"/api/v1/discovery/runs/{rid}/summary").json()
    sdk = UCIP(__import__("ucip.sdk.client", fromlist=["_Local"])._Local.__new__(
        __import__("ucip.sdk.client", fromlist=["_Local"])._Local))
    sdk._b.p = plat
    assert sdk.evidence_summary(rid) == via_api
    monkeypatch.setenv("UCIP_HOME", str(home))
    monkeypatch.setenv("UCIP_DATABASE_URL", "")
    assert main(["evidence-summary", rid]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == rid
    srv = build_server(plat)
    assert "get_evidence_summary" in {t.name for t in asyncio.run(srv.list_tools())}


def test_mcp_applies_the_read_rule(setup):
    plat, _, _ = setup
    from ucip.mcp.server import build_server

    jid = plat.store.jobs.put({"status": "succeeded", "owner": "someone-else", "engine_id": "numerical",
                               "algorithm_id": "quad", "result": {"outputs": {"secret": 1}}})
    srv = build_server(plat)
    for tool in ("get_job", "cancel_job"):  # the MCP layer wraps the KeyError; the cause must be "not found"
        with pytest.raises(Exception) as ei:
            asyncio.run(srv.call_tool(tool, {"job_id": jid}))
        assert "not found" in repr(ei.value.__cause__ or ei.value) + str(ei.value.__context__)
    assert plat.store.jobs.get(jid)["status"] == "succeeded"  # not cancelled
