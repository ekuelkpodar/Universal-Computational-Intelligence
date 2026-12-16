"""Prometheus metrics and OpenTelemetry tracing."""

import re
import time

import pytest
from fastapi.testclient import TestClient
from ucip.api.app import create_app
from ucip.runtime import metrics
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store


def test_metric_types_render_in_exposition_format():
    reg = metrics.Registry()
    c = reg.add(metrics.Counter("t_total", "help", ("a",)))
    h = reg.add(metrics.Histogram("t_seconds", "help", ("a",), buckets=(0.1, 1)))
    reg.add(metrics.Gauge("t_gauge", "help", lambda: 3))
    reg.add(metrics.Gauge("t_broken", "help", lambda: 1 / 0))
    c.inc(a='x"y\nz')
    c.inc(2, a="b")
    for v in (0.05, 0.5, 5):
        h.observe(v, a="q")
    text = reg.render()
    assert '# TYPE t_total counter' in text and 't_total{a="x\\"y\\nz"} 1' in text and 't_total{a="b"} 2' in text
    assert 't_seconds_bucket{a="q",le="0.1"} 1' in text and 't_seconds_bucket{a="q",le="1"} 2' in text
    assert 't_seconds_bucket{a="q",le="+Inf"} 3' in text and 't_seconds_count{a="q"} 3' in text
    assert 't_seconds_sum{a="q"} 5.55' in text and "t_gauge 3" in text and "# TYPE t_broken gauge" in text
    with pytest.raises(ValueError):
        c.inc(b="wrong label")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("UCIP_API_KEYS", "obs-admin:admin:ops,obs-view:viewer:grafana")
    plat = Platform(store=Store(tmp_path_factory.mktemp("obs")), isolation="thread", max_workers=2)
    yield TestClient(create_app(plat, serve_web=False))
    mp.undo()


V = {"X-API-Key": "obs-view"}
A = {"X-API-Key": "obs-admin"}


def _wait(client, job_id):
    for _ in range(200):
        j = client.get(f"/api/v1/jobs/{job_id}", headers=A).json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def _value(text, name, **labels):
    sel = ",".join(f'{k}="{v}"' for k, v in labels.items())
    m = re.search(rf"^{re.escape(name)}\{{{re.escape(sel)}\}} (\S+)$", text, re.M)
    return float(m.group(1)) if m else 0.0


def test_metrics_endpoint_counts_requests_and_jobs(client):
    assert client.get("/api/v1/metrics").status_code == 401  # same auth as the rest of the API
    before = client.get("/api/v1/metrics", headers=V).text
    client.get("/api/v1/engines/mathematical", headers=V)
    client.get("/api/v1/engines/no-such-engine", headers=V)
    body = {"algorithm_id": "quad", "inputs": {"expression": "x^2", "lower": 0, "upper": 3}, "use_cache": False}
    job = client.post("/api/v1/engines/numerical/execute", json=body, headers=A).json()
    assert _wait(client, job["id"])["status"] == "succeeded"
    text = client.get("/api/v1/metrics", headers=V).text

    route = "/api/v1/engines/{engine_id}"  # the template, never the raw path
    assert _value(text, "ucip_http_requests_total", method="GET", route=route, status="200") >= 1
    assert _value(text, "ucip_http_requests_total", method="GET", route=route, status="404") >= 1
    assert "no-such-engine" not in text
    assert (_value(text, "ucip_jobs_finished_total", engine="numerical", status="succeeded", failure_kind="")
            == _value(before, "ucip_jobs_finished_total", engine="numerical", status="succeeded", failure_kind="") + 1)
    assert _value(text, "ucip_jobs_submitted_total", engine="numerical", algorithm="quad") >= 1
    assert (_value(text, "ucip_job_duration_seconds_bucket", engine="numerical", le="+Inf")
            == _value(text, "ucip_job_duration_seconds_count", engine="numerical"))
    assert re.search(r"^ucip_job_queue_depth \d+$", text, re.M) and re.search(r"^ucip_job_workers 2$", text, re.M)


def test_job_span_is_linked_to_the_submitting_request(client):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    body = {"algorithm_id": "quad", "inputs": {"expression": "x^3", "lower": 0, "upper": 1}, "use_cache": False}
    job = client.post("/api/v1/engines/numerical/execute", json=body, headers=A).json()
    assert job.get("trace", {}).get("traceparent")
    _wait(client, job["id"])
    for _ in range(50):
        spans = exporter.get_finished_spans()
        job_spans = [s for s in spans if s.name == "ucip.job" and s.attributes.get("ucip.job_id") == job["id"]]
        if job_spans:
            break
        time.sleep(0.05)
    http = [s for s in spans if s.name == "HTTP POST /api/v1/engines/{engine_id}/execute"]
    assert job_spans and http
    js = job_spans[0]
    assert js.attributes["ucip.engine"] == "numerical" and js.attributes["ucip.status"] == "succeeded"
    assert js.context.trace_id == http[-1].context.trace_id and js.parent is not None


def test_engine_catalog_cache_follows_enabled_state(client):
    def enabled(engine_id):
        return {e["id"]: e["enabled"] for e in client.get("/api/v1/engines", headers=V).json()}[engine_id]

    first = client.get("/api/v1/engines", headers=V)
    assert first.headers["content-type"] == "application/json" and len(first.json()) == 40
    assert enabled("signal_processing") is True
    try:
        assert client.post("/api/v1/engines/signal_processing/enabled", json={"enabled": False}, headers=A).status_code == 200
        assert enabled("signal_processing") is False
        assert [e["id"] for e in client.get("/api/v1/engines?subsystem=no-such", headers=V).json()] == []
    finally:
        client.post("/api/v1/engines/signal_processing/enabled", json={"enabled": True}, headers=A)
    assert enabled("signal_processing") is True


def test_forkserver_preload_warms_the_worker_path():
    import sys

    import ucip.runtime._preload  # noqa: F401
    from ucip.core.engine import _platform_string, package_version
    from ucip.runtime.jobs import threadpool_controller

    # forked workers inherit these instead of redoing them for every job
    assert "ucip.runtime.jobs" in sys.modules and "sympy.codegen" in sys.modules
    assert package_version.cache_info().currsize >= 2 and _platform_string.cache_info().currsize == 1
    assert threadpool_controller() is threadpool_controller()


def test_security_headers_and_body_limit(client):
    for r in (client.get("/api/v1/health"), client.get("/api/v1/engines"),  # 200, 401
              client.get("/api/v1/engines/nope", headers=V), client.get("/api/v1/no-such-route", headers=V)):
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer"
        assert r.headers.get_list("x-content-type-options") == ["nosniff"]  # added once, never duplicated
    big = client.post("/api/v1/engines/numerical/execute", headers={**A, "content-length": str(21 * 1024 * 1024)},
                      content=b"{}")
    assert big.status_code == 413 and big.json() == {"detail": "request body too large"}
    assert big.headers["x-content-type-options"] == "nosniff"
    text = client.get("/api/v1/metrics", headers=V).text
    assert 'route="unmatched"' in text and "no-such-route" not in text


def test_schemas_are_fresh_copies():
    from ucip.core.registry import get_registry

    eng = get_registry().get("numerical")
    s1 = eng.get_input_schema("quad")
    s1["properties"].clear()
    assert eng.get_input_schema("quad")["properties"]  # a caller's change never reaches the cache
