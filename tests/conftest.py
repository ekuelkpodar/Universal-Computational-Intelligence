import contextlib
import os
import tempfile
import uuid

import pytest

os.environ.setdefault("UCIP_HOME", tempfile.mkdtemp(prefix="ucip-test-"))


@contextlib.contextmanager
def isolated_store_url():
    """A database URL for a store of its own. Under UCIP_DATABASE_URL (the CI PostgreSQL job, where the suite shares
    one database, and with it the result cache) this is a fresh database dropped afterwards; otherwise "" selects
    a private SQLite file. Needed by tests that read the whole store or depend on a cold cache."""
    base = os.environ.get("UCIP_DATABASE_URL", "")
    if not base.startswith("postgresql"):
        yield ""
        return
    import psycopg

    name = f"ucip_iso_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(base, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    try:
        yield base.rsplit("/", 1)[0] + "/" + name
    finally:
        with psycopg.connect(base, autocommit=True) as c:
            c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
def isolated_database_url():
    with isolated_store_url() as url:
        yield url


@pytest.fixture(scope="module")
def isolated_database_url_module():
    with isolated_store_url() as url:
        yield url


@pytest.fixture(scope="session")
def registry():
    from ucip.core.registry import get_registry

    return get_registry()


@pytest.fixture
def run(registry):
    """Execute an algorithm in-process and assert success; returns the EngineResult."""
    from ucip.core.schemas import EngineRequest, ExecutionStatus

    def _run(engine_id, algorithm_id, seed=0, expect_success=True, **inputs):
        res = registry.get(engine_id).execute(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs, seed=seed))
        if expect_success:
            assert res.status == ExecutionStatus.SUCCEEDED, res.errors
        return res

    return _run


# --------------------------------------------------------------------------- coverage trace (M8)
# With UCIP_COVERAGE_TRACE=<path>, record which (engine, algorithm) pairs each test executed in this process, with
# the test outcome and its acceptance marker. ucip.coverage builds the algorithm registry from this trace, so a test
# counts for an algorithm only if it actually ran it.
_TRACE_PATH = os.environ.get("UCIP_COVERAGE_TRACE")
_trace: dict = {"tests": {}}
_current: list = [None]


def pytest_configure(config):
    if not _TRACE_PATH:
        return
    from ucip.core.engine import Engine

    original = Engine.execute

    def traced(self, request, ctx=None):
        res = original(self, request, ctx)
        node = _current[0]
        if node is not None:
            rec = _trace["tests"].setdefault(node, {"calls": {}, "outcome": None, "acceptance": None})
            key = f"{request.engine_id}.{request.algorithm_id}"
            st = getattr(res.status, "value", str(res.status))
            rec["calls"].setdefault(key, []).append(st)
        return res

    Engine.execute = traced


def pytest_runtest_setup(item):
    if not _TRACE_PATH:
        return
    _current[0] = item.nodeid
    rec = _trace["tests"].setdefault(item.nodeid, {"calls": {}, "outcome": None, "acceptance": None})
    m = item.get_closest_marker("acceptance")
    if m:
        rec["acceptance"] = {**m.kwargs, **({"engine": m.args[0]} if m.args else {}),
                             **({"kind": m.args[1]} if len(m.args) > 1 else {})}


def pytest_runtest_logreport(report):
    if not _TRACE_PATH:
        return
    rec = _trace["tests"].setdefault(report.nodeid, {"calls": {}, "outcome": None, "acceptance": None})
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        rec["outcome"] = "xfailed" if hasattr(report, "wasxfail") and report.skipped else report.outcome
    if report.when == "teardown":
        _current[0] = None


def pytest_collection_finish(session):
    if _TRACE_PATH:
        _trace["collected"] = [i.nodeid for i in session.items]


def pytest_sessionfinish(session, exitstatus):
    if _TRACE_PATH:
        import json

        with open(_TRACE_PATH, "w") as f:
            json.dump(_trace, f, indent=1, sort_keys=True)
