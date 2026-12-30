"""The cache key's implementation fingerprint covers shared helpers, not only the engine module."""

import uuid

from ucip.core.schemas import EngineRequest
from ucip.runtime import jobs as J
from ucip.runtime.jobs import JobManager, ucip_module_closure
from ucip.runtime.store import Store


def test_closure_includes_shared_helpers_and_lazy_imports():
    num = ucip_module_closure("ucip.engines.numerical")
    assert {"ucip.engines.numerical", "ucip.engines._shared.numeric", "ucip.core.expressions",
            "ucip.core.engine"} <= set(num)
    assert all(n == "ucip" or n.startswith("ucip.") for n in num)  # third-party code is versioned, not hashed
    assert "ucip.runtime.jobs" not in num and "ucip.api.app" not in num  # no pull-in of the whole platform
    # digital_twin imports its industrial connectors inside functions ("from ucip.engines import _industrial");
    # anomaly_detection imports graph helpers inside a function: static scanning still sees both
    assert "ucip.engines._industrial" in ucip_module_closure("ucip.engines.digital_twin")
    assert {"ucip.engines._shared.graph_caps", "ucip.engines._shared.capabilities"} <= set(
        ucip_module_closure("ucip.engines.anomaly_detection"))


def test_changing_a_helper_changes_the_digest(tmp_path, monkeypatch):
    helper = tmp_path / "helper.py"
    helper.write_text("def f():\n    return 1\n")
    monkeypatch.setattr(J, "ucip_module_closure", lambda name: {name: __file__, "ucip.fake.helper": str(helper)})
    monkeypatch.setattr(J, "_CLOSURE_DIGESTS", {})
    before = J._module_closure_digest("ucip.fake.engine")
    helper.write_text("def f():\n    return 2\n")
    monkeypatch.setattr(J, "_CLOSURE_DIGESTS", {})
    assert J._module_closure_digest("ucip.fake.engine") != before


def test_cache_misses_after_a_helper_change(tmp_path, monkeypatch):
    """Simulate an edit to a shared helper between two identical requests: the second must recompute."""
    store = Store(tmp_path)
    jm = JobManager(store, isolation="thread", max_workers=1)
    # unique bounds per run: with a shared (PostgreSQL) store an identical request from another run may be cached
    req = EngineRequest(engine_id="numerical", algorithm_id="quad",
                        inputs={"expression": "x", "lower": 0, "upper": 1 + uuid.uuid4().int % 10**6 / 1e7},
                        use_cache=True)
    first = jm.run_sync(req)
    assert jm.run_sync(req).get("cached_from") == first["id"]  # same code: a cache hit
    real = J._module_closure_digest
    monkeypatch.setattr(J, "_FINGERPRINTS", {})
    monkeypatch.setattr(J, "_module_closure_digest", lambda name: real(name) + "-helper-edited")
    after = jm.run_sync(req)
    assert after["status"] == "succeeded" and after.get("cached_from") is None
    assert after["identity"]["implementation"] != first["identity"]["implementation"]
    assert jm.close(wait_s=10)
