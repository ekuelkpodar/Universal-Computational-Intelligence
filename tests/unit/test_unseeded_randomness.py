"""A run that draws from an unseeded generator is not reproducible: it is flagged and never served from the cache.

Regression: most algorithms are declared deterministic (the default), and the runtime caches deterministic
algorithms even without a seed, so a seedless stochastic run (a bootstrap, a Monte Carlo) was cached and every
later identical request got the first random draw back, labelled reproducible.
"""

import uuid

from ucip.core.schemas import EngineRequest, ExecutionContext
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store


def _boot():
    # unique data per call: with a shared (PostgreSQL) store, an identical request from another test run could
    # already be in the cache
    return {"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10 + uuid.uuid4().int % 10**6 / 1e7], "n_resamples": 200}


def test_child_contexts_share_the_audit():
    ctx = ExecutionContext()
    ctx.child().rng()  # a child with no seed draws OS entropy too
    ctx.child(key=3).rng()  # derived seeds are deterministic: not counted
    ExecutionContext(seed=1).rng()
    assert ctx.rng_audit["unseeded"] == 1


def test_unseeded_stochastic_runs_are_flagged_and_not_cached(tmp_path):
    jm = JobManager(Store(tmp_path), isolation="thread", max_workers=1)
    req = EngineRequest(engine_id="statistical", algorithm_id="bootstrap_ci", inputs=_boot(), use_cache=True)
    first, again = jm.run_sync(req), jm.run_sync(req)
    assert first["status"] == again["status"] == "succeeded"
    assert first["result"]["provenance"]["unseeded_random_draws"] >= 1
    assert any("cannot be reproduced exactly" in w for w in first["result"]["warnings"])
    assert again.get("cached_from") is None  # recomputed, not the first draw served again
    seeded = req.model_copy(update={"seed": 3})
    s1, s2 = jm.run_sync(seeded), jm.run_sync(seeded)
    assert s1["result"]["provenance"]["unseeded_random_draws"] == 0 and s2.get("cached_from") == s1["id"]
    assert s2["result"]["outputs"] == s1["result"]["outputs"]
    det = EngineRequest(engine_id="numerical", algorithm_id="quad",
                        inputs={"expression": "x", "lower": 0, "upper": 1 + uuid.uuid4().int % 10**6 / 1e7},
                        use_cache=True)
    d1, d2 = jm.run_sync(det), jm.run_sync(det)  # no randomness: still cached without a seed
    assert d1["result"]["provenance"]["unseeded_random_draws"] == 0 and d2.get("cached_from") == d1["id"]
    assert not any("cannot be reproduced" in w for w in d1["result"]["warnings"])
    assert jm.close(wait_s=10)


def test_reproducing_a_seedless_random_run_explains_the_mismatch(tmp_path):
    jm = JobManager(Store(tmp_path), isolation="thread", max_workers=1)
    orig = jm.run_sync(EngineRequest(engine_id="statistical", algorithm_id="bootstrap_ci", inputs=_boot()))
    rep = jm.wait(jm.reproduce(orig["id"])["id"])
    v = rep["reproduction"]
    assert v["comparison"]["unseeded_random_draws"]["a"] >= 1 and v["comparison"]["unseeded_random_draws"]["b"] >= 1
    assert v["identical_outputs"] is False and v["verdict"] == "different" and "unseeded generator" in v["note"]
    seeded = jm.run_sync(EngineRequest(engine_id="statistical", algorithm_id="bootstrap_ci", inputs=_boot(), seed=5,
                                       use_cache=False))
    again = jm.wait(jm.reproduce(seeded["id"])["id"])["reproduction"]
    assert again["identical_outputs"] is True and "note" not in again
    assert again["comparison"]["unseeded_random_draws"] == {"a": 0, "b": 0}
    assert jm.close(wait_s=10)
