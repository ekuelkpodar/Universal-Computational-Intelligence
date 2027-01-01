"""Requests that differ only in the key order of an input object are different requests.

Algorithms read key order: a VAR's variable order sets its Cholesky ordering, a correlation matrix and a causal
graph list variables in it, and a Monte Carlo assigns seeded draws to variables in it. Reversing every input
object's keys changed the outputs of 33 of 440 algorithms, yet the job cache and the provenance input hash
sorted keys, so {"y": .., "x": ..} could be served the cached result computed for {"x": .., "y": ..}.
"""

import uuid

from ucip.core.registry import get_registry
from ucip.core.schemas import EngineRequest
from ucip.core.serialization import ordered_hash, stable_hash
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store


def _data():
    jitter = uuid.uuid4().int % 10**6 / 1e7  # unique per run: a shared PostgreSQL store may hold old entries
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.5 + jitter]
    return {"x": x, "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]}


def test_ordered_hash_keeps_key_order():
    a, b = {"x": 1, "y": {"p": 1, "q": 2}}, {"y": {"q": 2, "p": 1}, "x": 1}
    assert stable_hash(a) == stable_hash(b) and ordered_hash(a) != ordered_hash(b)
    assert ordered_hash(a) == ordered_hash({"x": 1, "y": {"p": 1, "q": 2}})


def test_reordered_inputs_are_not_served_from_each_others_cache(tmp_path):
    jm = JobManager(Store(tmp_path), isolation="thread", max_workers=1)
    d = _data()
    xy = EngineRequest(engine_id="statistical", algorithm_id="correlation", inputs={"data": d}, use_cache=True)
    yx = xy.model_copy(update={"inputs": {"data": {"y": d["y"], "x": d["x"]}}})
    first, other, again = jm.run_sync(xy), jm.run_sync(yx), jm.run_sync(xy)
    assert first["status"] == other["status"] == "succeeded"
    assert other.get("cached_from") is None  # computed for its own key order
    assert first["result"]["outputs"]["variables"] == ["x", "y"]
    assert other["result"]["outputs"]["variables"] == ["y", "x"]
    assert again.get("cached_from") == first["id"]  # the identical request is still cached
    assert first["result"]["provenance"]["input_hash"] != other["result"]["provenance"]["input_hash"]


def test_key_order_changes_seeded_monte_carlo_draws():
    """Why the hash must keep order: the same seed with the variables listed the other way round gives other
    numbers (both valid samples), so treating the two requests as one would misreport reproducibility."""
    eng = get_registry().get("simulation")
    spec = {"x": {"dist": "normal", "mean": 0, "std": 1}, "y": {"dist": "normal", "mean": 2, "std": 1}}
    rev = {"y": spec["y"], "x": spec["x"]}
    runs = [eng.execute(EngineRequest(engine_id="simulation", algorithm_id="monte_carlo", seed=1,
                                      inputs={"expression": "x - y", "inputs": s, "n_samples": 2000}))
            for s in (spec, rev)]
    assert all(r.status.value == "succeeded" for r in runs), [r.errors for r in runs]
    assert runs[0].outputs["mean"] != runs[1].outputs["mean"]
    assert runs[0].provenance.input_hash != runs[1].provenance.input_hash
