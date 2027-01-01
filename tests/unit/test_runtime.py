import pandas as pd
import pytest
from ucip.core.errors import InputValidationError
from ucip.core.schemas import EngineRequest
from ucip.runtime.datasets import DatasetRegistry
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store


@pytest.fixture
def store(tmp_path, isolated_database_url):
    return Store(tmp_path, database_url=isolated_database_url)  # no records (or cache) from other tests


def _ode_request(**kw):
    return EngineRequest(engine_id="numerical", algorithm_id="ode_solve",
                         inputs={"equations": {"y": "-k*y"}, "initial_conditions": {"y": 1.0}, "t_span": [0, 1]},
                         parameters={"parameters": {"k": 2.0}, "n_points": 11}, **kw)


@pytest.mark.parametrize("isolation", ["thread", "process"])
def test_job_lifecycle_and_cache(store, isolation):
    jm = JobManager(store, isolation=isolation, max_workers=2)
    job = jm.run_sync(_ode_request())
    assert job["status"] == "succeeded", job.get("error")
    y = job["result"]["outputs"]["y"]["y"]
    assert abs(y[-1] - 0.1353352832) < 1e-6
    again = jm.run_sync(_ode_request())
    assert again["message"] == "cache hit" and again["result"]["cached"]


def test_process_timeout_and_validation(store):
    jm = JobManager(store, isolation="process", max_workers=1)
    bad = jm.run_sync(EngineRequest(engine_id="numerical", algorithm_id="ode_solve", inputs={"equations": {}}))
    assert bad["status"] == "failed" and "invalid input" in bad["error"]
    slow = EngineRequest(engine_id="numerical", algorithm_id="heat_equation_1d", parameters={"nx": 4000, "t_final": 50.0, "dt": 1e-5},
                         timeout_s=1.0, use_cache=False)
    j = jm.run_sync(slow)
    assert j["status"] == "timed_out"


def test_dataset_ingest_profile_and_refs(store):
    reg = DatasetRegistry(store)
    df = pd.DataFrame({"t": [0, 1, 2, 3], "x": [1.0, 2.0, None, 4.0], "id": [1, 2, 3, 4]})
    ds = reg.register_dataframe(df, "toy")
    assert ds["profile"]["n_rows"] == 4 and ds["missingness"]["x"] == 0.25
    v2 = reg.transform(ds["id"], [{"op": "fillna", "method": "mean", "columns": ["x"]}])
    assert v2["version"] == 2 and v2["parent_id"] == ds["id"]
    jm = JobManager(store, isolation="thread", max_workers=1)
    job = jm.run_sync(EngineRequest(engine_id="numerical", algorithm_id="differentiate",
                                    inputs={"expression": "x^2", "at": {"$ref": f"dataset:{v2['id']}#t"}}))
    assert job["status"] == "succeeded"
    assert job["result"]["dataset_refs"] == [v2["id"]]
    with pytest.raises(InputValidationError, match="not accepted"):
        reg.register_bytes(b"\x80\x04K\x01.", "evil.pkl")


def test_cancel_queued(store):
    jm = JobManager(store, isolation="thread", max_workers=1)
    long = EngineRequest(engine_id="numerical", algorithm_id="heat_equation_1d", parameters={"nx": 3000, "t_final": 5.0, "dt": 1e-4},
                         use_cache=False)
    j1 = jm.submit(long)
    j2 = jm.submit(_ode_request(use_cache=False))
    jm.cancel(j2["id"])
    jm.cancel(j1["id"])
    assert jm.wait(j2["id"])["status"] == "cancelled"
    assert jm.wait(j1["id"], timeout=30)["status"] == "cancelled"
