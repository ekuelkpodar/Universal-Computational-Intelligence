"""Isolated workers have no outbound network unless the algorithm needs approved external access (M6)."""

import multiprocessing as mp
import socket

from ucip.core.schemas import EngineRequest
from ucip.runtime.jobs import JobManager, deny_network
from ucip.runtime.store import Store


def _probe(q):
    how = deny_network()
    try:
        socket.create_connection(("127.0.0.1", 9), timeout=1)
        q.put((how, "connected"))
    except Exception as exc:  # noqa: BLE001
        q.put((how, type(exc).__name__))
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        q.put("socket-created")
    except PermissionError:
        q.put("socket-refused")


def test_deny_network_in_a_child_process():
    q = mp.get_context("spawn").Queue()
    p = mp.get_context("spawn").Process(target=_probe, args=(q,))
    p.start()
    p.join(30)
    how, outcome = q.get(timeout=5)
    assert how in ("namespace", "python-guard")
    assert outcome != "connected"
    assert q.get(timeout=5) == "socket-refused"


def test_process_jobs_record_network_isolation(tmp_path):
    jm = JobManager(Store(tmp_path, database_url=""), max_workers=1, isolation="process")
    try:
        job = jm.submit(EngineRequest(engine_id="numerical", algorithm_id="quad", use_cache=False,
                                      inputs={"expression": "x^2", "lower": 0, "upper": 1}))
        done = jm.wait(job["id"], timeout=120)
    finally:
        jm.close()
    assert done["status"] == "succeeded"
    assert done["limits"]["network"] in ("namespace", "python-guard")
