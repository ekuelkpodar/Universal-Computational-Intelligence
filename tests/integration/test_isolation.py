"""Process isolation, resource limits, orchestration bounds and restart recovery.

These tests run real worker processes (forkserver) and take about half a minute.
"""

import os
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest
from ucip.core.registry import get_registry
from ucip.core.schemas import EngineRequest
from ucip.core.serialization import stable_hash
from ucip.runtime.jobs import JobManager, _kill_group, classify_exit
from ucip.runtime.store import Store
from ucip.runtime.tasks import TaskRunner, recover, supervisor_alive, supervisor_tag

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="resource limits and /proc are Linux-specific")

SLOW = {"equations": {"x": "-x"}, "initial_conditions": {"x": 1.0}, "t_span": [0, 1e5], "max_step": 1e-3}


def req(engine, algo, timeout=None, seed=None, **inputs):
    return EngineRequest(engine_id=engine, algorithm_id=algo, inputs=inputs, timeout_s=timeout, seed=seed, use_cache=False)


@pytest.fixture(scope="module")
def proc_jobs(tmp_path_factory):
    return JobManager(Store(tmp_path_factory.mktemp("iso")), isolation="process", max_workers=2)


@pytest.fixture(scope="module")
def thread_jobs(tmp_path_factory):
    return JobManager(Store(tmp_path_factory.mktemp("thr")), isolation="thread", max_workers=2)


def _wait_running(jobs, job_id, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = jobs.get(job_id)
        if job["status"] == "running" and job.get("worker_pid"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not start: {jobs.get(job_id)['status']}")


def _pid_gone(pid, timeout=5):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        # a zombie still answers kill(0); treat it as gone once it is no longer running
        try:
            with open(f"/proc/{pid}/stat") as fh:
                if fh.read().split()[2] == "Z":
                    return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_process_results_match_thread_results(proc_jobs, thread_jobs):
    for r in (req("numerical", "quad", expression="exp(-x^2)", lower=-5, upper=5),
              req("stochastic_processes", "brownian_motion", seed=7, n_paths=50, n_steps=20)):
        a, b = proc_jobs.run_sync(r), thread_jobs.run_sync(r)
        assert a["status"] == b["status"] == "succeeded"
        assert stable_hash(a["result"]["outputs"]) == stable_hash(b["result"]["outputs"])


def test_limits_recorded(proc_jobs, thread_jobs):
    j = proc_jobs.run_sync(req("numerical", "quad", expression="x", lower=0, upper=1), memory_mb=256)
    lim = j["limits"]
    assert lim["isolation"] == "process" and lim["timeout_enforcement"] == "kill"
    assert lim["memory_mb"] == 256 and lim["threads"] >= 1 and lim["cpu_s"] == 2 * lim["timeout_s"]
    assert lim["address_space_limit_mb"] == 256 + lim["baseline_mb"]
    t = thread_jobs.run_sync(req("numerical", "quad", expression="x", lower=0, upper=1))
    # thread mode is honest about what it cannot enforce
    assert t["limits"]["timeout_enforcement"] == "cooperative" and t["limits"]["memory_mb"] is None


def test_timeout_kills_worker(proc_jobs):
    t0 = time.time()
    job = proc_jobs.submit(req("numerical", "ode_solve", timeout=1.5, **SLOW))
    pid = _wait_running(proc_jobs, job["id"])["worker_pid"]
    done = proc_jobs.wait(job["id"], timeout=30)
    assert done["status"] == "timed_out" and done["failure_kind"] == "timeout"
    assert time.time() - t0 < 15
    assert _pid_gone(pid)


def test_cancel_kills_worker_and_its_process_group(proc_jobs):
    job = proc_jobs.submit(req("numerical", "ode_solve", timeout=120, **SLOW))
    pid = _wait_running(proc_jobs, job["id"])["worker_pid"]
    t0 = time.time()
    while os.getpgid(pid) != pid and time.time() - t0 < 5:  # setsid() runs first thing in the worker
        time.sleep(0.02)
    assert os.getpgid(pid) == pid  # the worker leads its own process group
    t0 = time.time()
    proc_jobs.cancel(job["id"])
    done = proc_jobs.wait(job["id"], timeout=30)
    assert done["status"] == "cancelled" and done["failure_kind"] == "cancelled"
    assert time.time() - t0 < 5
    assert _pid_gone(pid)


def test_kill_group_reaches_helper_processes():
    """A job's helper processes share the worker's process group and die with it."""
    leader = subprocess.Popen(["sh", "-c", "sleep 60 & echo $!; wait"], stdout=subprocess.PIPE, text=True,
                              start_new_session=True)
    helper_pid = int(leader.stdout.readline())
    assert os.getpgid(helper_pid) == leader.pid
    _kill_group(leader)
    assert leader.wait(timeout=5) == -signal.SIGKILL
    assert _pid_gone(helper_pid)


def test_memory_budget_enforced_and_reported(proc_jobs):
    big = dict(n_paths=4999, n_steps=999)  # 5e6 path points: far beyond a 64 MB budget
    j = proc_jobs.run_sync(req("stochastic_processes", "brownian_motion", seed=1, timeout=120, **big), memory_mb=64)
    assert j["status"] == "failed", j.get("error")
    assert j["failure_kind"] == "memory_limit", j.get("error")
    assert "memory" in j["error"].lower()
    ok = proc_jobs.run_sync(req("stochastic_processes", "brownian_motion", seed=1, timeout=120, **big), memory_mb=4096)
    assert ok["status"] == "succeeded", ok.get("error")


def test_worker_crash_is_contained(proc_jobs):
    job = proc_jobs.submit(req("numerical", "ode_solve", timeout=120, **SLOW))
    pid = _wait_running(proc_jobs, job["id"])["worker_pid"]
    os.kill(pid, signal.SIGSEGV)  # what a native-code crash looks like to the supervisor
    done = proc_jobs.wait(job["id"], timeout=30)
    assert done["status"] == "failed" and done["failure_kind"] == "crash"
    assert "segmentation fault" in done["error"]
    # the manager keeps working
    assert proc_jobs.run_sync(req("numerical", "quad", expression="x", lower=0, upper=2))["status"] == "succeeded"


def test_memory_request_validated(proc_jobs):
    with pytest.raises(ValueError):
        proc_jobs.submit(req("numerical", "quad", expression="x", lower=0, upper=1), memory_mb=10)
    with pytest.raises(ValueError):
        proc_jobs.submit(req("numerical", "quad", expression="x", lower=0, upper=1), memory_mb=10**7)


def test_classify_exit():
    assert classify_exit(-signal.SIGXCPU, 100, 10)[0] == "cpu_limit"
    assert classify_exit(-signal.SIGKILL, 100, 10)[0] == "memory_limit"
    assert classify_exit(-signal.SIGABRT, 100, 10)[0] == "memory_limit"
    assert classify_exit(-signal.SIGABRT, None, 10)[0] == "crash"
    assert classify_exit(-signal.SIGSEGV, 100, 10)[0] == "crash"
    assert classify_exit(3, None, None)[0] == "crash"


# ----------------------------------------------------------------- orchestration and recovery
def test_task_runner_bounds_and_errors():
    tr = TaskRunner(max_concurrent=3, max_per_owner=2)
    gate = threading.Event()
    futs = [tr.submit("t", f"x{i}", gate.wait, 10, owner="alice") for i in range(2)]
    with pytest.raises(RuntimeError):
        tr.submit("t", "x3", gate.wait, 10, owner="alice")
    tr.submit("t", "y1", lambda: None, owner="bob").result(5)  # other users are not blocked by alice's cap
    gate.set()
    for f in futs:
        f.result(5)
    errors = []
    tr.submit("t", "z", lambda: 1 / 0, owner="alice", on_error=errors.append).result(5)
    assert isinstance(errors[0], ZeroDivisionError)
    s = tr.stats()
    assert s["failed"] == 1 and s["rejected"] == 1 and not s["active"]
    tr.shutdown()


def test_supervisor_tags():
    assert supervisor_alive(supervisor_tag())
    assert not supervisor_alive(None)
    dead = subprocess.Popen(["true"])
    dead.wait()
    assert not supervisor_alive(f"{socket.gethostname()}:{dead.pid}:deadbeef")
    assert supervisor_alive("some-other-host:1:abcd")  # cannot be checked from here: left alone


def test_recover_marks_only_orphans(tmp_path):
    store = Store(tmp_path)
    jobs = JobManager(store, isolation="thread", max_workers=1)
    dead = subprocess.Popen(["true"])
    dead.wait()
    gone = f"{socket.gethostname()}:{dead.pid}:deadbeef"
    me = supervisor_tag()
    store.jobs.put({"id": "job_orphan", "status": "running", "engine_id": "numerical", "supervisor": gone})
    store.jobs.put({"id": "job_legacy", "status": "queued", "engine_id": "numerical"})
    store.jobs.put({"id": "job_live", "status": "running", "engine_id": "numerical", "supervisor": me})
    store.workflow_runs.put({"id": "wfr_orphan", "status": "running", "supervisor": gone, "nodes": {}})
    store.workflow_runs.put({"id": "wfr_waiting", "status": "awaiting_approval", "supervisor": gone, "nodes": {}})
    store.research_projects.put({"id": "rp_orphan", "kind": "research", "status": "running", "supervisor": gone})
    store.research_projects.put({"id": "rp_live", "kind": "investigation", "status": "running", "supervisor": me})
    counts = recover(store, jobs)
    assert counts == {"jobs": 2, "workflow_runs": 1, "research_projects": 1}
    assert store.jobs.get("job_orphan")["failure_kind"] == "interrupted"
    assert store.jobs.get("job_legacy")["status"] == "failed"
    assert store.jobs.get("job_live")["status"] == "running"
    assert store.workflow_runs.get("wfr_orphan")["interrupted"] is True
    assert store.workflow_runs.get("wfr_waiting")["status"] == "awaiting_approval"  # resumable, not orphaned
    assert store.research_projects.get("rp_orphan")["status"] == "failed"
    assert store.research_projects.get("rp_live")["status"] == "running"
    assert recover(store, jobs) == {"jobs": 0, "workflow_runs": 0, "research_projects": 0}  # idempotent


def test_api_in_process_mode(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from ucip.api.app import create_app
    from ucip.runtime.platform import Platform

    monkeypatch.setenv("UCIP_API_KEYS", "iso-key:researcher:dana")
    plat = Platform(store=Store(tmp_path), isolation="process", max_workers=2)
    client = TestClient(create_app(plat, serve_web=False))
    h = {"X-API-Key": "iso-key"}
    body = {"algorithm_id": "ode_solve", "inputs": SLOW, "timeout_s": 1, "memory_mb": 512}
    job = client.post("/api/v1/engines/numerical/execute?wait=30", json=body, headers=h).json()
    assert job["status"] == "timed_out" and job["limits"]["isolation"] == "process"
    ok = client.post("/api/v1/engines/numerical/execute?wait=30", headers=h,
                     json={"algorithm_id": "quad", "inputs": {"expression": "x", "lower": 0, "upper": 2}}).json()
    assert ok["status"] == "succeeded" and ok["result"]["outputs"]["value"] == pytest.approx(2.0)


def test_settings_persist_across_restart(tmp_path):
    from ucip.runtime.platform import Platform

    a = Platform(store=Store(tmp_path), isolation="thread", max_workers=1)
    try:
        a.update_settings(default_timeout_s=123, default_memory_mb=777)
        a.set_engine_enabled("game_theory", False)
        with pytest.raises(ValueError):
            a.update_settings(bogus=1)
        with pytest.raises(ValueError):
            a.update_settings(disabled_engines=["no_such_engine"])
        a.registry.set_enabled("game_theory", True)  # simulate a fresh process: in-memory state reset
        b = Platform(store=Store(tmp_path), isolation="thread", max_workers=1)  # "restart" on the same store
        s = b.runtime_settings()
        assert s["default_timeout_s"] == 123 and s["default_memory_mb"] == 777
        assert s["disabled_engines"] == ["game_theory"]
        assert not b.registry.get("game_theory").enabled
    finally:
        a.registry.set_enabled("game_theory", True)  # the registry is process-global: leave it as found


COLD_FORKSERVER = """
import multiprocessing as mp, sys, tempfile
from ucip.core.schemas import EngineRequest
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store

def noop():
    pass

if __name__ == "__main__":
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload([])          # another component starts the forkserver first, cold
    p = ctx.Process(target=noop); p.start(); p.join()
    jm = JobManager(Store(tempfile.mkdtemp()), isolation="process", max_workers=1)
    j = jm.run_sync(EngineRequest(engine_id="numerical", algorithm_id="quad",
                                  inputs={"expression": "x", "lower": 0, "upper": 2}, use_cache=False), memory_mb=64)
    print(j["status"], j.get("error"))
    sys.exit(0 if j["status"] == "succeeded" else 1)
"""


def test_worker_loads_engines_before_memory_limit_when_forkserver_started_cold(tmp_path):
    """Regression: a forkserver started elsewhere without the registry preload made small budgets fail."""
    script = tmp_path / "cold.py"
    script.write_text(COLD_FORKSERVER)
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]


def test_job_reproduction_is_recorded(thread_jobs):
    orig = thread_jobs.run_sync(req("stochastic_processes", "brownian_motion", seed=11, n_paths=20, n_steps=10))
    assert orig["outputs_hash"]
    again = thread_jobs.wait(thread_jobs.reproduce(orig["id"], owner="bob")["id"], timeout=60)
    assert again["reproduction_of"] == orig["id"] and again["message"] != "cache hit"
    assert again["reproduction"]["identical_outputs"] is True
    assert again["reproduction"]["original_hash"] == again["reproduction"]["new_hash"] == orig["outputs_hash"]
    assert [r["job_id"] for r in thread_jobs.get(orig["id"])["reproductions"]] == [again["id"]]
    failed = thread_jobs.run_sync(req("numerical", "quad", expression="nope(", lower=0, upper=1))
    with pytest.raises(ValueError):
        thread_jobs.reproduce(failed["id"])


@pytest.mark.parametrize("isolation", ["thread", "process"])
def test_large_outputs_become_npy_artifacts(tmp_path, isolation):
    import io

    import numpy as np

    jobs = JobManager(Store(tmp_path / isolation), isolation=isolation, max_workers=1, max_output_elements=100)
    r = req("stochastic_processes", "brownian_motion", seed=3, n_paths=20, n_steps=300)
    j = jobs.run_sync(r)
    assert j["status"] == "succeeded", j.get("error")
    res = j["result"]
    ref = res["outputs"]["t"]
    assert ref["$large_array"] and ref["stored"] == "artifact" and ref["shape"] == [301]
    assert ref["sample_stride"] >= 1 and ref["stats"]["min"] == 0.0
    arts = {a["sha256"]: a for a in res["artifacts"]}
    art = arts[ref["sha256"]]
    assert jobs.store.artifact_meta(art["id"])["sha256"] == ref["sha256"]
    full = np.load(io.BytesIO(jobs.store.get_artifact_bytes(art["id"])), allow_pickle=False)
    direct = get_registry().get("stochastic_processes").execute(r)
    assert np.array_equal(full, np.asarray(direct.outputs["t"]))  # the stored array is the full, unmodified output
    assert any("not inlined" in w for w in res["warnings"])
    # identical outputs hash identically even though a new artifact record is written
    again = jobs.run_sync(r)
    assert again["outputs_hash"] == j["outputs_hash"]
