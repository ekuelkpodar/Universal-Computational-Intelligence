"""Shared job queue (``UCIP_SHARED_QUEUE``): jobs wait in the store and any process sharing it runs them.

Each JobManager here stands in for one API replica. Runs on SQLite, and on PostgreSQL when
``UCIP_TEST_DATABASE_URL`` is set (as in CI).
"""

import multiprocessing as mp
import os
import threading
import time
import uuid

import pytest
from ucip.core.schemas import EngineRequest
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store

PG_URL = os.environ.get("UCIP_TEST_DATABASE_URL", "")
SLOW_ODE = {"equations": {"x": "-x"}, "initial_conditions": {"x": 1.0}, "t_span": [0, 1e5], "max_step": 1e-3}


@pytest.fixture(scope="module")
def pg_db():
    if not PG_URL:
        pytest.skip("UCIP_TEST_DATABASE_URL not set")
    import psycopg

    name = f"ucip_q_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    yield PG_URL.rsplit("/", 1)[0] + "/" + name
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture(params=["sqlite", "postgresql"])
def db(request, tmp_path, monkeypatch):
    """A factory of Store objects on one database: each call is a separate connection, like a separate replica.

    Every JobManager made during the test is closed, and its threads joined, before the stores are closed: a
    worker still publishing a job on a closed store crashed the interpreter in CI."""
    url = "" if request.param == "sqlite" else request.getfixturevalue("pg_db")
    managers: list[JobManager] = []
    init = JobManager.__init__

    def tracked_init(self, *a, **kw):
        init(self, *a, **kw)
        managers.append(self)

    monkeypatch.setattr(JobManager, "__init__", tracked_init)
    first = Store(tmp_path, database_url=url)
    with first.db.connection() as c:
        c.execute("DELETE FROM jobs")
    made = [first]

    def make():
        s = Store(tmp_path, database_url=url)
        made.append(s)
        return s

    yield make
    stopped = [jm.close(wait_s=30) for jm in managers]
    for s in made:
        s.close()
    assert all(stopped), "a job manager's threads were still running 30 s after close"


def quad(i, priority_note=None):
    return EngineRequest(engine_id="numerical", algorithm_id="quad", use_cache=False,
                         inputs={"expression": "x^2", "lower": 0, "upper": 1 + i})


def submit_only(db):
    """A replica that accepts jobs but runs none (its workers are stopped)."""
    jm = JobManager(db(), isolation="thread", max_workers=1, shared_queue=True)
    jm.close()
    time.sleep(jm.queue_poll_s * 2)  # let the idle worker notice
    return jm


def wait_all(jm, ids, timeout=60):
    return [jm.wait(i, timeout=timeout) for i in ids]


def test_jobs_submitted_to_one_replica_run_on_another(db):
    front = submit_only(db)
    ids = [front.submit(quad(i))["id"] for i in range(12)]
    time.sleep(0.5)
    assert all(front.get(i)["status"] == "queued" for i in ids) and front.stats()["queued"] == 12
    worker = JobManager(db(), isolation="thread", max_workers=3, shared_queue=True)
    done = wait_all(front, ids)
    assert [d["status"] for d in done] == ["succeeded"] * 12
    assert abs(done[3]["result"]["outputs"]["value"] - 64 / 3) < 1e-9  # upper bound 4: x^3/3 at 4
    assert front.stats()["queued"] == 0 and worker.stats()["succeeded"] == 12
    worker.close()


def test_higher_priority_runs_first(db):
    front = submit_only(db)
    low = [front.submit(quad(i), priority=9)["id"] for i in range(3)]
    high = [front.submit(quad(10 + i), priority=1)["id"] for i in range(3)]
    worker = JobManager(db(), isolation="thread", max_workers=1, shared_queue=True)
    done = {d["id"]: d for d in wait_all(front, low + high)}
    started = sorted(done, key=lambda i: done[i]["started_at"])
    assert started[:3] == high and started[3:] == low  # by priority, then submission order
    worker.close()


def test_queued_jobs_survive_a_restart(db):
    front = submit_only(db)
    ids = [front.submit(quad(i))["id"] for i in range(4)]
    # a new process starting up runs recovery first: queued shared jobs are kept, not marked interrupted
    later = JobManager(db(), isolation="thread", max_workers=2, shared_queue=True)
    assert later.recover_orphans() == 0
    assert [d["status"] for d in wait_all(later, ids)] == ["succeeded"] * 4
    later.close()


def test_cancel_queued_and_cross_replica_cancel_of_a_running_job(db):
    front = submit_only(db)
    queued = front.submit(quad(1))
    assert front.cancel(queued["id"])["status"] == "cancelled"
    runner = JobManager(db(), isolation="process", max_workers=1, shared_queue=True)
    long = front.submit(EngineRequest(engine_id="numerical", algorithm_id="ode_solve", inputs=SLOW_ODE,
                                      timeout_s=120, use_cache=False))
    t0 = time.time()
    while front.get(long["id"])["status"] != "running" and time.time() - t0 < 30:
        time.sleep(0.05)
    assert front.get(long["id"])["status"] == "running"
    t0 = time.time()
    front.cancel(long["id"])  # through the replica that does not run it
    done = front.wait(long["id"], timeout=30)
    assert done["status"] == "cancelled" and done["failure_kind"] == "cancelled" and time.time() - t0 < 10
    assert front.get(queued["id"])["status"] == "cancelled"  # never picked up after cancellation
    runner.close()


def test_claim_next_hands_each_job_to_exactly_one_claimer(db):
    s = db()
    for i in range(200):
        s.jobs.put({"status": "queued", "priority": 5, "n": i})
    claimed: list[str] = []
    lock = threading.Lock()

    def claimer():
        mine = db()
        while (doc := mine.jobs.claim_next("queued", {"status": "running"})) is not None:
            with lock:
                claimed.append(doc["id"])

    threads = [threading.Thread(target=claimer) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(claimed) == 200 and len(set(claimed)) == 200
    assert s.jobs.count(status="queued") == 0 and s.jobs.count(status="running") == 200


def _claim_in_process(home, url, barrier, out):
    s = Store(home, database_url=url)
    barrier.wait()
    got = []
    while (doc := s.jobs.claim_next("queued", {"status": "running"})) is not None:
        got.append(doc["id"])
    out.put(got)
    s.close()


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_claim_next_across_processes(backend, tmp_path, request):
    url = "" if backend == "sqlite" else request.getfixturevalue("pg_db")
    s = Store(tmp_path, database_url=url)
    with s.db.connection() as c:
        c.execute("DELETE FROM jobs")
    for i in range(150):
        s.jobs.put({"status": "queued", "n": i})
    ctx = mp.get_context("spawn")
    barrier, out = ctx.Barrier(4), ctx.Queue()
    procs = [ctx.Process(target=_claim_in_process, args=(str(tmp_path), url, barrier, out)) for _ in range(4)]
    [p.start() for p in procs]
    results = [out.get(timeout=120) for _ in procs]
    [p.join(30) for p in procs]
    ids = [i for r in results for i in r]
    assert len(ids) == 150 and len(set(ids)) == 150
    s.close()


def test_shared_workers_leave_local_queue_jobs_alone(db):
    local = JobManager(db(), isolation="thread", max_workers=1, shared_queue=False)
    claim = local._claim_local

    def slow_claim(job_id):  # keep local jobs waiting in the table for several shared-queue polls
        time.sleep(0.6)
        return claim(job_id)

    local._claim_local = slow_claim
    shared = JobManager(db(), isolation="thread", max_workers=2, shared_queue=True)
    ids = [local.submit(quad(i))["id"] for i in range(4)]
    done = wait_all(local, ids)
    assert [d["status"] for d in done] == ["succeeded"] * 4
    assert shared.stats()["succeeded"] == 0 and local.stats()["succeeded"] == 4
    shared.close()


@pytest.mark.parametrize("shared", [False, True])
def test_close_with_wait_stops_every_thread(db, shared):
    jm = JobManager(db(), isolation="thread", max_workers=2, shared_queue=shared)
    ids = [jm.submit(quad(i))["id"] for i in range(3)]
    assert [d["status"] for d in wait_all(jm, ids)] == ["succeeded"] * 3
    assert jm.close(wait_s=10) is True  # workers, heartbeat (and the cancel watcher) have all exited
    assert not any(t.is_alive() for t in [*jm._threads, *jm._background])


def test_platform_close_stops_jobs_then_closes_store(tmp_path):
    from ucip.runtime.platform import Platform

    plat = Platform(store=Store(tmp_path), isolation="thread", max_workers=2)
    job = plat.jobs.run_sync(quad(2))
    assert job["status"] == "succeeded"
    assert plat.close(wait_s=10) is True
    with pytest.raises(Exception, match="closed"):
        plat.store.jobs.get(job["id"])


def test_cache_entry_is_visible_when_the_job_is(tmp_path, monkeypatch):
    """Regression: the cache entry was written after the job's status became 'succeeded', so a caller that saw the
    status and resubmitted at once could miss the cache. Delaying cache_put makes the old order fail every time."""
    import time as _time

    store = Store(tmp_path)
    jm = JobManager(store, isolation="thread", max_workers=1)
    real_put = store.cache_put

    def slow_put(*a, **k):
        _time.sleep(0.3)
        return real_put(*a, **k)

    monkeypatch.setattr(store, "cache_put", slow_put)
    req = quad(3).model_copy(update={"use_cache": True})
    first = jm.run_sync(req)
    assert first["status"] == "succeeded"
    again = jm.run_sync(req)
    assert again.get("cached_from") == first["id"]
    assert jm.close(wait_s=10)
