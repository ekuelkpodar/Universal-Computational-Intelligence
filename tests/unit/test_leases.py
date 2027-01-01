"""Leases, fencing tokens, transient-only retry and idempotent publication (M6). SQLite always; PostgreSQL when
``UCIP_TEST_DATABASE_URL`` is set."""
import os
import time
import uuid
from datetime import timedelta

import pytest
from ucip.core.schemas import EngineRequest, ExecutionStatus, utcnow
from ucip.runtime import leases
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store

PG_URL = os.environ.get("UCIP_TEST_DATABASE_URL", "")


@pytest.fixture(params=["sqlite", "postgresql"])
def store(request, tmp_path):
    if request.param == "sqlite":
        s = Store(tmp_path, database_url="")
        yield s
        s.close()
        return
    if not PG_URL:
        pytest.skip("UCIP_TEST_DATABASE_URL not set")
    import psycopg

    name = f"ucip_l_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    s = Store(tmp_path, database_url=PG_URL.rsplit("/", 1)[0] + "/" + name)
    yield s
    s.close()
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def _queued(store, owner="alice", **extra):
    return store.jobs.put({"status": "queued", "owner": owner, "engine_id": "numerical", "algorithm_id": "quad",
                           "created_at": utcnow().isoformat(), "shared_queue": True, **extra})


def _expire(store, job_id):
    store.jobs.modify(job_id, lambda d: {"lease": {**d["lease"], "expires_at": (utcnow() - timedelta(seconds=1)).isoformat()}})


def test_loss_before_persistence_gives_exactly_one_authoritative_result(store):
    jid = _queued(store)
    t1 = leases.acquire(store, jid, "worker-a")
    assert t1 == 1
    _expire(store, jid)  # worker A stalls or dies before writing anything
    assert leases.reap_expired(store)["requeued"] == [jid]
    t2 = leases.acquire(store, jid, "worker-b")
    assert t2 == 2
    assert leases.fenced_update(store, jid, t2, {"status": "succeeded", "result": "B"}, outcome="succeeded")
    # worker A comes back and tries to publish its own result: fenced off
    assert leases.fenced_update(store, jid, t1, {"status": "succeeded", "result": "A"}) is None
    assert not leases.renew(store, jid, t1)
    doc = store.jobs.get(jid)
    assert doc["result"] == "B"
    assert [a["outcome"] for a in doc["attempts"]] == ["lease_expired", "succeeded"]
    assert [a["holder"] for a in doc["attempts"]] == ["worker-a", "worker-b"]


def test_loss_after_persistence_is_published_once(store):
    jid = _queued(store)
    tok = leases.acquire(store, jid, "worker-a")
    leases.fenced_update(store, jid, tok, {"status": "succeeded", "lease": None}, outcome="succeeded")
    # worker dies before publishing; recovery publishes, and a second recovery or a late worker does not repeat it
    assert leases.publish_pending(store) == [jid]
    assert leases.publish_pending(store) == []
    assert leases.publish_once(store, jid, {"status": "succeeded"}) is False
    assert store.jobs.get(jid)["publication"]["by"] == "recovery"


def test_retry_is_bounded_and_only_for_worker_loss(store):
    jid = _queued(store)
    for i in range(3):
        leases.acquire(store, jid, f"w{i}")
        _expire(store, jid)
        out = leases.reap_expired(store, max_attempts=3)
    assert out["failed"] == [jid]
    doc = store.jobs.get(jid)
    assert doc["status"] == "failed" and doc["failure_kind"] == "interrupted" and doc["attempt"] == 3
    # a job that failed on its own (error, timeout, memory) is not running, so the reaper never retries it
    bad = _queued(store)
    tok = leases.acquire(store, bad, "w")
    leases.fenced_update(store, bad, tok, {"status": "failed", "failure_kind": "error", "lease": None})
    assert leases.reap_expired(store) == {"requeued": [], "failed": []}
    assert store.jobs.get(bad)["status"] == "failed"


def test_renewal_keeps_a_live_worker(store):
    jid = _queued(store)
    tok = leases.acquire(store, jid, "w", lease_s=0.5)
    assert leases.renew(store, jid, tok, lease_s=60)
    assert leases.reap_expired(store) == {"requeued": [], "failed": []}


def test_fair_claim_prefers_the_owner_with_fewer_running(store):
    store.jobs.put({"status": "running", "owner": "bulk", "created_at": utcnow().isoformat(), "shared_queue": True})
    for _ in range(5):
        _queued(store, owner="bulk")
    late = _queued(store, owner="small")
    got = store.jobs.claim_next("queued", {"status": "running"}, where={"shared_queue": True}, fair_by="owner")
    assert got["id"] == late
    plain = store.jobs.claim_next("queued", {"status": "running"}, where={"shared_queue": True})
    assert plain["owner"] == "bulk"


def quad(i):
    return EngineRequest(engine_id="numerical", algorithm_id="quad", use_cache=False,
                         inputs={"expression": "x^2", "lower": 0, "upper": 1 + i})


def test_job_manager_records_attempts_and_publication(store):
    jm = JobManager(store, max_workers=1, shared_queue=True)
    try:
        job = jm.submit(quad(0), owner="alice")
        done = jm.wait(job["id"], timeout=60)
    finally:
        jm.close()
    assert done["status"] == "succeeded"
    assert done["lease"] is None and done["attempt"] == 1
    assert done["attempts"][0]["outcome"] == "succeeded"
    # Publication is written by the same worker just after the terminal status (docs/operations/RUNBOOK.md), so a
    # waiter can see "succeeded" a moment before "published_at": wait for it, with a deadline.
    deadline = time.time() + 10
    while store.jobs.get(job["id"]).get("published_at") is None and time.time() < deadline:
        time.sleep(0.02)
    rec = store.jobs.get(job["id"])
    assert rec.get("published_at") is not None
    assert rec["publication"]["status"] == "succeeded" and rec["publication"]["attempt"] == 1


def test_job_manager_stale_worker_cannot_overwrite(store):
    a = JobManager(store, max_workers=1, shared_queue=True)
    a.close()  # A's workers stop polling; we drive its claim by hand
    job = a.submit(quad(1), owner="alice")
    import time

    for _ in range(100):  # A's worker may have grabbed it before close took effect; wait for a stable state
        if store.jobs.get(job["id"])["status"] != "queued":
            break
        item = a._claim_shared()
        if item:
            break
        time.sleep(0.05)
    doc = store.jobs.get(job["id"])
    if doc["status"] == "succeeded":
        pytest.skip("A's worker finished the job before the test could take it over")
    token_a = a._tokens[job["id"]]
    _expire(store, job["id"])
    b = JobManager(store, max_workers=1, shared_queue=True)
    try:
        assert job["id"] in b.maintain()["requeued"]
        assert b.wait(job["id"], timeout=60)["status"] == "succeeded"
    finally:
        b.close()
    a._tokens[job["id"]] = token_a
    assert a._finish(job["id"], ExecutionStatus.FAILED, None, "stale") is False
    final = store.jobs.get(job["id"])
    assert final["status"] == "succeeded" and final["attempt"] == 2


def test_admission_caps_one_owners_waiting_jobs(store):
    jm = JobManager(store, max_workers=1, shared_queue=True, max_queued_per_owner=2)
    jm.close()
    try:
        store.jobs.put({"status": "queued", "owner": "alice", "created_at": utcnow().isoformat(), "shared_queue": False})
        store.jobs.put({"status": "queued", "owner": "alice", "created_at": utcnow().isoformat(), "shared_queue": False})
        with pytest.raises(RuntimeError, match="admission refused"):
            jm.submit(quad(2), owner="alice")
        jm.submit(quad(3), owner="bob")  # another owner is still admitted
    finally:
        jm.close()
