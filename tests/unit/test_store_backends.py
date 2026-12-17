"""Store backends: the same contract on SQLite and PostgreSQL, atomic updates, heartbeats, blob stores.

PostgreSQL tests run when ``UCIP_TEST_DATABASE_URL`` names a server where the user may create databases (CI starts
one); each test module run gets a fresh, uniquely named database that is dropped afterwards.
"""

import hashlib
import multiprocessing as mp
import os
import threading
import uuid

import pytest
from ucip.runtime.blobs import LocalBlobStore, S3BlobStore, blob_store_from_env
from ucip.runtime.store import Store, mask_url

PG_URL = os.environ.get("UCIP_TEST_DATABASE_URL", "")


@pytest.fixture(scope="module")
def pg_url():
    if not PG_URL:
        pytest.skip("UCIP_TEST_DATABASE_URL not set")
    import psycopg

    name = f"ucip_test_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    url = PG_URL.rsplit("/", 1)[0] + "/" + name
    yield url
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture(params=["sqlite", "postgresql"])
def store(request, tmp_path):
    if request.param == "sqlite":
        s = Store(tmp_path, database_url="")
    else:
        url = request.getfixturevalue("pg_url")
        s = Store(tmp_path, database_url=url)
        with s.db.connection() as c:  # each test starts empty
            for t in ("jobs", "models", "settings", "artifacts", "cache"):
                c.execute(f"DELETE FROM {t}")
    yield s
    s.close()


def test_document_contract(store):
    jid = store.jobs.put({"status": "queued", "n": 1, "tag": "Alpha", "flag": None, "experiment_id": "e1"})
    first = store.jobs.get(jid)
    assert first["n"] == 1 and first["created_at"]
    store.jobs.update(jid, status="running", n=2)
    doc = store.jobs.get(jid)
    assert (doc["status"], doc["n"], doc["created_at"]) == ("running", 2, first["created_at"])
    store.jobs.put({"status": "queued", "n": 7, "tag": "beta", "experiment_id": "e2"})
    assert store.jobs.count() == 2 and store.jobs.count(status="running") == 1
    assert [d["n"] for d in store.jobs.list(where={"n": 2})] == [2]          # integer equality, typed
    assert [d["n"] for d in store.jobs.list(where={"experiment_id": "e2"})] == [7]
    assert store.jobs.list(where={"n": "2"}) == []                             # "2" is not 2
    assert {d["tag"] for d in store.jobs.list(search="alpha")} == {"Alpha"}   # case-insensitive on both backends
    with pytest.raises(ValueError):
        store.jobs.list(where={"n; DROP TABLE jobs": 1})
    assert store.jobs.last_updated() is not None
    assert store.jobs.delete(jid) and store.jobs.get(jid) is None and not store.jobs.delete(jid)
    with pytest.raises(KeyError):
        store.jobs.update("missing", status="x")


def test_artifacts_and_cache(store):
    art = store.put_artifact(b"hello", "../../etc/passwd", "text/plain", owner="u")
    assert art.name == "passwd" and store.get_artifact_bytes(art.id) == b"hello"
    meta = store.artifact_meta(art.id)
    assert meta["size_bytes"] == 5 and meta["sha256"] == hashlib.sha256(b"hello").hexdigest()
    assert [a["id"] for a in store.list_artifacts()] == [art.id]
    store.cache_put("k", "job_1")
    store.cache_put("k", "job_2")
    assert store.cache_get("k") == "job_2" and store.cache_get("nope") is None


def test_modify_is_atomic_across_threads(store):
    jid = store.jobs.put({"status": "x", "count": 0})

    def bump():
        for _ in range(25):
            store.jobs.modify(jid, lambda d: {"count": d["count"] + 1})

    threads = [threading.Thread(target=bump) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.jobs.get(jid)["count"] == 200


def _bump_in_process(url, home, jid, n, barrier):
    s = Store(home, database_url=url)
    barrier.wait(60)  # all replicas connected: now contend
    for _ in range(n):
        s.jobs.modify(jid, lambda d: {"count": d["count"] + 1})
    s.close()


def test_modify_is_atomic_across_processes(pg_url, tmp_path):
    """Separate processes, each with its own pool: the stand-in for API replicas sharing one database."""
    s = Store(tmp_path, database_url=pg_url)
    jid = s.jobs.put({"status": "x", "count": 0})
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    procs = [ctx.Process(target=_bump_in_process, args=(pg_url, str(tmp_path / f"r{i}"), jid, 50, barrier))
             for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    assert all(p.exitcode == 0 for p in procs)
    assert s.jobs.get(jid)["count"] == 200
    s.close()


def test_heartbeat_recovery_of_other_hosts(store):
    from ucip.core.schemas import utcnow
    from ucip.runtime import tasks
    from ucip.runtime.jobs import JobManager

    jm = JobManager(store, max_workers=1)
    dead, live = "other-host-a:123:deadbeef", "other-host-b:456:cafef00d"
    store.heartbeat(live)
    store.settings.put({"kind": "supervisor_heartbeat", "tag": dead,
                        "ts": "2000-01-01T00:00:00+00:00"}, id=f"heartbeat:{dead}", kind="supervisor_heartbeat")
    for tag in (dead, live, "never-beat-host:1:00000000"):
        store.jobs.put({"id": f"job_{tag.split(':')[0]}", "status": "running", "supervisor": tag,
                        "created_at": utcnow().isoformat()})
    assert tasks.supervisor_alive(live, store) and not tasks.supervisor_alive(dead, store)
    assert jm.recover_orphans() == 1
    assert store.jobs.get("job_other-host-a")["failure_kind"] == "interrupted"
    assert store.jobs.get("job_other-host-b")["status"] == "running"
    assert store.jobs.get("job_never-beat-host")["status"] == "running"   # unknown: not killed
    assert store.heartbeat_age_s(tasks.supervisor_tag()) < 60                # the manager beats on start


def test_mask_url_and_describe():
    fake = "not-a-real-password"  # built at runtime so the source holds no credential-shaped URL
    assert mask_url(f"postgresql://u:{fake}@db.example:5432/ucip") == "postgresql://u:***@db.example:5432/ucip"
    assert mask_url("postgresql://u@db/ucip") == "postgresql://u@db/ucip"
    with pytest.raises(ValueError):
        Store(database_url="mysql://u@h/db")


def test_local_blobs_reject_bad_keys_and_detect_tampering(tmp_path):
    s = Store(tmp_path, database_url="")
    art = s.put_artifact(b"payload", "a.bin")
    blob = tmp_path / "artifacts" / art.sha256[:2] / art.sha256
    blob.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        s.get_artifact_bytes(art.id)
    b = LocalBlobStore(tmp_path / "b")
    for bad in ("../x", "A" * 64, "0" * 63):
        with pytest.raises(ValueError):
            b.put(bad, b"")
    s.close()


def test_s3_blob_store_with_moto(tmp_path, monkeypatch):
    moto = pytest.importorskip("moto")
    import boto3

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")       # moto's documented dummy credentials
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="ucip-artifacts")
        monkeypatch.setenv("UCIP_ARTIFACT_STORE", "s3://ucip-artifacts/team-a")
        blobs = blob_store_from_env(tmp_path / "unused")
        assert isinstance(blobs, S3BlobStore) and blobs.describe()["prefix"] == "team-a"
        s = Store(tmp_path, database_url="", blobs=blobs)
        art = s.put_artifact(b"x" * 1000, "big.bin")
        s.put_artifact(b"x" * 1000, "same-content.bin")  # content-addressed: one object
        keys = [o["Key"] for o in boto3.client("s3").list_objects_v2(Bucket="ucip-artifacts")["Contents"]]
        assert keys == [f"team-a/{art.sha256[:2]}/{art.sha256}"]
        assert s.get_artifact_bytes(art.id) == b"x" * 1000
        assert not (tmp_path / "unused").exists()
        with pytest.raises(FileNotFoundError):
            blobs.get("0" * 64)
        s.close()


def test_blob_store_config_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("UCIP_ARTIFACT_STORE", "ftp://x")
    with pytest.raises(ValueError):
        blob_store_from_env(tmp_path)
    monkeypatch.setenv("UCIP_ARTIFACT_STORE", f"file://{tmp_path / 'blobs'}")
    assert isinstance(blob_store_from_env(tmp_path), LocalBlobStore)
