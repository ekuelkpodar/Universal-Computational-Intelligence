"""Store migration: every row and artifact arrives unchanged, the target must be empty, bad bytes are refused.

The PostgreSQL case runs when ``UCIP_TEST_DATABASE_URL`` is set (as in CI); the S3 case uses moto.
"""

import os
import uuid

import pytest
from ucip.cli import main as cli_main
from ucip.runtime.blobs import LocalBlobStore, S3BlobStore
from ucip.runtime.migrate import TABLES, MigrationError, migrate_store
from ucip.runtime.store import Store

PG_URL = os.environ.get("UCIP_TEST_DATABASE_URL", "")


@pytest.fixture
def pg_url():
    if not PG_URL:
        pytest.skip("UCIP_TEST_DATABASE_URL not set")
    import psycopg

    name = f"ucip_mig_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    yield PG_URL.rsplit("/", 1)[0] + "/" + name
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def populated(home) -> Store:
    s = Store(home, database_url="")
    for i in range(1203):  # more than two copy batches
        s.jobs.put({"status": "succeeded" if i % 3 else "failed", "n": i, "owner": f"user{i % 5}",
                    "result": {"outputs": {"x": [i, i + 0.5]}, "note": "naïve ✓"}})
    jid = s.jobs.list(limit=1)[0]["id"]
    s.jobs.update(jid, status="interrupted")  # updated_at differs from created_at
    s.settings.put({"value": {"engines_disabled": ["signal_processing"]}}, id="engine_state")
    s.audit_log.put({"actor": "alice", "action": "execute"})
    s.hypotheses.put({"status": "proposed", "statement": "y = 2x"})
    s.cache_put("cache-key-1", jid)
    for k in range(3):
        s.put_artifact(f"artifact {k}".encode() * 100, f"a{k}.txt", "text/plain", owner="alice")
    return s


def snapshot(s: Store) -> dict:
    out = {}
    for t, cols in TABLES.items():
        with s.db.connection() as c:
            out[t] = sorted(tuple(r) for r in c.execute(f"SELECT {', '.join(cols)} FROM {t}").fetchall())
    return out


def check_same(src: Store, dst: Store) -> None:
    a, b = snapshot(src), snapshot(dst)
    for t in TABLES:
        assert [tuple(map(str, r)) for r in a[t]] == [tuple(map(str, r)) for r in b[t]], t
    for art in src.list_artifacts(limit=10):
        assert dst.get_artifact_bytes(art["id"]) == src.get_artifact_bytes(art["id"])
    jid = src.cache_get("cache-key-1")
    assert jid and dst.cache_get("cache-key-1") == jid and dst.jobs.get(jid) == src.jobs.get(jid)
    assert dst.jobs.count() == 1203 and dst.jobs.count(status="failed") == src.jobs.count(status="failed")
    assert dst.jobs.list(where={"owner": "user3"}, limit=1000) == src.jobs.list(where={"owner": "user3"}, limit=1000)


def test_sqlite_to_sqlite_with_new_artifact_dir(tmp_path):
    src = populated(tmp_path / "src")
    dst = Store(tmp_path / "dst", database_url="", blobs=LocalBlobStore(tmp_path / "dst" / "artifacts"))
    report = migrate_store(src, dst, progress=lambda _m: None)
    assert report.verified and report.rows["jobs"] == 1203 and report.blobs_copied == 3
    check_same(src, dst)


def test_sqlite_to_postgresql(tmp_path, pg_url):
    src = populated(tmp_path / "src")
    dst = Store(tmp_path / "src", database_url=pg_url, blobs=src.blobs)  # same artifact directory
    report = migrate_store(src, dst, progress=lambda _m: None)
    assert report.verified and report.blobs_copied == 0 and report.rows["artifacts"] == 3
    check_same(src, dst)
    # and back again, into an empty SQLite store (a local backup of a server store)
    back = Store(tmp_path / "back", database_url="", blobs=src.blobs)
    assert migrate_store(dst, back, progress=lambda _m: None).verified
    check_same(src, back)
    dst.close()


def test_artifacts_to_s3(tmp_path):
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")  # moto's documented dummy values
    with moto.mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="ucip-migrate")
        src = populated(tmp_path / "src")
        dst = Store(tmp_path / "dst", database_url="", blobs=S3BlobStore("ucip-migrate", "store", client=client))
        report = migrate_store(src, dst, progress=lambda _m: None)
        assert report.blobs_copied == 3
        check_same(src, dst)


def test_refuses_non_empty_target_and_same_database(tmp_path):
    src = populated(tmp_path / "src")
    dst = Store(tmp_path / "dst", database_url="")
    dst.jobs.put({"status": "queued"})
    with pytest.raises(MigrationError, match="not empty"):
        migrate_store(src, dst, progress=lambda _m: None)
    with pytest.raises(MigrationError, match="same database"):
        migrate_store(src, Store(tmp_path / "src", database_url=""), progress=lambda _m: None)


def test_refuses_corrupted_artifact_bytes(tmp_path):
    src = populated(tmp_path / "src")
    art = src.list_artifacts(limit=1)[0]
    src.blobs._path(art["sha256"]).write_bytes(b"tampered")
    dst = Store(tmp_path / "dst", database_url="", blobs=LocalBlobStore(tmp_path / "dst" / "artifacts"))
    with pytest.raises(MigrationError, match="does not match its hash"):
        migrate_store(src, dst, progress=lambda _m: None)


def test_cli(tmp_path, capsys):
    populated(tmp_path / "src").close()
    rc = cli_main(["migrate-store", "--source-home", str(tmp_path / "src"), "--target-home", str(tmp_path / "dst"),
                   "--target-artifacts", f"file://{tmp_path / 'dst' / 'artifacts'}"])
    out = capsys.readouterr().out
    assert rc == 0 and "verified: row counts and table digests match" in out and "1203 rows" in out
    assert cli_main(["migrate-store", "--source-home", str(tmp_path / "src")]) == 2  # no target given
    rc = cli_main(["migrate-store", "--source-home", str(tmp_path / "src"), "--target-home", str(tmp_path / "dst")])
    assert rc == 1 and "not empty" in capsys.readouterr().err
