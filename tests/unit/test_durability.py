"""Verified uploads, orphaned bytes, backup and a restore drill into a fresh store (M6)."""

import hashlib
import json
import os
import time
import uuid

import pytest
from ucip.runtime import durability
from ucip.runtime.blobs import LocalBlobStore
from ucip.runtime.store import Store

PG_URL = os.environ.get("UCIP_TEST_DATABASE_URL", "")


class Corrupting(LocalBlobStore):
    def put(self, sha, data):
        super().put(sha, data[:-1] + b"!")


@pytest.fixture(params=["sqlite", "postgresql"])
def store(request, tmp_path):
    url = ""
    name = None
    if request.param == "postgresql":
        if not PG_URL:
            pytest.skip("UCIP_TEST_DATABASE_URL not set")
        import psycopg

        name = f"ucip_d_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(PG_URL, autocommit=True) as c:
            c.execute(f'CREATE DATABASE "{name}"')
        url = PG_URL.rsplit("/", 1)[0] + "/" + name
    s = Store(tmp_path / "src", database_url=url)
    yield s
    s.close()
    if name:
        import psycopg

        with psycopg.connect(PG_URL, autocommit=True) as c:
            c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def test_corrupted_upload_is_never_committed(tmp_path):
    s = Store(tmp_path, database_url="", blobs=Corrupting(tmp_path / "b"))
    with pytest.raises(OSError, match="metadata not written"):
        s.put_artifact(b"hello world", "x.txt")
    assert s.list_artifacts() == []
    assert len(durability.orphans(s)) == 1  # the bad bytes remain as an orphan, visible to the scan
    s.close()


def test_orphans_are_collected_only_after_the_grace_period(tmp_path):
    s = Store(tmp_path, database_url="")
    kept = s.put_artifact(b"kept", "k.txt")
    sha = hashlib.sha256(b"crash between bytes and row").hexdigest()
    s.blobs.put(sha, b"crash between bytes and row")
    assert [o["sha256"] for o in durability.orphans(s)] == [sha]
    assert durability.collect_orphans(s, grace_s=3600, dry_run=False)["deleted"] == 0
    assert s.blobs.exists(sha)
    path = s.blobs._path(sha)
    os.utime(path, (time.time() - 7200, time.time() - 7200))
    assert durability.collect_orphans(s, grace_s=3600, dry_run=True)["eligible"] == 1 and s.blobs.exists(sha)
    assert durability.collect_orphans(s, grace_s=3600, dry_run=False)["deleted"] == 1
    assert not s.blobs.exists(sha) and s.blobs.exists(kept.sha256)
    s.close()


def _populate(s):
    art = s.put_artifact(b"payload-bytes" * 100, "data.bin", owner="alice")
    s.jobs.put({"status": "succeeded", "owner": "alice", "project_id": "pa", "result": {"artifact": art.sha256}})
    s.datasets.put({"name": "d", "owner": "bob", "project_id": "pb"})
    s.audit("alice", "test", "x")
    return art


def test_backup_and_restore_drill(store, tmp_path):
    _populate(store)
    manifest = durability.backup(store, tmp_path / "bk")
    assert manifest["migration_verified"] and manifest["tables"]["jobs"]["rows"] == 1
    drill = durability.restore_drill(tmp_path / "bk", into=tmp_path / "fresh")
    assert drill["verified"], drill["checks"]
    with pytest.raises(FileExistsError):
        durability.backup(store, tmp_path / "bk")


def test_restore_drill_detects_a_tampered_backup(tmp_path):
    s = Store(tmp_path / "src", database_url="")
    art = _populate(s)
    durability.backup(s, tmp_path / "bk")
    blob = tmp_path / "bk" / "artifacts" / art.sha256[:2] / art.sha256
    blob.write_bytes(b"tampered")
    with pytest.raises(Exception, match="does not match"):
        durability.restore_drill(tmp_path / "bk", into=tmp_path / "fresh")
    # and a manifest edited after the fact fails its own hash
    bk2 = tmp_path / "bk2"
    durability.backup(s, bk2)
    m = json.loads((bk2 / "MANIFEST.json").read_text())
    m["tables"]["jobs"]["rows"] = 99
    (bk2 / "MANIFEST.json").write_text(json.dumps(m, indent=2, sort_keys=True))
    assert durability.restore_drill(bk2, into=tmp_path / "fresh2")["verified"] is False
    s.close()


def test_backup_holds_no_plaintext_credentials(tmp_path, monkeypatch):
    from ucip.api.security import KeyStore

    s = Store(tmp_path / "src", database_url="")
    key, _ = KeyStore(s).create("alice", "researcher")
    durability.backup(s, tmp_path / "bk")
    blob = b"".join(p.read_bytes() for p in (tmp_path / "bk").rglob("*") if p.is_file())
    assert key.encode() not in blob  # only the SHA-256 of the key is stored, and so backed up
    s.close()
