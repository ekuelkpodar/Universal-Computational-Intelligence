"""Durable storage operations (roadmap M6): orphaned bytes, retention, backup and a verified restore drill.

Write order. ``Store.put_artifact`` writes the immutable, content-addressed bytes first, reads them back and
checks their SHA-256, and only then commits the metadata row. A crash between the two leaves bytes with no row
(an *orphan*), never a row without bytes. ``orphans`` finds them. ``collect_orphans`` deletes only those older
than a grace period, so an upload still in flight is never removed.

Retention. UCIP deletes nothing on its own: artifacts, jobs, audit entries and evidence stay until an
administrator removes them. Orphaned bytes are the only thing ``collect_orphans`` removes, and only after the
grace period (default 24 h).

Backup and restore. ``backup`` copies every table and the referenced bytes into a fresh SQLite store plus a
local blob directory, using the verified ``migrate_store`` copy. It then writes a manifest of row counts, table
digests and artifact hashes. ``restore_drill`` restores that backup into a second fresh store and checks:

* every count and digest against the manifest;
* every artifact's bytes against its hash;
* that a sample job record reads back unchanged.

Only a successful drill makes a backup count as verified.

Ephemeral deployments. A store whose database or artifact directory sits on an ephemeral disk (e.g. a free
container tier) is labelled ``ephemeral`` by ``describe_durability``. Its export path is ``backup`` to a mounted
or downloaded location.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from ucip.runtime.blobs import LocalBlobStore
from ucip.runtime.migrate import TABLES, _count, _digest, _rows, migrate_store
from ucip.runtime.store import Store

GRACE_S = float(os.environ.get("UCIP_ORPHAN_GRACE_S", str(24 * 3600)))


def referenced(store: Store) -> set[str]:
    return {r[3] for r in _rows(store, "artifacts") if r[3]}


def orphans(store: Store) -> list[dict[str, Any]]:
    refs = referenced(store)
    now = time.time()
    return [{"sha256": sha, "age_s": now - mtime} for sha, mtime in store.blobs.list() if sha not in refs]


def collect_orphans(store: Store, *, grace_s: float = GRACE_S, dry_run: bool = True) -> dict[str, Any]:
    found = orphans(store)
    old = [o for o in found if o["age_s"] >= grace_s]
    if not dry_run:
        refs = referenced(store)  # re-read: a row may have been committed since the scan
        for o in old:
            if o["sha256"] not in refs:
                store.blobs.delete(o["sha256"])
    return {"orphans": len(found), "eligible": len(old), "deleted": 0 if dry_run else len(old),
            "grace_s": grace_s, "dry_run": dry_run}


def describe_durability(store: Store) -> dict[str, Any]:
    ephemeral = os.environ.get("UCIP_EPHEMERAL_STORAGE", "").lower() in ("1", "true", "yes")
    return {"database": store.describe(), "blobs": store.blobs.describe(),
            "label": "ephemeral" if ephemeral else "durable-as-configured",
            "export_path": "ucip backup <dir>, then ucip restore-drill <dir>",
            "retention": "nothing is deleted automatically; orphaned bytes only, after the grace period"}


def _manifest(store: Store) -> dict[str, Any]:
    return {"tables": {t: {"rows": _count(store, t), "digest": _digest(_rows(store, t))} for t in TABLES},
            "artifacts": sorted(referenced(store))}


def backup(source: Store, out_dir: Path | str, *, progress=lambda *_: None) -> dict[str, Any]:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; back up into a new directory")
    out.mkdir(parents=True, exist_ok=True)
    target = Store(out, database_url="", blobs=LocalBlobStore(out / "artifacts"))
    try:
        report = migrate_store(source, target, progress=progress)
        manifest = {"format": "ucip-backup/1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "source": report.source, **_manifest(target), "migration_verified": report.verified}
    finally:
        target.close()
    body = json.dumps(manifest, indent=2, sort_keys=True)
    (out / "MANIFEST.json").write_text(body)
    (out / "MANIFEST.sha256").write_text(hashlib.sha256(body.encode()).hexdigest() + "\n")
    return manifest


def restore_drill(backup_dir: Path | str, *, into: Path | str | None = None) -> dict[str, Any]:
    """Restore a backup into a fresh store and verify it completely. Returns the drill record."""
    src_dir = Path(backup_dir)
    body = (src_dir / "MANIFEST.json").read_text()
    checks: dict[str, bool] = {"manifest_hash": hashlib.sha256(body.encode()).hexdigest()
                               == (src_dir / "MANIFEST.sha256").read_text().strip()}
    manifest = json.loads(body)
    t0 = time.time()
    tmp = None
    if into is None:
        tmp = tempfile.TemporaryDirectory(prefix="ucip-restore-")
        into = tmp.name
    source = Store(src_dir, database_url="", blobs=LocalBlobStore(src_dir / "artifacts"))
    target = Store(Path(into), database_url="", blobs=LocalBlobStore(Path(into) / "artifacts"))
    try:
        migrate_store(source, target, progress=lambda *_: None)
        got = _manifest(target)
        checks["tables_match_manifest"] = got["tables"] == manifest["tables"]
        checks["artifact_set_matches"] = got["artifacts"] == manifest["artifacts"]
        bad = [sha for sha in got["artifacts"] if hashlib.sha256(target.blobs.get(sha)).hexdigest() != sha]
        checks["artifact_bytes_verified"] = not bad
        sample = next(iter(target.jobs.list(limit=1)), None)
        checks["sample_job_readable"] = sample is None or (source.jobs.get(sample["id"]) == sample)
    finally:
        source.close()
        target.close()
        if tmp is not None:
            tmp.cleanup()
    return {"verified": all(checks.values()), "checks": checks, "seconds": round(time.time() - t0, 3),
            "rows": {t: v["rows"] for t, v in manifest["tables"].items()}, "artifacts": len(manifest["artifacts"])}
