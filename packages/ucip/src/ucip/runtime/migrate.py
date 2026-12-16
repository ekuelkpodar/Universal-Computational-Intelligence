"""Copy one UCIP store into another: SQLite to PostgreSQL (the usual case), PostgreSQL to SQLite (a local
backup), and artifact bytes between a directory and S3-compatible storage.

    ucip migrate-store --target-database-url postgresql://ucip@db/ucip
    ucip migrate-store --target-database-url postgresql://ucip@db/ucip --target-artifacts s3://bucket/ucip

Rows are copied as stored (ids, timestamps and JSON payloads unchanged), so job provenance, audit entries
and cache keys survive the move. The target must be empty: merging two live stores is not supported.
Stop every server that writes to the source first; the copy is not a snapshot of a store still in use.
After copying, row counts and a digest of every table are compared, and each artifact's bytes are
checked against its SHA-256 before it is written.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from ucip.runtime.store import COLLECTIONS, Store

DOC_COLS = ["id", "kind", "status", "created_at", "updated_at", "payload"]
TABLES: dict[str, list[str]] = {
    **{name: DOC_COLS for name in COLLECTIONS},
    "artifacts": ["id", "name", "media_type", "sha256", "size", "description", "created_at", "owner"],
    "cache": ["key", "job_id", "created_at"],
}


class MigrationError(RuntimeError):
    pass


@dataclass
class MigrationReport:
    rows: dict[str, int] = field(default_factory=dict)
    blobs_copied: int = 0
    blobs_present: int = 0
    verified: bool = False
    source: dict[str, Any] = field(default_factory=dict)
    target: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"source: {self.source}", f"target: {self.target}"]
        lines += [f"  {t:18s} {n:>9d} rows" for t, n in self.rows.items()]
        lines.append(f"  artifact bytes: {self.blobs_copied} copied, {self.blobs_present} already in the target")
        lines.append("verified: row counts and table digests match" if self.verified else "NOT verified")
        return "\n".join(lines)


def _key_col(table: str) -> str:
    return TABLES[table][0]


def _rows(store: Store, table: str) -> list[tuple]:
    cols = ", ".join(TABLES[table])
    with store.db.connection() as c:
        # table and column names come from the fixed TABLES map, never from input
        return [tuple(r) for r in c.execute(f"SELECT {cols} FROM {table} ORDER BY {_key_col(table)}").fetchall()]  # nosec B608


def _count(store: Store, table: str) -> int:
    with store.db.connection() as c:
        return int(c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # nosec B608 - fixed table name


def _digest(rows: list[tuple]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: str(r[0])):
        h.update(repr(tuple(None if v is None else str(v) for v in r)).encode())
    return h.hexdigest()


def migrate_store(source: Store, target: Store, *, batch: int = 500, progress=print) -> MigrationReport:
    """Copy every table and every artifact's bytes from ``source`` to ``target`` and verify the copy."""
    report = MigrationReport(source=source.describe(), target=target.describe())
    if report.source["database"] == report.target["database"]:
        raise MigrationError("source and target are the same database")
    non_empty = {t: n for t in TABLES if (n := _count(target, t))}
    if non_empty:
        raise MigrationError(f"the target store is not empty ({non_empty}); migrate into an empty database")

    digests: dict[str, str] = {}
    for table, cols in TABLES.items():
        rows = _rows(source, table)
        sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) "  # nosec B608
               f"ON CONFLICT ({_key_col(table)}) DO NOTHING")
        for i in range(0, len(rows), batch):
            with target.db.connection() as c:  # one transaction per batch
                for r in rows[i:i + batch]:
                    c.execute(sql, r)
        report.rows[table] = len(rows)
        digests[table] = _digest(rows)
        if rows:
            progress(f"{table}: {len(rows)} rows")

    same_blobs = source.blobs.describe() == target.blobs.describe()
    if not same_blobs:
        shas = sorted({r[3] for r in _rows(source, "artifacts") if r[3]})
        for sha in shas:
            if target.blobs.exists(sha):
                report.blobs_present += 1
                continue
            try:
                data = source.blobs.get(sha)
            except FileNotFoundError:
                raise MigrationError(f"artifact bytes {sha} are missing from the source store") from None
            if hashlib.sha256(data).hexdigest() != sha:
                raise MigrationError(f"artifact {sha} in the source does not match its hash; not copied")
            target.blobs.put(sha, data)
            report.blobs_copied += 1
        if shas:
            progress(f"artifact bytes: {report.blobs_copied} copied, {report.blobs_present} already present")

    for table in TABLES:
        if _count(target, table) != report.rows[table] or _digest(_rows(target, table)) != digests[table]:
            raise MigrationError(f"verification failed for table {table}: the target differs from the source")
    report.verified = True
    return report
