"""Persistence: metadata (JSON documents) in SQLite or PostgreSQL, artifacts in a content-addressed blob store.

Local mode needs no external service. ``UCIP_HOME`` (default ``~/.ucip``) holds ``ucip.db`` and
``artifacts/<sha[:2]>/<sha>``.

Server mode: set ``UCIP_DATABASE_URL=postgresql://user@host:port/db`` to keep metadata in PostgreSQL (needs the
``postgres`` extra, psycopg 3), so several API replicas can share one database; and ``UCIP_ARTIFACT_STORE`` to keep
artifact bytes in S3-compatible object storage (see ``blobs.py``). The repository-style API (``Collection``) is the
same for both backends. Credentials belong in the URL's environment variable or a libpq service file, never in
source control; they are never logged (``Store.describe()`` masks them).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ucip.core.schemas import ComputationalArtifact, new_id, utcnow
from ucip.core.serialization import to_jsonable
from ucip.runtime import metrics
from ucip.runtime.blobs import BlobStore, blob_store_from_env

COLLECTIONS = ("datasets", "jobs", "experiments", "models", "hypotheses", "workflows", "workflow_runs",
               "research_projects", "audit_log", "twins", "settings", "evaluation_plans")
_ARTIFACT_COLS = ["id", "name", "media_type", "sha256", "size_bytes", "description", "created_at", "owner"]


def ucip_home() -> Path:
    p = Path(os.environ.get("UCIP_HOME", Path.home() / ".ucip")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def mask_url(url: str) -> str:
    """A database URL with any password replaced, for logs and status pages."""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    netloc = f"{parts.username}:***@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


# ------------------------------------------------------------------------------------------------ SQL backends

class _SQLBackend:
    """SQL shared by the backends; subclasses supply connections and the few dialect differences."""

    dialect = "?"
    like = "LIKE"
    for_update = ""
    skip_locked = ""
    priority_expr = "0"

    def connection(self):  # context manager yielding a connection inside a transaction
        raise NotImplementedError

    def json_eq(self, key: str) -> str:
        raise NotImplementedError

    def json_arg(self, value: Any) -> Any:
        return value

    def schema(self) -> list[str]:
        stmts = []
        for name in COLLECTIONS:
            stmts += [f"CREATE TABLE IF NOT EXISTS {name} (id TEXT PRIMARY KEY, kind TEXT, status TEXT, "  # nosec B608: identifier from the COLLECTIONS whitelist
                      "created_at TEXT, updated_at TEXT, payload TEXT NOT NULL)",
                      f"CREATE INDEX IF NOT EXISTS idx_{name}_status ON {name}(status)",  # nosec B608: identifier from the COLLECTIONS whitelist
                      f"CREATE INDEX IF NOT EXISTS idx_{name}_created ON {name}(created_at)"]  # nosec B608: identifier from the COLLECTIONS whitelist
        stmts += ["CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, name TEXT, media_type TEXT, sha256 TEXT, "
                  "size BIGINT, description TEXT, created_at TEXT, owner TEXT)",
                  "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, job_id TEXT, created_at TEXT)"]
        return stmts

    def init_schema(self) -> None:
        with self.connection() as c:
            for s in self.schema():
                c.execute(s)

    def close(self) -> None:
        pass


class SQLiteBackend(_SQLBackend):
    dialect = "sqlite"
    priority_expr = "COALESCE(CAST(json_extract(payload, '$.priority') AS INTEGER), 5)"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._depth = 0

    @contextmanager
    def connection(self):
        with self.lock:
            outer = self._depth == 0
            if outer:
                self._conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self._conn
            except BaseException:
                self._depth -= 1
                if outer:
                    self._conn.execute("ROLLBACK")
                raise
            self._depth -= 1
            if outer:
                self._conn.execute("COMMIT")

    def json_eq(self, key: str) -> str:
        return f"json_extract(payload, '$.{key}')=?"

    def close(self) -> None:
        # Under the lock: closing the shared connection while another thread is inside a transaction on it can
        # crash the sqlite3 module (seen as a segmentation fault in CI). Later use raises ProgrammingError.
        with self.lock:
            self._conn.close()


class PostgresBackend(_SQLBackend):
    dialect = "postgresql"
    like = "ILIKE"  # SQLite's LIKE is case-insensitive for ASCII; keep search behaviour the same
    for_update = " FOR UPDATE"
    skip_locked = " FOR UPDATE SKIP LOCKED"  # concurrent claimers each get a different row instead of waiting
    priority_expr = "COALESCE((payload::jsonb ->> 'priority')::int, 5)"

    def __init__(self, url: str, *, max_size: int | None = None) -> None:
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("UCIP_DATABASE_URL points at PostgreSQL; install the 'postgres' extra "
                               "(psycopg[binary], psycopg-pool)") from exc
        size = max_size or int(os.environ.get("UCIP_DB_POOL_SIZE", "10"))
        self.pool = ConnectionPool(url, min_size=1, max_size=size, open=True,
                                   kwargs={"autocommit": True, "application_name": "ucip"})
        self.pool.wait(timeout=float(os.environ.get("UCIP_DB_CONNECT_TIMEOUT_S", "15")))
        self._local = threading.local()
        # row-level security: every transaction states who is asking (see ucip.runtime.rls)
        self.rls = os.environ.get("UCIP_RLS", "").lower() in ("1", "true", "yes")

    @contextmanager
    def connection(self):
        held = getattr(self._local, "conn", None)
        if held is not None:  # nested use in one thread joins the outer transaction
            yield held
            return
        with self.pool.connection() as conn, conn.transaction():
            self._local.conn = _PgConn(conn)
            if self.rls:
                from ucip.runtime import rls

                rls.apply(self._local.conn)
            try:
                yield self._local.conn
            finally:
                self._local.conn = None

    def init_schema(self) -> None:
        # a deployment running as a non-owner role (row-level security) cannot run DDL; the owner created the
        # schema, so skip it when every table is already there
        names = [*COLLECTIONS, "artifacts", "cache"]
        with self.connection() as c:
            have = {r[0] for r in c.execute("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()").fetchall()}
        if set(names) <= have:
            return
        super().init_schema()

    def json_eq(self, key: str) -> str:
        return f"(payload::jsonb -> '{key}') = ?::jsonb"

    def json_arg(self, value: Any) -> Any:
        return json.dumps(to_jsonable(value))

    def close(self) -> None:
        self.pool.close()


class _PgConn:
    """Adapts psycopg to the ``?`` placeholders of the shared SQL (none of which contains a literal ``?``)."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def execute(self, sql: str, args: Any = ()):
        return self.conn.execute(sql.replace("?", "%s"), tuple(args))


# ------------------------------------------------------------------------------------------------ collections

class Collection:
    def __init__(self, store: Store, name: str) -> None:
        if name not in COLLECTIONS:
            raise ValueError(f"unknown collection {name}")
        self.store, self.name = store, name

    @property
    def _db(self) -> _SQLBackend:
        return self.store.db

    def _write(self, c, doc: dict[str, Any], doc_id: str, kind: str | None) -> None:
        now = utcnow().isoformat()
        row = c.execute(f"SELECT created_at FROM {self.name} WHERE id=?", (doc_id,)).fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist; values are bound
        created = row[0] if row else now
        doc.setdefault("created_at", created)
        c.execute(f"INSERT INTO {self.name}(id, kind, status, created_at, updated_at, payload) VALUES (?,?,?,?,?,?) "  # nosec B608: identifier from the COLLECTIONS whitelist; values are bound
                  "ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, status=excluded.status, "
                  "updated_at=excluded.updated_at, payload=excluded.payload",
                  (doc_id, kind or doc.get("kind"), doc.get("status"), created, now, json.dumps(doc)))

    def put(self, doc: dict[str, Any], *, id: str | None = None, kind: str | None = None) -> str:
        doc = to_jsonable(doc)
        doc_id = id or doc.get("id") or new_id(self.name[:3])
        doc["id"] = doc_id
        with self._db.connection() as c:
            self._write(c, doc, doc_id, kind)
        return doc_id

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._db.connection() as c:
            row = c.execute(f"SELECT payload FROM {self.name} WHERE id=?", (doc_id,)).fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist; values are bound
        return json.loads(row[0]) if row else None

    def modify(self, doc_id: str, fn: Callable[[dict[str, Any]], dict[str, Any] | None]) -> dict[str, Any]:
        """Atomically read, change and write one document (row lock on PostgreSQL, write lock on SQLite).

        ``fn`` receives the stored document and returns fields to merge (or changes it in place and returns None).
        Safe across threads, processes and API replicas sharing one database.
        """
        with self._db.connection() as c:
            row = c.execute(f"SELECT payload FROM {self.name} WHERE id=?{self._db.for_update}", (doc_id,)).fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist; values are bound
            if row is None:
                raise KeyError(doc_id)
            doc = json.loads(row[0])
            changes = fn(doc)
            if changes:
                doc.update(to_jsonable(changes))
            doc = to_jsonable(doc)
            self._write(c, doc, doc_id, None)
            return doc

    def update(self, doc_id: str, **fields: Any) -> dict[str, Any]:
        return self.modify(doc_id, lambda _doc: fields)

    def claim_next(self, status: str, fields: dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]],
                   where: dict[str, Any] | None = None, *, fair_by: str | None = None,
                   window: int = 50) -> dict[str, Any] | None:
        """Atomically take the next document with ``status`` (lowest ``priority``, then oldest) and merge ``fields``.

        The shared job queue: any number of processes, on any number of hosts, may call this at once and each
        document is handed to exactly one of them (``FOR UPDATE SKIP LOCKED`` on PostgreSQL; on SQLite the
        write transaction is exclusive). ``fields`` may be a function of the claimed document (fencing tokens).
        With ``fair_by`` (a top-level key such as ``owner``) the first ``window`` candidates are considered and the
        one whose key has the fewest documents already running is taken, so one submitter cannot starve others.
        """
        q, args = f"SELECT id, payload FROM {self.name} WHERE status=?", [status]  # nosec B608: identifier from the COLLECTIONS whitelist
        for k, v in (where or {}).items():
            if not k.replace("_", "").isalnum():
                raise ValueError("invalid filter key")
            q += " AND " + self._db.json_eq(k)  # key validated above; value bound
            args.append(self._db.json_arg(v))
        if fair_by is not None and not fair_by.replace("_", "").isalnum():
            raise ValueError("invalid fairness key")
        q += f" ORDER BY {self._db.priority_expr}, created_at, id LIMIT {int(window) if fair_by else 1}{self._db.skip_locked}"
        with self._db.connection() as c:
            rows = c.execute(q, args).fetchall()
            if not rows:
                return None
            row = rows[0]
            if fair_by and len(rows) > 1:
                running: dict[Any, int] = {}
                for (payload,) in c.execute(f"SELECT payload FROM {self.name} WHERE status='running'").fetchall():  # nosec B608: identifier from the COLLECTIONS whitelist
                    key = json.loads(payload).get(fair_by)
                    running[key] = running.get(key, 0) + 1
                # stable: among equal load the queue order (priority, then age) decides
                row = min(rows, key=lambda r: running.get(json.loads(r[1]).get(fair_by), 0))
            doc = json.loads(row[1])
            doc.update(to_jsonable(fields(doc) if callable(fields) else fields))
            self._write(c, doc, row[0], None)
            return doc

    def last_updated(self) -> str | None:
        """Most recent update time in the collection (ISO string), or None when empty."""
        with self._db.connection() as c:
            row = c.execute(f"SELECT MAX(updated_at) FROM {self.name}").fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist
        return row[0] if row else None

    def delete(self, doc_id: str) -> bool:
        with self._db.connection() as c:
            return c.execute(f"DELETE FROM {self.name} WHERE id=?", (doc_id,)).rowcount > 0  # nosec B608: identifier from the COLLECTIONS whitelist; values are bound

    def list(self, *, status: str | None = None, kind: str | None = None, limit: int = 100, offset: int = 0,
             where: dict[str, Any] | None = None, search: str | None = None) -> list[dict[str, Any]]:
        q = f"SELECT payload FROM {self.name} WHERE 1=1"  # nosec B608: identifier from the COLLECTIONS whitelist
        args: list[Any] = []
        if status:
            q += " AND status=?"
            args.append(status)
        if kind:
            q += " AND kind=?"
            args.append(kind)
        for k, v in (where or {}).items():
            if not k.replace("_", "").isalnum():
                raise ValueError("invalid filter key")
            q += " AND " + self._db.json_eq(k)  # key validated above; value bound
            args.append(self._db.json_arg(v))
        if search:
            q += f" AND payload {self._db.like} ?"
            args.append(f"%{search}%")
        q += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        args += [min(int(limit), 100_000), int(offset)]
        with self._db.connection() as c:
            return [json.loads(r[0]) for r in c.execute(q, args).fetchall()]

    def count(self, *, status: str | None = None) -> int:
        q, args = f"SELECT COUNT(*) FROM {self.name}", []  # nosec B608: identifier from the COLLECTIONS whitelist
        if status:
            q += " WHERE status=?"
            args.append(status)
        with self._db.connection() as c:
            return int(c.execute(q, args).fetchone()[0])


# ------------------------------------------------------------------------------------------------ store

class Store:
    def __init__(self, home: Path | str | None = None, *, database_url: str | None = None,
                 blobs: BlobStore | None = None) -> None:
        self.home = Path(home) if home else ucip_home()
        self.home.mkdir(parents=True, exist_ok=True)
        url = database_url if database_url is not None else os.environ.get("UCIP_DATABASE_URL", "")
        if url.startswith(("postgresql://", "postgres://")):
            self.db: _SQLBackend = PostgresBackend(url)
            self.database = mask_url(url)
        elif url:
            raise ValueError("UCIP_DATABASE_URL must be a postgresql:// URL (leave it unset for local SQLite)")
        else:
            self.db = SQLiteBackend(self.home / "ucip.db")
            self.database = f"sqlite:///{self.home / 'ucip.db'}"
        self.artifact_dir = self.home / "artifacts"
        self.blobs = blobs or blob_store_from_env(self.artifact_dir)
        self.lock = threading.RLock()  # process-local; cross-process safety comes from Collection.modify
        self.db.init_schema()
        self.collections = {n: Collection(self, n) for n in COLLECTIONS}

    def describe(self) -> dict[str, Any]:
        return {"metadata": self.db.dialect, "database": self.database, "artifacts": self.blobs.describe()}

    def close(self) -> None:
        self.db.close()

    def __getattr__(self, item: str) -> Collection:
        cols = self.__dict__.get("collections", {})
        if item in cols:
            return cols[item]
        raise AttributeError(item)

    # --------------------------------------------------------------- artifacts
    def put_artifact(self, data: bytes, name: str, media_type: str = "application/octet-stream",
                     description: str = "", owner: str | None = None, artifact_id: str | None = None) -> ComputationalArtifact:
        sha = hashlib.sha256(data).hexdigest()
        self.blobs.put(sha, data)
        # verify the stored bytes before the metadata row makes the artifact visible: a truncated or corrupted
        # upload is never committed (bytes left behind without a row are orphans; see ucip.runtime.durability)
        if hashlib.sha256(self.blobs.get(sha)).hexdigest() != sha:
            raise OSError(f"artifact upload {sha[:12]}: stored bytes do not match; metadata not written")
        metrics.BYTES_TRANSFERRED.inc(len(data), direction="write")
        art = ComputationalArtifact(name=_safe_name(name), media_type=media_type, sha256=sha, size_bytes=len(data),
                                    uri=f"ucip-artifact://{sha}", description=description)
        if artifact_id is not None:  # an id minted by an isolated worker, so its result can reference it
            art.id = artifact_id
        with self.db.connection() as c:
            c.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?,?,?)",
                      (art.id, art.name, media_type, sha, len(data), description, art.created_at.isoformat(), owner))
        return art

    def artifact_meta(self, artifact_id: str) -> dict[str, Any] | None:
        with self.db.connection() as c:
            r = c.execute("SELECT id, name, media_type, sha256, size, description, created_at, owner FROM artifacts "
                          "WHERE id=?", (artifact_id,)).fetchone()
        return dict(zip(_ARTIFACT_COLS, r, strict=False)) if r else None

    def get_artifact_bytes(self, artifact_id: str) -> bytes:
        meta = self.artifact_meta(artifact_id)
        if meta is None:
            raise KeyError(artifact_id)
        sha = meta["sha256"]
        if not (len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)):
            raise ValueError("corrupt artifact record")
        data = self.blobs.get(sha)
        metrics.BYTES_TRANSFERRED.inc(len(data), direction="read")
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"artifact {artifact_id}: stored bytes do not match their SHA-256")
        return data

    def list_artifacts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.connection() as c:
            rows = c.execute("SELECT id, name, media_type, sha256, size, description, created_at, owner FROM artifacts "
                             "ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(_ARTIFACT_COLS, r, strict=False)) for r in rows]

    def storage_bytes(self) -> int:
        """Bytes under UCIP_HOME (local database and local artifacts; remote stores are not counted)."""
        total = 0
        for root, _, files in os.walk(self.home):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return total

    # ------------------------------------------------------------------ cache
    def cache_get(self, key: str) -> str | None:
        with self.db.connection() as c:
            r = c.execute("SELECT job_id FROM cache WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def cache_put(self, key: str, job_id: str) -> None:
        with self.db.connection() as c:
            c.execute("INSERT INTO cache VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET job_id=excluded.job_id, "
                      "created_at=excluded.created_at", (key, job_id, utcnow().isoformat()))

    # ------------------------------------------------------------------ audit
    def audit(self, actor: str, action: str, target: str = "", detail: Any = None) -> None:
        self.audit_log.put({"actor": actor, "action": action, "target": target, "detail": detail,
                            "ts": utcnow().isoformat()})

    def iter_all(self, collection: str) -> Iterator[dict[str, Any]]:
        with self.db.connection() as c:
            rows = c.execute(f"SELECT payload FROM {self.collections[collection].name}").fetchall()  # nosec B608: identifier from the COLLECTIONS whitelist
        for r in rows:
            yield json.loads(r[0])

    # ------------------------------------------------------------- heartbeats
    def heartbeat(self, tag: str) -> None:
        """Record that supervisor process ``tag`` is alive (lets other replicas recover a dead one's jobs)."""
        self.settings.put({"kind": "supervisor_heartbeat", "tag": tag, "ts": utcnow().isoformat()},
                          id=f"heartbeat:{tag}", kind="supervisor_heartbeat")

    def heartbeat_age_s(self, tag: str) -> float | None:
        doc = self.settings.get(f"heartbeat:{tag}")
        if not doc:
            return None
        return (utcnow() - datetime.fromisoformat(doc["ts"])).total_seconds()


def _safe_name(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/")) or "artifact"
    return "".join(ch for ch in base if ch.isalnum() or ch in "._- ")[:200] or "artifact"


_default_store: Store | None = None
_store_lock = threading.Lock()


def get_store() -> Store:
    global _default_store
    with _store_lock:
        if _default_store is None or _default_store.home != ucip_home():
            _default_store = Store()
        return _default_store
