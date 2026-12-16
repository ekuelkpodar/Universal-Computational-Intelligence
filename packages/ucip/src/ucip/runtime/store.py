"""Local persistence: SQLite metadata (JSON documents) + content-addressed artifact storage.

Local mode needs no external service. ``UCIP_HOME`` (default ``~/.ucip``) holds ``ucip.db`` and
``artifacts/<sha[:2]>/<sha>``. The repository-style API (``Collection``) is deliberately small so
a PostgreSQL implementation can be substituted for research-server mode (see ADR-004).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ucip.core.schemas import ComputationalArtifact, new_id, utcnow
from ucip.core.serialization import to_jsonable

COLLECTIONS = ("datasets", "jobs", "experiments", "models", "hypotheses", "workflows", "workflow_runs",
               "research_projects", "audit_log", "twins", "settings")


def ucip_home() -> Path:
    p = Path(os.environ.get("UCIP_HOME", Path.home() / ".ucip")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


class Collection:
    def __init__(self, store: Store, name: str) -> None:
        if name not in COLLECTIONS:
            raise ValueError(f"unknown collection {name}")
        self.store, self.name = store, name

    def put(self, doc: dict[str, Any], *, id: str | None = None, kind: str | None = None) -> str:
        doc = to_jsonable(doc)
        doc_id = id or doc.get("id") or new_id(self.name[:3])
        doc["id"] = doc_id
        now = utcnow().isoformat()
        with self.store.tx() as c:
            row = c.execute(f"SELECT created_at FROM {self.name} WHERE id=?", (doc_id,)).fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
            created = row[0] if row else now
            doc.setdefault("created_at", created)
            c.execute(f"INSERT OR REPLACE INTO {self.name}(id, kind, status, created_at, updated_at, payload) VALUES (?,?,?,?,?,?)",  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
                      (doc_id, kind or doc.get("kind"), doc.get("status"), created, now, json.dumps(doc)))
        return doc_id

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self.store.tx() as c:
            row = c.execute(f"SELECT payload FROM {self.name} WHERE id=?", (doc_id,)).fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
        return json.loads(row[0]) if row else None

    def update(self, doc_id: str, **fields: Any) -> dict[str, Any]:
        with self.store.lock:
            doc = self.get(doc_id)
            if doc is None:
                raise KeyError(doc_id)
            doc.update(to_jsonable(fields))
            self.put(doc, id=doc_id)
            return doc

    def last_updated(self) -> str | None:
        """Most recent update time in the collection (ISO string), or None when empty."""
        with self.store.tx() as c:
            row = c.execute(f"SELECT MAX(updated_at) FROM {self.name}").fetchone()  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
        return row[0] if row else None

    def delete(self, doc_id: str) -> bool:
        with self.store.tx() as c:
            return c.execute(f"DELETE FROM {self.name} WHERE id=?", (doc_id,)).rowcount > 0  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound

    def list(self, *, status: str | None = None, kind: str | None = None, limit: int = 100, offset: int = 0,
             where: dict[str, Any] | None = None, search: str | None = None) -> list[dict[str, Any]]:
        q = f"SELECT payload FROM {self.name} WHERE 1=1"  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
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
            q += f" AND json_extract(payload, '$.{k}')=?"  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
            args.append(v)
        if search:
            q += " AND payload LIKE ?"
            args.append(f"%{search}%")
        q += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        args += [min(int(limit), 1000), int(offset)]
        with self.store.tx() as c:
            return [json.loads(r[0]) for r in c.execute(q, args).fetchall()]

    def count(self, *, status: str | None = None) -> int:
        q, args = f"SELECT COUNT(*) FROM {self.name}", []  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
        if status:
            q += " WHERE status=?"
            args.append(status)
        with self.store.tx() as c:
            return int(c.execute(q, args).fetchone()[0])


class Store:
    def __init__(self, home: Path | str | None = None) -> None:
        self.home = Path(home) if home else ucip_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.artifact_dir = self.home / "artifacts"
        self.artifact_dir.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self._conn = sqlite3.connect(self.home / "ucip.db", check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self.tx() as c:
            for name in COLLECTIONS:
                c.execute(f"CREATE TABLE IF NOT EXISTS {name} (id TEXT PRIMARY KEY, kind TEXT, status TEXT, "  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
                          "created_at TEXT, updated_at TEXT, payload TEXT NOT NULL)")
                c.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_status ON {name}(status)")  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
                c.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_created ON {name}(created_at)")  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
            c.execute("CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, name TEXT, media_type TEXT, sha256 TEXT, "
                      "size INTEGER, description TEXT, created_at TEXT, owner TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, job_id TEXT, created_at TEXT)")
        self.collections = {n: Collection(self, n) for n in COLLECTIONS}

    class _Tx:
        def __init__(self, store: Store) -> None:
            self.s = store

        def __enter__(self) -> sqlite3.Connection:
            self.s.lock.acquire()
            return self.s._conn

        def __exit__(self, *exc: Any) -> None:
            self.s.lock.release()

    def tx(self) -> Store._Tx:
        return Store._Tx(self)

    def __getattr__(self, item: str) -> Collection:
        cols = self.__dict__.get("collections", {})
        if item in cols:
            return cols[item]
        raise AttributeError(item)

    # --------------------------------------------------------------- artifacts
    def put_artifact(self, data: bytes, name: str, media_type: str = "application/octet-stream",
                     description: str = "", owner: str | None = None, artifact_id: str | None = None) -> ComputationalArtifact:
        sha = hashlib.sha256(data).hexdigest()
        path = self.artifact_dir / sha[:2] / sha
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        art = ComputationalArtifact(name=_safe_name(name), media_type=media_type, sha256=sha, size_bytes=len(data),
                                    uri=f"ucip-artifact://{sha}", description=description)
        if artifact_id is not None:  # an id minted by an isolated worker, so its result can reference it
            art.id = artifact_id
        with self.tx() as c:
            c.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?,?,?)",
                      (art.id, art.name, media_type, sha, len(data), description, art.created_at.isoformat(), owner))
        return art

    def artifact_meta(self, artifact_id: str) -> dict[str, Any] | None:
        with self.tx() as c:
            r = c.execute("SELECT id, name, media_type, sha256, size, description, created_at, owner FROM artifacts WHERE id=?",
                          (artifact_id,)).fetchone()
        if not r:
            return None
        return dict(zip(["id", "name", "media_type", "sha256", "size_bytes", "description", "created_at", "owner"], r, strict=False))

    def get_artifact_bytes(self, artifact_id: str) -> bytes:
        meta = self.artifact_meta(artifact_id)
        if meta is None:
            raise KeyError(artifact_id)
        sha = meta["sha256"]
        if not (len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)):
            raise ValueError("corrupt artifact record")
        return (self.artifact_dir / sha[:2] / sha).read_bytes()

    def list_artifacts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.tx() as c:
            rows = c.execute("SELECT id FROM artifacts ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self.artifact_meta(r[0]) for r in rows]  # type: ignore[misc]

    def storage_bytes(self) -> int:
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
        with self.tx() as c:
            r = c.execute("SELECT job_id FROM cache WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def cache_put(self, key: str, job_id: str) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, job_id, utcnow().isoformat()))

    # ------------------------------------------------------------------ audit
    def audit(self, actor: str, action: str, target: str = "", detail: Any = None) -> None:
        self.audit_log.put({"actor": actor, "action": action, "target": target, "detail": detail,
                            "ts": utcnow().isoformat()})

    def iter_all(self, collection: str) -> Iterator[dict[str, Any]]:
        with self.tx() as c:
            rows = c.execute(f"SELECT payload FROM {self.collections[collection].name}").fetchall()  # nosec B608: identifier from the COLLECTIONS whitelist / validated key; values are bound
        for r in rows:
            yield json.loads(r[0])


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
