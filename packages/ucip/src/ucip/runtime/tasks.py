"""Bounded background execution for orchestration, plus recovery after a restart.

Orchestrations (workflow runs and replays, discovery investigations, research projects) coordinate
jobs. The computation itself runs in the job manager, isolated in worker processes when
``isolation="process"``. Orchestration threads only wait on jobs and write records. They are
bounded by :class:`TaskRunner`, so a burst of requests cannot create unbounded threads in the
server.

Every record an orchestration or job is working on carries a ``supervisor`` tag
(``host:pid:boot``) naming the process driving it. :func:`recover` uses that tag at startup to
mark records whose supervising process no longer exists as interrupted. A record driven by
another live process sharing the same store is left alone.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ucip.core.schemas import utcnow

log = logging.getLogger(__name__)

_BOOT = uuid.uuid4().hex[:8]
SUPERVISOR = f"{socket.gethostname()}:{os.getpid()}:{_BOOT}"

# non-terminal statuses per collection that mean "a process is actively driving this record"
ACTIVE = {
    "workflow_runs": ("running", "queued"),
    "research_projects": ("running", "queued"),
}


def supervisor_tag() -> str:
    """Tag of the current process (recomputed after fork so children do not claim the parent's records)."""
    global SUPERVISOR
    host, pid, _ = SUPERVISOR.rsplit(":", 2)
    if int(pid) != os.getpid():
        SUPERVISOR = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    return SUPERVISOR


HEARTBEAT_INTERVAL_S = float(os.environ.get("UCIP_HEARTBEAT_INTERVAL_S", "15"))
HEARTBEAT_STALE_S = float(os.environ.get("UCIP_HEARTBEAT_STALE_S", "90"))


def supervisor_alive(tag: str | None, store: Any = None) -> bool:
    """Whether the process named by ``tag`` may still be driving its record.

    Records without a tag (written before tags existed) count as orphaned. A process on this host is checked
    directly. A process on another host (another API replica sharing the database) is alive while its heartbeat
    in ``store`` is fresher than ``UCIP_HEARTBEAT_STALE_S`` (default 90 s); with no store, or no heartbeat recorded
    for it, it counts as alive, because it cannot be checked from here.
    """
    if not tag:
        return False
    try:
        host, pid_s, boot = tag.rsplit(":", 2)
        pid = int(pid_s)
    except ValueError:
        return False
    if host != socket.gethostname():
        if store is None:
            return True
        age = store.heartbeat_age_s(tag)
        return age is None or age <= HEARTBEAT_STALE_S
    if tag == supervisor_tag():
        return True
    if pid == os.getpid():
        return False  # same pid, different boot id: an earlier process that reused our pid
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class TaskRunner:
    """A bounded pool for orchestration work with a per-owner cap."""

    def __init__(self, max_concurrent: int | None = None, max_per_owner: int | None = None) -> None:
        self.max_concurrent = max_concurrent or int(os.environ.get("UCIP_MAX_ORCHESTRATIONS", "8"))
        self.max_per_owner = max_per_owner or int(os.environ.get("UCIP_MAX_ORCHESTRATIONS_PER_OWNER", "4"))
        self._pool = ThreadPoolExecutor(max_workers=self.max_concurrent, thread_name_prefix="ucip-orchestration")
        self._lock = threading.Lock()
        self._per_owner: dict[str, int] = {}
        self._active: dict[str, dict[str, Any]] = {}
        self._stats = {"submitted": 0, "completed": 0, "failed": 0, "rejected": 0}

    def submit(self, kind: str, target_id: str, fn: Callable[..., Any], *args: Any, owner: str | None = None,
               on_error: Callable[[BaseException], None] | None = None, **kw: Any):
        """Queue ``fn(*args, **kw)``. Raises ``RuntimeError`` when the owner already has too many active tasks."""
        key = owner or "-"
        with self._lock:
            if self._per_owner.get(key, 0) >= self.max_per_owner:
                self._stats["rejected"] += 1
                raise RuntimeError(f"too many active orchestrations for this user (limit {self.max_per_owner}); "
                                   "wait for one to finish")
            self._per_owner[key] = self._per_owner.get(key, 0) + 1
            self._active[target_id] = {"kind": kind, "target_id": target_id, "owner": owner, "state": "queued",
                                       "queued_at": utcnow().isoformat()}
            self._stats["submitted"] += 1

        def call() -> Any:
            with self._lock:
                self._active[target_id]["state"] = "running"
            try:
                out = fn(*args, **kw)
                with self._lock:
                    self._stats["completed"] += 1
                return out
            except BaseException as exc:  # noqa: BLE001 - recorded on the target, never lost silently
                log.exception("%s %s failed", kind, target_id)
                with self._lock:
                    self._stats["failed"] += 1
                if on_error:
                    try:
                        on_error(exc)
                    except Exception:  # pragma: no cover - defensive
                        log.exception("error handler for %s failed", target_id)
                return None
            finally:
                with self._lock:
                    self._per_owner[key] -= 1
                    self._active.pop(target_id, None)

        return self._pool.submit(call)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {**self._stats, "active": list(self._active.values()), "max_concurrent": self.max_concurrent,
                    "max_per_owner": self.max_per_owner}

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)


def recover(store, jobs) -> dict[str, int]:
    """Mark orphaned jobs and orchestration records as interrupted. Safe to call at every startup."""
    counts = {"jobs": jobs.recover_orphans()}
    now = utcnow().isoformat()
    for coll_name, statuses in ACTIVE.items():
        coll = getattr(store, coll_name)
        n = 0
        for st in statuses:
            for doc in coll.list(status=st, limit=100_000):
                if supervisor_alive(doc.get("supervisor"), store):
                    continue
                coll.update(doc["id"], status="failed", interrupted=True, ended_at=now,
                            error="interrupted: the server stopped while this was running; start it again")
                n += 1
        counts[coll_name] = n
    if any(counts.values()):
        log.warning("recovered orphaned records after restart: %s", counts)
    return counts
