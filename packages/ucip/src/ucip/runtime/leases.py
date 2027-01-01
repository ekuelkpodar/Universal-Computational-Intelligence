"""Job leases with fencing tokens, attempt history, transient-only retry and idempotent publication (roadmap M6).

Each claim of a job bumps its ``attempt`` counter and writes a lease ``{token, holder, expires_at}``; the token is
the attempt number and only increases. A worker renews its lease while it runs. Every write a worker makes on the
job afterwards is *fenced*: it is applied only if the stored lease token still equals the worker's token. A
worker that lost its lease (it stalled or its host died, and the job was reclaimed) therefore cannot overwrite the
authoritative result of the newer attempt.

``reap_expired`` returns running jobs with an expired lease to the queue when the loss is transient (the worker
disappeared) and attempts remain, otherwise fails them as ``interrupted``. Failures the job itself produced
(invalid input, errors, timeouts, memory limits) are never retried.

``publish_once`` performs the one downstream action of a finished job (recording its completion event) at most
once per job, whichever worker or recovery pass gets there first.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any

from ucip.core.schemas import utcnow

LEASE_S = float(os.environ.get("UCIP_LEASE_S", "60"))
MAX_ATTEMPTS = int(os.environ.get("UCIP_MAX_ATTEMPTS", "3"))
TRANSIENT = frozenset({"worker_lost"})  # only losses of the executor are retried


class LeaseLost(RuntimeError):
    """The caller's fencing token is stale: another attempt owns the job now."""


def _now():
    return utcnow()


def _iso(dt) -> str:
    return dt.isoformat()


def claim_fields(doc: dict[str, Any], holder: str, lease_s: float = LEASE_S) -> dict[str, Any]:
    """Fields to merge when ``holder`` claims ``doc`` (used inside an atomic claim)."""
    attempt = int(doc.get("attempt") or 0) + 1
    now = _now()
    history = list(doc.get("attempts") or [])
    history.append({"attempt": attempt, "holder": holder, "started_at": _iso(now), "outcome": None})
    return {"attempt": attempt, "attempts": history,
            "lease": {"token": attempt, "holder": holder, "expires_at": _iso(now + timedelta(seconds=lease_s))}}


def acquire(store, job_id: str, holder: str, lease_s: float = LEASE_S, *, from_status: str = "queued",
            extra: dict[str, Any] | None = None) -> int | None:
    """Claim a specific queued job; returns the fencing token, or None if it is not claimable."""
    out: dict[str, Any] = {}

    def fn(doc):
        if doc.get("status") != from_status:
            return None
        f = claim_fields(doc, holder, lease_s)
        out["token"] = f["attempt"]
        return {**f, "status": "running", **(extra or {})}

    store.jobs.modify(job_id, fn)
    return out.get("token")


def renew(store, job_id: str, token: int, lease_s: float = LEASE_S) -> bool:
    ok: dict[str, bool] = {}

    def fn(doc):
        lease = doc.get("lease") or {}
        if lease.get("token") != token or doc.get("status") != "running":
            return None
        ok["v"] = True
        return {"lease": {**lease, "expires_at": _iso(_now() + timedelta(seconds=lease_s))}}

    try:
        store.jobs.modify(job_id, fn)
    except KeyError:
        return False
    return bool(ok)


def fenced_update(store, job_id: str, token: int | None, fields: dict[str, Any] | None = None, *,
                  fn=None, outcome: str | None = None) -> dict[str, Any] | None:
    """Apply ``fields`` (or ``fn(doc)``) only if ``token`` still owns the job. ``token=None`` means an unleased
    (legacy or local) job and is applied unconditionally. Returns the written document, or None if fenced off."""
    res: dict[str, Any] = {}

    def wrap(doc):
        lease = doc.get("lease")
        if token is not None and (lease or {}).get("token") != token:
            return None
        changes = fn(doc) if fn is not None else dict(fields or {})
        if changes is None:
            return None
        if outcome is not None and doc.get("attempts"):
            hist = [dict(a) for a in doc["attempts"]]
            for a in hist:
                if a["attempt"] == (token if token is not None else hist[-1]["attempt"]):
                    a["outcome"] = outcome
                    a["ended_at"] = _iso(_now())
            changes["attempts"] = hist
        res["applied"] = True
        return changes

    doc = store.jobs.modify(job_id, wrap)
    return doc if res else None


def reap_expired(store, *, max_attempts: int = MAX_ATTEMPTS, now=None, limit: int = 100_000) -> dict[str, list[str]]:
    """Requeue (transient loss, attempts left) or fail running jobs whose lease expired."""
    now = now or _now()
    requeued, failed = [], []
    for job in store.jobs.list(status="running", limit=limit):
        lease = job.get("lease")
        if not lease or lease.get("expires_at") is None or lease["expires_at"] > _iso(now):
            continue
        token = lease["token"]
        decision: dict[str, str] = {}

        def fn(doc, token=token, decision=decision):
            cur = doc.get("lease") or {}
            if doc.get("status") != "running" or cur.get("token") != token or cur.get("expires_at", "") > _iso(now):
                return None  # renewed or finished meanwhile
            hist = [dict(a) for a in doc.get("attempts") or []]
            if hist:
                hist[-1]["outcome"] = "lease_expired"
                hist[-1]["ended_at"] = _iso(now)
            if int(doc.get("attempt") or 0) < max_attempts:
                decision["v"] = "requeued"
                return {"status": "queued", "lease": None, "attempts": hist, "message": "requeued after worker loss",
                        "retry_reason": "worker_lost"}
            decision["v"] = "failed"
            return {"status": "failed", "lease": None, "attempts": hist, "failure_kind": "interrupted",
                    "error": f"worker lost on {doc.get('attempt')} attempts (limit {max_attempts})",
                    "ended_at": _iso(now), "message": "failed"}

        try:
            store.jobs.modify(job["id"], fn)
        except KeyError:
            continue
        if decision.get("v") == "requeued":
            requeued.append(job["id"])
        elif decision.get("v") == "failed":
            failed.append(job["id"])
    return {"requeued": requeued, "failed": failed}


def publish_once(store, job_id: str, event: dict[str, Any]) -> bool:
    """Record the job's completion event exactly once. Returns True only for the call that published it."""
    out: dict[str, bool] = {}

    def fn(doc):
        if doc.get("published_at") is not None or doc.get("status") not in ("succeeded", "failed", "cancelled",
                                                                            "timed_out"):
            return None
        out["v"] = True
        return {"published_at": _iso(_now()), "publication": {**event, "attempt": doc.get("attempt")}}

    try:
        store.jobs.modify(job_id, fn)
    except KeyError:
        return False
    return bool(out)


def publish_pending(store, limit: int = 10_000) -> list[str]:
    """Recovery pass: publish finished jobs whose worker died between persisting the result and publishing."""
    done = []
    for st in ("succeeded", "failed", "cancelled", "timed_out"):
        for job in store.jobs.list(status=st, limit=limit):
            if job.get("published_at") is None and publish_once(store, job["id"], {"status": st, "by": "recovery"}):
                done.append(job["id"])
    return done
