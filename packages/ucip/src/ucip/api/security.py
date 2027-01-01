"""Authentication, role-based authorization, rate limiting and audit helpers for the API.

API keys are configured with ``UCIP_API_KEYS="<key>:<role>[:<name>],..."`` or created by an admin
through the API (stored as SHA-256 hashes, never in plain text). Roles: ``viewer`` (read),
``researcher`` (read + execute + upload), ``admin`` (everything). With no keys configured the
server runs in *local development mode*: requests are attributed to ``local`` with admin rights,
and ``/health`` reports this so it is never mistaken for a secured deployment.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time

from fastapi import Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from ucip.api.oidc import looks_like_jwt
from ucip.core.access import ROLE_RANK, Principal, can_read, can_submit, can_write
from ucip.runtime import rls
from ucip.runtime.membership import Memberships

__all__ = ["ROLE_RANK", "KeyStore", "Principal", "RateLimiter", "SharedRateLimiter", "can_read", "can_submit",
           "can_write", "principal_dependency", "require"]

def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class KeyStore:
    def __init__(self, store, oidc=None) -> None:
        self.store = store
        self.memberships = Memberships(store)
        self.oidc = oidc
        self.env_keys: dict[str, tuple[str, str]] = {}
        for i, item in enumerate(filter(None, os.environ.get("UCIP_API_KEYS", "").split(","))):
            parts = item.strip().split(":")
            if len(parts) < 2 or parts[1] not in ROLE_RANK:
                continue
            self.env_keys[_hash(parts[0])] = (parts[1], parts[2] if len(parts) > 2 else f"env-key-{i}")

    @property
    def auth_enabled(self) -> bool:
        return bool(self.env_keys) or self.oidc is not None or bool(self._stored())

    def _stored(self) -> list[dict]:
        return [d for d in self.store.settings.list(kind="api_key", limit=1000) if not d.get("revoked")]

    def lookup(self, key: str) -> Principal | None:
        if self.oidc is not None and looks_like_jwt(key):
            try:
                return self.oidc.verify(key, self.memberships)
            except Exception:  # noqa: BLE001 - any verification failure is a 401; the token is not logged
                return None
        h = _hash(key)
        for eh, (role, name) in self.env_keys.items():
            if hmac.compare_digest(eh, h):
                return Principal(name=name, role=role, key_id=eh[:12], projects=self.memberships.projects_for(name))
        for d in self._stored():
            if hmac.compare_digest(d["hash"], h):
                return Principal(name=d["name"], role=d["role"], key_id=d["id"],
                                 projects=self.memberships.projects_for(d["name"]))
        return None

    def create(self, name: str, role: str) -> tuple[str, dict]:
        if role not in ROLE_RANK:
            raise ValueError("invalid role")
        key = "ucip_" + secrets.token_urlsafe(32)
        doc = {"name": name, "role": role, "hash": _hash(key), "kind": "api_key", "prefix": key[:9]}
        doc_id = self.store.settings.put(doc, kind="api_key")
        return key, {"id": doc_id, "name": name, "role": role, "prefix": doc["prefix"]}

    def revoke(self, key_id: str) -> None:
        self.store.settings.update(key_id, revoked=True)

    def list(self) -> list[dict]:
        return [{"id": d["id"], "name": d["name"], "role": d["role"], "prefix": d.get("prefix"), "revoked": d.get("revoked", False),
                 "created_at": d.get("created_at")} for d in self.store.settings.list(kind="api_key", limit=1000)]


class RateLimiter:
    """Token bucket per principal."""

    def __init__(self, rate_per_s: float = 20.0, burst: int = 60) -> None:
        self.rate, self.burst = rate_per_s, burst
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, who: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(who, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1:
                self._b[who] = (tokens, now)
                return False
            self._b[who] = (tokens - 1, now)
            return True


class SharedRateLimiter:
    """Token bucket per principal kept in the shared store, so every API replica draws from one budget.

    Each check is one atomic read-modify-write of the principal's bucket row (row lock on PostgreSQL). Wall-clock
    time is used, so replicas need synchronised clocks (NTP); skew only shifts refill, never grants a burst.
    """

    def __init__(self, store, rate_per_s: float = 20.0, burst: int = 60) -> None:
        self.store, self.rate, self.burst = store, rate_per_s, burst

    def allow(self, who: str) -> bool:
        doc_id = "rl_" + hashlib.sha256(who.encode()).hexdigest()[:24]
        now = time.time()
        if self.store.settings.get(doc_id) is None:
            try:
                self.store.settings.put({"kind": "rate_bucket", "tokens": float(self.burst), "t": now}, id=doc_id,
                                        kind="rate_bucket")
            except Exception:  # noqa: BLE001 - created concurrently by another replica
                pass
        out: dict[str, bool] = {}

        def fn(doc):
            tokens = min(self.burst, doc.get("tokens", self.burst) + max(0.0, now - doc.get("t", now)) * self.rate)
            out["ok"] = tokens >= 1
            return {"tokens": tokens - 1 if out["ok"] else tokens, "t": max(now, doc.get("t", now))}

        self.store.settings.modify(doc_id, fn)
        return out["ok"]


def make_rate_limiter(store) -> RateLimiter | SharedRateLimiter:
    rate, burst = float(os.environ.get("UCIP_RATE_PER_S", "50")), int(os.environ.get("UCIP_RATE_BURST", "200"))
    if os.environ.get("UCIP_RATE_LIMIT_SHARED", "").lower() in ("1", "true", "yes"):
        return SharedRateLimiter(store, rate, burst)
    return RateLimiter(rate, burst)


def principal_dependency(keys: KeyStore, limiter):
    def resolve(request: Request) -> Principal:
        if not keys.auth_enabled:
            p = Principal(name="local", role="admin")
        else:
            auth = request.headers.get("authorization", "")
            key = auth[7:] if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
            if not key and request.url.path.endswith("/events"):
                key = request.query_params.get("api_key", "")  # EventSource cannot send headers
            p = keys.lookup(key) if key else None
            if p is None:
                raise HTTPException(401, "missing or invalid API key")
        if not limiter.allow(p.name):
            raise HTTPException(429, "rate limit exceeded")
        return p

    async def get_principal(request: Request) -> Principal:
        # the lookup does blocking I/O, so it runs in the thread pool; the scope is set here, in the request's own
        # context, so the endpoint (run in the pool with a copy of this context) queries as this principal
        p = await run_in_threadpool(resolve, request)
        request.state.principal = p
        rls._current.set(rls.scope_for(p))
        return p

    return get_principal


def require(role: str, dep):
    def checker(p: Principal = Depends(dep)) -> Principal:
        if not p.has(role):
            raise HTTPException(403, f"requires role '{role}'")
        return p

    return checker



