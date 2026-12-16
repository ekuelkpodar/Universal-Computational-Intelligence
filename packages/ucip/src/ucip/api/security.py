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
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request

ROLE_RANK = {"viewer": 0, "researcher": 1, "admin": 2}


@dataclass
class Principal:
    name: str
    role: str
    key_id: str | None = None

    def has(self, role: str) -> bool:
        return ROLE_RANK[self.role] >= ROLE_RANK[role]


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class KeyStore:
    def __init__(self, store) -> None:
        self.store = store
        self.env_keys: dict[str, tuple[str, str]] = {}
        for i, item in enumerate(filter(None, os.environ.get("UCIP_API_KEYS", "").split(","))):
            parts = item.strip().split(":")
            if len(parts) < 2 or parts[1] not in ROLE_RANK:
                continue
            self.env_keys[_hash(parts[0])] = (parts[1], parts[2] if len(parts) > 2 else f"env-key-{i}")

    @property
    def auth_enabled(self) -> bool:
        return bool(self.env_keys) or bool(self._stored())

    def _stored(self) -> list[dict]:
        return [d for d in self.store.settings.list(kind="api_key", limit=1000) if not d.get("revoked")]

    def lookup(self, key: str) -> Principal | None:
        h = _hash(key)
        for eh, (role, name) in self.env_keys.items():
            if hmac.compare_digest(eh, h):
                return Principal(name=name, role=role, key_id=eh[:12])
        for d in self._stored():
            if hmac.compare_digest(d["hash"], h):
                return Principal(name=d["name"], role=d["role"], key_id=d["id"])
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


def principal_dependency(keys: KeyStore, limiter: RateLimiter):
    def get_principal(request: Request) -> Principal:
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
        request.state.principal = p
        return p

    return get_principal


def require(role: str, dep):
    def checker(p: Principal = Depends(dep)) -> Principal:
        if not p.has(role):
            raise HTTPException(403, f"requires role '{role}'")
        return p

    return checker


def can_read(p: Principal, doc: dict | None) -> bool:
    """Owner/project-level isolation: private resources are visible to their owner and admins."""
    if doc is None:
        return False
    if p.role == "admin" or doc.get("access") == "public" or doc.get("owner") in (None, p.name):
        return True
    return p.name in (doc.get("shared_with") or [])
