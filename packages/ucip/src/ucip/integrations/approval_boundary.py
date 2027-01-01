"""An independent approval boundary, standing in for AEGIS-T2A (roadmap M7 fixture).

The boundary holds its own Ed25519 signing key. UCIP holds only the public key, so it cannot approve its own
requests: it can only check that a decision was signed by the authority. A decision is bound to one exact
request by the SHA-256 of the request's canonical JSON. It carries an expiry. An approver may not decide on a
request it made itself.

This module is a local fixture with the shape of an independent boundary. In a deployment the boundary runs
in another trust domain, and only its public key and decisions cross over.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ucip.contracts import validate


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def request_digest(request: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(request)).hexdigest()


def _signed_part(d: dict[str, Any]) -> bytes:
    return canonical({k: v for k, v in d.items() if k != "signature"})


class ApprovalAuthority:
    """The independent side. Never instantiated inside UCIP's own process in a deployment."""

    def __init__(self, authority: str = "aegis-t2a-fixture") -> None:
        self._key = Ed25519PrivateKey.generate()
        self.authority = authority

    @property
    def public_key(self) -> Ed25519PublicKey:
        return self._key.public_key()

    def decide(self, request: dict[str, Any], *, approver: str, approve: bool, rationale: str,
               ttl: timedelta = timedelta(hours=1), now: datetime | None = None) -> dict[str, Any]:
        if approver == request.get("requester"):
            raise PermissionError("an approver may not decide on its own request")
        now = now or datetime.now(UTC)
        d = {"schema": "ucip.approval-decision/1", "decision_id": f"dec_{uuid.uuid4().hex[:16]}",
             "request_digest": request_digest(request), "action": request["action"],
             "decision": "approve" if approve else "deny", "approver": {"id": approver, "authority": self.authority},
             "requester": request["requester"], "decided_at": now.isoformat(), "expires_at": (now + ttl).isoformat(),
             "rationale": rationale}
        d["signature"] = {"alg": "Ed25519", "value": self._key.sign(_signed_part(d)).hex()}
        return d


class DecisionRejected(PermissionError):
    pass


def verify_decision(decision: dict[str, Any], request: dict[str, Any], public_key: Ed25519PublicKey, *,
                    now: datetime | None = None) -> dict[str, Any]:
    """UCIP's side: accept a decision only if it is well formed, signed by the authority, about this exact request,
    unexpired, and not decided by the requester. Returns the decision; raises DecisionRejected otherwise."""
    try:
        validate("approval-decision", decision)
    except ValueError as exc:
        raise DecisionRejected(f"malformed decision: {exc}") from None
    try:
        public_key.verify(bytes.fromhex(decision["signature"]["value"]), _signed_part(decision))
    except (InvalidSignature, ValueError):
        raise DecisionRejected("signature does not verify against the approval authority's key") from None
    if decision["request_digest"] != request_digest(request):
        raise DecisionRejected("decision is for a different request")
    if decision["action"] != request["action"] or decision["requester"] != request["requester"]:
        raise DecisionRejected("decision fields do not match the request")
    if decision["approver"]["id"] == request["requester"]:
        raise DecisionRejected("self-approval")
    now = now or datetime.now(UTC)
    if datetime.fromisoformat(decision["expires_at"]) <= now:
        raise DecisionRejected("decision expired")
    return decision
