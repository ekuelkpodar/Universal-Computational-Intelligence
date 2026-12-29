"""Project membership records (roadmap M6). Stored in the ``settings`` collection as ``kind=membership``.

Each record is ``{project_id, principal, role, revoked}``. Role changes and revocations are new writes to the
same record id, and the change history is in the audit log. ``projects_for`` is read on every authentication,
so a change applies to the next request with no cache to invalidate.
"""

from __future__ import annotations

import hashlib
from typing import Any

from ucip.core.access import ROLE_RANK


def _id(project_id: str, principal: str) -> str:
    return "mem_" + hashlib.sha256(f"{project_id}\0{principal}".encode()).hexdigest()[:24]


class Memberships:
    def __init__(self, store) -> None:
        self.store = store

    def grant(self, project_id: str, principal: str, role: str, *, actor: str = "system") -> dict[str, Any]:
        if role not in ROLE_RANK:
            raise ValueError("invalid role")
        doc = {"kind": "membership", "project_id": project_id, "principal": principal, "role": role,
               "revoked": False}
        self.store.settings.put(doc, id=_id(project_id, principal), kind="membership")
        self.store.audit(actor, "membership_grant", f"{project_id}/{principal}", {"role": role})
        return doc

    def revoke(self, project_id: str, principal: str, *, actor: str = "system") -> None:
        self.store.settings.update(_id(project_id, principal), revoked=True)
        self.store.audit(actor, "membership_revoke", f"{project_id}/{principal}")

    def records_for(self, principal: str) -> list[dict[str, Any]]:
        return [d for d in self.store.settings.list(kind="membership", limit=100_000) if d.get("principal") == principal]

    def projects_for(self, principal: str) -> dict[str, str] | None:
        """Current memberships, or None if the principal never had one (then it is not project-scoped)."""
        recs = self.records_for(principal)
        if not recs:
            return None
        return {d["project_id"]: d["role"] for d in recs if not d.get("revoked")}

    def members(self, project_id: str) -> list[dict[str, Any]]:
        return [d for d in self.store.settings.list(kind="membership", limit=100_000)
                if d.get("project_id") == project_id and not d.get("revoked")]
