"""Who may read a stored record. Shared by the REST API, the MCP server and the knowledge graph.

Kept free of web-framework imports so every interface can use the same rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ROLE_RANK = {"viewer": 0, "researcher": 1, "admin": 2}


@dataclass
class Principal:
    name: str
    role: str
    key_id: str | None = None

    def has(self, role: str) -> bool:
        return ROLE_RANK[self.role] >= ROLE_RANK[role]


def can_read(p: Principal, doc: dict[str, Any] | None) -> bool:
    """Owner-level isolation: a record is visible to its owner, to users it is shared with and to admins.

    Records without an owner (created before authentication was enabled) and records marked
    ``access: public`` are visible to everyone.
    """
    if doc is None:
        return False
    if p.role == "admin" or doc.get("access") == "public" or doc.get("owner") in (None, p.name):
        return True
    return p.name in (doc.get("shared_with") or [])
