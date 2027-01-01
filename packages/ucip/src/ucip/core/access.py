"""Who may read or change a stored record. Shared by the REST API, the MCP server, evidence export and the
knowledge graph, so every interface applies one rule.

Kept free of web-framework imports so every interface can use the same rule.

Two layers:

* Owner level (unchanged since before M6): a record is visible to its owner, to users it is shared with and to
  admins. Records without an owner, and records marked ``access: public``, are visible to everyone.
* Project level (M6): a principal with ``projects`` set (project id → role) is *project-scoped*. A scoped
  principal sees a record that carries a ``project_id`` only if it is a current member of that project,
  whatever its global role. Revoking a membership takes effect at the next request, because memberships are
  read from the store on each authentication. A principal whose memberships were all revoked stays scoped,
  with no projects, so revocation never widens access.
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
    projects: dict[str, str] | None = None  # project id -> role in it; None = not project-scoped

    def has(self, role: str, project: str | None = None) -> bool:
        if project is not None and self.projects is not None:
            r = self.projects.get(project)
            return r is not None and ROLE_RANK[r] >= ROLE_RANK[role] and ROLE_RANK[self.role] >= ROLE_RANK[role]
        return ROLE_RANK[self.role] >= ROLE_RANK[role]

    @property
    def unrestricted_admin(self) -> bool:
        return self.role == "admin" and self.projects is None


def can_read(p: Principal, doc: dict[str, Any] | None) -> bool:
    if doc is None:
        return False
    project = doc.get("project_id")
    if p.projects is not None and project is not None:
        return project in p.projects
    if p.unrestricted_admin or doc.get("access") == "public" or doc.get("owner") in (None, p.name):
        return True
    return p.name in (doc.get("shared_with") or [])


def can_write(p: Principal, doc: dict[str, Any] | None) -> bool:
    """Change or delete: the owner, an unrestricted admin, or a project member with at least researcher rights
    (project admins may change anyone's record in their project)."""
    if not can_read(p, doc):
        return False
    project = doc.get("project_id")
    if p.projects is not None and project is not None:
        r = p.projects.get(project, "viewer")
        return ROLE_RANK[r] >= ROLE_RANK["admin"] or (ROLE_RANK[r] >= ROLE_RANK["researcher"]
                                                      and doc.get("owner") in (None, p.name))
    return p.unrestricted_admin or doc.get("owner") in (None, p.name)


def can_submit(p: Principal, project_id: str | None) -> bool:
    """Run work in a project: researcher rights globally and, for a scoped principal, in that project."""
    if not p.has("researcher"):
        return False
    if project_id is None or p.projects is None:
        return True
    return p.has("researcher", project_id)
