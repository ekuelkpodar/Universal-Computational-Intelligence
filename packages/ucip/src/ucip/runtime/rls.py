"""PostgreSQL row-level security (roadmap M6): the database itself enforces ``ucip.core.access.can_read``.

Install once, as the owner of the tables, with ``ucip rls-install --app-role ucip_app``. Then run the API as
that non-owner role with ``UCIP_RLS=1``. Each transaction records who is asking, via transaction-local settings
set from the request's principal (``principal_scope``):

* ``ucip.principal`` — the principal's name;
* ``ucip.scoped`` and ``ucip.projects`` — whether it is project-scoped, and its current projects;
* ``ucip.unrestricted`` — on only for an unscoped admin, or for the platform's own background service work.

A connection that sets nothing sees no rows (fail closed). ``FORCE ROW LEVEL SECURITY`` applies the policy to
the table owner as well. The policy mirrors ``can_read`` clause for clause; ``tests/unit/test_rls_postgres.py``
checks the two agree on two fixture tenants, after role changes and after revocation. The application check
stays in place: on SQLite, which has no RLS, it is the only one.

Scope of the guarantee: rows of the document collections. Artifact bytes are content-addressed and reached
only through records the policy has already filtered. The ``artifacts``, ``cache`` and ``settings`` tables are
not covered by the policy; the application checks guard them.
"""

from __future__ import annotations

import contextvars
import re
from contextlib import contextmanager

from ucip.core.access import Principal

RLS_TABLES = ("datasets", "jobs", "experiments", "models", "hypotheses", "workflows", "workflow_runs",
              "research_projects", "twins", "evaluation_plans")
_ROLE = re.compile(r"[a-z_][a-z0-9_]{0,62}")

_current: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar("ucip_rls_scope", default=None)
SERVICE = {"principal": "ucip-service", "scoped": "off", "projects": "", "unrestricted": "on"}

POLICY = """
CASE
  WHEN coalesce(current_setting('ucip.principal', true), '') = '' THEN false
  WHEN current_setting('ucip.scoped', true) = 'on' AND (payload::jsonb ->> 'project_id') IS NOT NULL
    THEN (payload::jsonb ->> 'project_id') = ANY (string_to_array(current_setting('ucip.projects', true), ','))
  ELSE current_setting('ucip.unrestricted', true) = 'on'
    OR (payload::jsonb ->> 'access') = 'public'
    OR (payload::jsonb ->> 'owner') IS NULL
    OR (payload::jsonb ->> 'owner') = current_setting('ucip.principal', true)
    OR coalesce(payload::jsonb -> 'shared_with', '[]'::jsonb) @> to_jsonb(current_setting('ucip.principal', true))
END"""


def scope_for(p: Principal) -> dict[str, str]:
    projects = sorted(p.projects or {})
    if any("," in x for x in projects):
        raise ValueError("project ids may not contain commas")
    return {"principal": p.name, "scoped": "on" if p.projects is not None else "off", "projects": ",".join(projects),
            "unrestricted": "on" if p.unrestricted_admin else "off"}


@contextmanager
def principal_scope(p: Principal | None):
    """Run the enclosed store calls as ``p`` (None: as the platform's background service)."""
    token = _current.set(scope_for(p) if p is not None else dict(SERVICE))
    try:
        yield
    finally:
        _current.reset(token)


def current_scope() -> dict[str, str]:
    return _current.get() or SERVICE


def apply(conn) -> None:
    """Set the transaction-local scope on a connection (called by the PostgreSQL backend when RLS is on)."""
    s = current_scope()
    conn.execute("SELECT set_config('ucip.principal', ?, true), set_config('ucip.scoped', ?, true), "
                 "set_config('ucip.projects', ?, true), set_config('ucip.unrestricted', ?, true)",
                 (s["principal"], s["scoped"], s["projects"], s["unrestricted"]))


def install_sql(app_role: str) -> list[str]:
    if not _ROLE.fullmatch(app_role):
        raise ValueError("invalid role name")
    out = []
    for t in RLS_TABLES:
        out += [f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY", f"ALTER TABLE {t} FORCE ROW LEVEL SECURITY",
                f"DROP POLICY IF EXISTS ucip_access ON {t}",
                f"CREATE POLICY ucip_access ON {t} USING ({POLICY}) WITH CHECK ({POLICY})",
                f"GRANT SELECT, INSERT, UPDATE, DELETE ON {t} TO {app_role}"]
    out += [f"GRANT SELECT, INSERT, UPDATE, DELETE ON artifacts, cache, settings, audit_log TO {app_role}"]
    return out


def install(admin_url: str, app_role: str) -> None:
    import psycopg

    with psycopg.connect(admin_url, autocommit=False) as c:
        for stmt in install_sql(app_role):
            c.execute(stmt)  # nosec B608 - table names from RLS_TABLES, role validated above
        c.commit()
