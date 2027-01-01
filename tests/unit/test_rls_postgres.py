"""PostgreSQL row-level security agrees with ``can_read`` for two fixture tenants, after role changes and after
revocation, when queried as a non-owner role (M6). Needs ``UCIP_TEST_DATABASE_URL`` with rights to create
databases and roles; skipped (not passed) otherwise."""

import os
import uuid
from urllib.parse import urlsplit, urlunsplit

import pytest
from ucip.core.access import Principal, can_read
from ucip.runtime import rls
from ucip.runtime.store import Store

PG_URL = os.environ.get("UCIP_TEST_DATABASE_URL", "")
DOCS = [
    {"id": "a1", "owner": "alice", "project_id": "pa"},
    {"id": "a2", "owner": "carol", "project_id": "pa"},
    {"id": "b1", "owner": "bob", "project_id": "pb"},
    {"id": "own", "owner": "alice"},
    {"id": "pub", "owner": "zed", "access": "public"},
    {"id": "legacy", "owner": None},
    {"id": "shared", "owner": "zed", "shared_with": ["alice"]},
    {"id": "other", "owner": "zed"},
]
PRINCIPALS = [
    Principal("alice", "researcher", projects={"pa": "researcher"}),
    Principal("bob", "admin", projects={"pb": "viewer"}),
    Principal("alice", "researcher", projects={}),  # all memberships revoked
    Principal("alice", "researcher", projects={"pa": "viewer", "pb": "viewer"}),  # role change, added project
    Principal("zed", "viewer"),
    Principal("root", "admin"),
]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    if not PG_URL:
        pytest.skip("UCIP_TEST_DATABASE_URL not set")
    import psycopg

    name, role = f"ucip_r_{uuid.uuid4().hex[:8]}", f"ucip_app_{uuid.uuid4().hex[:6]}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
        c.execute(f"CREATE ROLE {role} LOGIN NOSUPERUSER NOBYPASSRLS")
    admin_url = PG_URL.rsplit("/", 1)[0] + "/" + name
    owner = Store(tmp_path_factory.mktemp("rls"), database_url=admin_url)
    for d in DOCS:
        owner.jobs.put(dict(d, status="succeeded"))
        owner.datasets.put(dict(d))
    owner.close()
    rls.install(admin_url, role)
    parts = urlsplit(admin_url)
    host = parts.netloc.rsplit("@", 1)[-1]
    app_url = urlunsplit(parts._replace(netloc=f"{role}@{host}"))
    with psycopg.connect(app_url) as c:  # a superuser or BYPASSRLS role would make every assertion below vacuous
        who, sup, bypass = c.execute("SELECT current_user, rolsuper, rolbypassrls FROM pg_roles "
                                     "WHERE rolname = current_user").fetchone()
    assert (who, sup, bypass) == (role, False, False), (who, sup, bypass)
    yield admin_url, app_url, role
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        c.execute(f"DROP ROLE {role}")


def test_policy_matches_can_read_as_a_non_owner_role(db, tmp_path, monkeypatch):
    _, app_url, _ = db
    monkeypatch.setenv("UCIP_RLS", "1")
    s = Store(tmp_path, database_url=app_url)
    try:
        for p in PRINCIPALS:
            want = {d["id"] for d in DOCS if can_read(p, d)}
            with rls.principal_scope(p):
                got_jobs = {d["id"] for d in s.jobs.list(limit=100)}
                got_ds = {d["id"] for d in s.datasets.list(limit=100)}
            assert got_jobs == want == got_ds, (p, got_jobs, want)
    finally:
        s.close()


def test_connections_that_state_no_principal_see_nothing(db):
    import psycopg

    _, app_url, _ = db
    with psycopg.connect(app_url) as c:
        assert c.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("ALTER TABLE jobs DISABLE ROW LEVEL SECURITY")


def test_writes_into_another_tenant_are_refused(db, tmp_path, monkeypatch):
    import psycopg

    _, app_url, _ = db
    monkeypatch.setenv("UCIP_RLS", "1")
    s = Store(tmp_path, database_url=app_url)
    try:
        with rls.principal_scope(PRINCIPALS[0]):
            s.jobs.put({"id": "a3", "owner": "alice", "project_id": "pa", "status": "queued"})
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                s.jobs.put({"id": "b9", "owner": "alice", "project_id": "pb", "status": "queued"})
            assert s.jobs.get("b1") is None  # invisible, so not modifiable either
            with pytest.raises(KeyError):
                s.jobs.update("b1", status="cancelled")
    finally:
        s.close()


def test_background_service_scope_sees_all(db, tmp_path, monkeypatch):
    _, app_url, _ = db
    monkeypatch.setenv("UCIP_RLS", "1")
    s = Store(tmp_path, database_url=app_url)
    try:
        assert {d["id"] for d in s.datasets.list(limit=100)} == {d["id"] for d in DOCS}
    finally:
        s.close()


def test_api_requests_are_filtered_by_the_database(db, tmp_path, monkeypatch):
    """With the application check switched off, the database alone still hides the other tenant's records,
    which shows each request's principal reaches its queries."""
    from fastapi.testclient import TestClient
    from ucip.api import app as app_module
    from ucip.api.security import KeyStore
    from ucip.runtime.membership import Memberships
    from ucip.runtime.platform import Platform

    _, app_url, _ = db
    monkeypatch.setenv("UCIP_RLS", "1")
    monkeypatch.delenv("UCIP_API_KEYS", raising=False)
    plat = Platform(store=Store(tmp_path, database_url=app_url), isolation="thread")
    try:
        keys = KeyStore(plat.store)
        ka, _ = keys.create("alice", "researcher")
        kb, _ = keys.create("bob", "researcher")
        Memberships(plat.store).grant("pa", "alice", "researcher")
        Memberships(plat.store).grant("pb", "bob", "researcher")
        monkeypatch.setattr(app_module, "can_read", lambda p, d: d is not None)
        client = TestClient(app_module.create_app(plat, serve_web=False))
        assert client.get("/api/v1/jobs/a1", headers={"x-api-key": ka}).status_code == 200
        assert client.get("/api/v1/jobs/a1", headers={"x-api-key": kb}).status_code == 404
        listed = {j["id"] for j in client.get("/api/v1/jobs?limit=100", headers={"x-api-key": kb}).json()}
        assert "a1" not in listed and "b1" in listed
    finally:
        plat.jobs.close()
        plat.store.close()
