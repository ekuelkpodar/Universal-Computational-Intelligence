"""Project membership, OIDC tokens and the shared rate limiter (M6). Two fixture tenants: project ``pa`` (alice)
and project ``pb`` (bob)."""

import logging
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from ucip.api.app import create_app
from ucip.api.oidc import OIDCVerifier
from ucip.api.security import KeyStore, SharedRateLimiter
from ucip.core.access import Principal, can_read, can_submit, can_write
from ucip.runtime.membership import Memberships
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store

DOCS = {
    "a1": {"id": "a1", "owner": "alice", "project_id": "pa"},
    "a2": {"id": "a2", "owner": "carol", "project_id": "pa"},
    "b1": {"id": "b1", "owner": "bob", "project_id": "pb"},
    "own": {"id": "own", "owner": "alice"},
    "pub": {"id": "pub", "owner": "zed", "access": "public"},
    "legacy": {"id": "legacy", "owner": None},
    "shared": {"id": "shared", "owner": "zed", "shared_with": ["alice"]},
    "other": {"id": "other", "owner": "zed"},
}


def visible(p):
    return {k for k, d in DOCS.items() if can_read(p, d)}


def test_scoped_principals_see_only_their_projects():
    alice = Principal("alice", "researcher", projects={"pa": "researcher"})
    bob = Principal("bob", "admin", projects={"pb": "viewer"})  # a global admin role does not cross projects
    assert visible(alice) == {"a1", "a2", "own", "pub", "legacy", "shared"}
    assert visible(bob) == {"b1", "pub", "legacy"}
    assert visible(Principal("root", "admin")) == set(DOCS)
    revoked = Principal("alice", "researcher", projects={})
    assert visible(revoked) == {"own", "pub", "legacy", "shared"}
    assert can_write(alice, DOCS["a1"]) and not can_write(alice, DOCS["a2"])
    assert can_write(Principal("dana", "researcher", projects={"pa": "admin"}), DOCS["a2"])
    assert not can_write(bob, DOCS["b1"])  # viewer in pb
    assert can_submit(alice, "pa") and not can_submit(alice, "pb") and not can_submit(bob, "pb")


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.delenv("UCIP_API_KEYS", raising=False)
    plat = Platform(store=Store(tmp_path, database_url=""), isolation="thread")
    keys = KeyStore(plat.store)
    ka, _ = keys.create("alice", "researcher")
    kb, _ = keys.create("bob", "researcher")
    m = Memberships(plat.store)
    m.grant("pa", "alice", "researcher")
    m.grant("pb", "bob", "researcher")
    client = TestClient(create_app(plat, serve_web=False))
    yield client, plat, m, {"alice": {"x-api-key": ka}, "bob": {"x-api-key": kb}}
    plat.jobs.close()


BODY = {"algorithm_id": "quad", "inputs": {"expression": "x^2", "lower": 0, "upper": 1}, "use_cache": False}


def test_api_enforces_membership_role_changes_and_revocation(api):
    client, plat, m, h = api
    r = client.post("/api/v1/engines/numerical/execute?wait=20", json={**BODY, "project_id": "pa"}, headers=h["alice"])
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    assert client.get(f"/api/v1/jobs/{job_id}", headers=h["alice"]).status_code == 200
    assert client.get(f"/api/v1/jobs/{job_id}", headers=h["bob"]).status_code == 404  # other tenant
    assert job_id not in {j["id"] for j in client.get("/api/v1/jobs", headers=h["bob"]).json()}
    assert client.post("/api/v1/engines/numerical/execute", json={**BODY, "project_id": "pa"},
                       headers=h["bob"]).status_code == 403
    m.grant("pa", "bob", "viewer")  # role change: bob may now read pa, but not run work in it
    assert client.get(f"/api/v1/jobs/{job_id}", headers=h["bob"]).status_code == 200
    assert client.post("/api/v1/engines/numerical/execute", json={**BODY, "project_id": "pa"},
                       headers=h["bob"]).status_code == 403
    assert client.post(f"/api/v1/jobs/{job_id}/cancel", headers=h["bob"]).status_code == 403
    m.revoke("pa", "bob")  # revocation applies to the very next request
    assert client.get(f"/api/v1/jobs/{job_id}", headers=h["bob"]).status_code == 404
    m.revoke("pa", "alice")
    assert client.get(f"/api/v1/jobs/{job_id}", headers=h["alice"]).status_code == 404


def _rsa():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeJWKs:
    def __init__(self, pub):
        self.pub = pub

    def get_signing_key_from_jwt(self, token):
        return type("K", (), {"key": self.pub})()


def _token(key, **over):
    now = int(time.time())
    claims = {"iss": "https://idp.test", "aud": "ucip", "sub": "u1", "iat": now, "exp": now + 300,
              "ucip_role": "researcher", "ucip_projects": {"pa": "researcher"}, **over}
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm="RS256")


def test_oidc_tokens_are_verified_strictly(caplog):
    key = _rsa()
    v = OIDCVerifier("https://idp.test", "ucip", jwk_client=FakeJWKs(key.public_key()))
    p = v.verify(_token(key))
    assert p.name == "oidc:u1" and p.role == "researcher" and p.projects == {"pa": "researcher"}
    bad = [_token(key, aud="other"), _token(key, iss="https://evil"), _token(key, exp=int(time.time()) - 3600),
           _token(key, sub=None), _token(_rsa()), _token(key, ucip_role="superuser"),
           jwt.encode({"iss": "https://idp.test", "aud": "ucip", "sub": "u1", "exp": int(time.time()) + 60,
                       "iat": int(time.time())}, "a-shared-secret-that-is-long-enough-for-hs256", algorithm="HS256")]
    for t in bad:
        with pytest.raises(Exception):  # noqa: B017 - any verification failure
            v.verify(t)
    # a failed token is answered with 401 and never written to the log
    store = Store(caplog_dir := __import__("tempfile").mkdtemp(), database_url="")
    ks = KeyStore(store, oidc=v)
    with caplog.at_level(logging.DEBUG):
        assert ks.lookup(bad[0]) is None
    assert bad[0] not in caplog.text
    store.close()
    del caplog_dir


def test_oidc_memberships_in_store_override_claims(tmp_path):
    key = _rsa()
    v = OIDCVerifier("https://idp.test", "ucip", jwk_client=FakeJWKs(key.public_key()))
    s = Store(tmp_path, database_url="")
    m = Memberships(s)
    m.grant("pb", "oidc:u1", "viewer")
    assert v.verify(_token(key), m).projects == {"pb": "viewer"}
    m.revoke("pb", "oidc:u1")
    assert v.verify(_token(key), m).projects == {}
    s.close()


def test_shared_rate_limiter_is_one_budget_across_replicas(tmp_path):
    a, b = Store(tmp_path, database_url=""), Store(tmp_path, database_url="")
    ra, rb = SharedRateLimiter(a, rate_per_s=0.001, burst=4), SharedRateLimiter(b, rate_per_s=0.001, burst=4)
    got = [ra.allow("alice"), rb.allow("alice"), ra.allow("alice"), rb.allow("alice"), ra.allow("alice"),
           rb.allow("alice")]
    assert got == [True, True, True, True, False, False]
    assert ra.allow("bob")  # separate bucket per principal
    a.close()
    b.close()
