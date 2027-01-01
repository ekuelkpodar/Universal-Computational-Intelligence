"""OpenID Connect bearer tokens (roadmap M6), verified with PyJWT against the issuer's published JWKS.

Configured with ``UCIP_OIDC_ISSUER``, ``UCIP_OIDC_AUDIENCE`` and ``UCIP_OIDC_JWKS_URL`` (none are secrets).
A token is accepted only if all of the following hold:

* its signature verifies with an asymmetric algorithm (RS256 or ES256; ``none`` and HMAC are refused);
* ``iss`` and ``aud`` match;
* ``exp`` is in the future and ``iat`` is present (60 s of leeway);
* ``sub`` is present.

The role comes from the ``ucip_role`` claim (default ``viewer``). Project memberships come from the store when
the subject has any; otherwise they come from the ``ucip_projects`` claim (``{"proj": "role"}``). Tokens are
never logged or stored.
"""

from __future__ import annotations

import os
from typing import Any

import jwt

from ucip.core.access import ROLE_RANK, Principal

ALGORITHMS = ["RS256", "ES256"]


class OIDCVerifier:
    def __init__(self, issuer: str, audience: str, jwks_url: str | None = None, *, jwk_client: Any = None,
                 leeway_s: int = 60) -> None:
        self.issuer, self.audience, self.leeway = issuer, audience, leeway_s
        self.jwks = jwk_client or jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=600)

    @classmethod
    def from_env(cls) -> OIDCVerifier | None:
        iss, aud, url = (os.environ.get(k, "") for k in ("UCIP_OIDC_ISSUER", "UCIP_OIDC_AUDIENCE", "UCIP_OIDC_JWKS_URL"))
        return cls(iss, aud, url) if iss and aud and url else None

    def verify(self, token: str, memberships=None) -> Principal:
        key = self.jwks.get_signing_key_from_jwt(token)
        claims = jwt.decode(token, key.key, algorithms=ALGORITHMS, audience=self.audience, issuer=self.issuer,
                            leeway=self.leeway, options={"require": ["exp", "iat", "iss", "aud", "sub"]})
        role = claims.get("ucip_role", "viewer")
        if role not in ROLE_RANK:
            raise jwt.InvalidTokenError("unknown ucip_role")
        name = f"oidc:{claims['sub']}"
        projects = memberships.projects_for(name) if memberships is not None else None
        if projects is None and isinstance(claims.get("ucip_projects"), dict):
            projects = {str(k): v for k, v in claims["ucip_projects"].items() if v in ROLE_RANK}
        return Principal(name=name, role=role, key_id=None, projects=projects)


def looks_like_jwt(token: str) -> bool:
    return token.count(".") == 2 and not token.startswith("ucip_")
