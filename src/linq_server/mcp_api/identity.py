"""OAuth resource-server validation for the library, independent of /v1 authentication."""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import jwt
from cryptography.fernet import Fernet

PERMISSION = "library.read"
METADATA = "/.well-known/oauth-protected-resource/mcp"


@dataclass(frozen=True, repr=False)
class Settings:
    origin: str
    issuer: str
    jwks_url: str
    clients: frozenset[str]
    dsn: str
    cipher: Fernet
    origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls):
        def required(key):
            value = os.environ["LINQ_MCP_" + key].strip()
            if not value:
                raise ValueError(key)
            return value

        def secure(url, origin=False):
            parts = urlsplit(url)
            if (
                parts.scheme != "https"
                or not parts.hostname
                or parts.username is not None
                or parts.query
                or parts.fragment
                or (origin and parts.path)
                or "*" in url
                or any(c.isspace() for c in url)
            ):
                raise ValueError("Invalid endpoint")
            return url

        clients = frozenset(c.strip() for c in required("CLIENT_IDS").split(",") if c.strip())
        origins = tuple(
            secure(o.strip(), True) for o in os.getenv("LINQ_MCP_ORIGINS", "").split(",") if o.strip()
        )
        dsn = required("DATABASE_URL")
        db = urlsplit(dsn)
        if (
            not clients
            or db.scheme not in ("postgres", "postgresql")
            or not db.hostname
            or not db.username
            or db.username.split(".")[0] != "linq_mcp_login"
            or db.query
        ):
            raise ValueError("Require allowed clients and a dedicated database login")
        return cls(
            secure(required("ORIGIN"), True),
            secure(required("ISSUER")),
            secure(required("JWKS_URL")),
            clients,
            dsn,
            Fernet(required("CURSOR_KEY").encode()),
            origins,
        )

    @property
    def resource(self):
        return self.origin + "/mcp"

    @property
    def challenge(self):
        return f'Bearer resource_metadata="{self.origin}{METADATA}", scope="{PERMISSION}"'


@dataclass(frozen=True)
class Principal:
    subject: UUID
    client: str
    grant: UUID


class Forbidden(Exception):
    pass


class Verifier:
    def __init__(self, settings: Settings, http: httpx.AsyncClient):
        self.settings = settings
        self.http = http
        self.keys = {}
        self.refresh_at = 0.0
        self.next_attempt = 0.0
        self.lock = asyncio.Lock()

    async def key(self, kid: str):
        async with self.lock:
            now = time.monotonic()
            if now >= self.refresh_at or kid not in self.keys:
                # Bound unknown-key traffic independently of the issuer's availability.
                if now >= self.next_attempt:
                    self.next_attempt = now + 15
                    response = await self.http.get(self.settings.jwks_url)
                    response.raise_for_status()
                    keys = jwt.PyJWKSet.from_json(response.content).keys
                    self.keys = {k.key_id: k for k in keys if k.public_key_use in ("sig", None)}
                    self.refresh_at = now + 300
                if now >= self.refresh_at:
                    raise RuntimeError("Issuer unavailable")
            if kid not in self.keys:
                raise jwt.InvalidTokenError()
            return self.keys[kid]

    async def verify(self, authorization: str) -> Principal:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token or len(token) > 8192:
            raise jwt.InvalidTokenError()
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if (
            not isinstance(kid, str)
            or not 1 <= len(kid) <= 128
            or header.get("alg") not in ("RS256", "ES256")
            or header.get("crit")
        ):
            raise jwt.InvalidTokenError()
        key = await self.key(kid)
        if key.algorithm_name != header["alg"]:
            raise jwt.InvalidTokenError()
        claims = jwt.decode(
            token,
            key.key,
            algorithms=[key.algorithm_name],
            issuer=self.settings.issuer,
            audience=self.settings.resource,
            options={
                "strict_aud": True,
                "require": ["sub", "exp", "iat", "client_id", "grant_id", "scope"],
            },
        )
        if (
            type(claims["exp"]) is not int
            or type(claims["iat"]) is not int
            or not 0 < claims["exp"] - claims["iat"] <= 600
        ):
            raise jwt.InvalidTokenError()
        if claims["client_id"] not in self.settings.clients or PERMISSION not in claims["scope"].split():
            raise Forbidden()
        return Principal(UUID(claims["sub"]), claims["client_id"], UUID(claims["grant_id"]))


class Cursors:
    def __init__(self, cipher: Fernet, principal: Principal, name: str, args):
        self.cipher = cipher
        self.binding = [
            str(principal.subject),
            principal.client,
            str(principal.grant),
            name,
            args.model_dump(mode="json", exclude={"cursor", "limit"}),
        ]

    def encode(self, anchor: str, position: list) -> str:
        payload = json.dumps(
            [1, self.binding, anchor, position], ensure_ascii=False, separators=(",", ":")
        )
        return self.cipher.encrypt(payload.encode()).decode()

    def decode(self, value: str):
        version, binding, anchor, position = json.loads(self.cipher.decrypt(value.encode(), ttl=900))
        if version != 1 or binding != self.binding:
            raise ValueError("Invalid cursor")
        return anchor, position
