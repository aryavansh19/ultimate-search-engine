"""A single-worker OAuth provider for the isolated LinQ staging service only."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from uuid import UUID, uuid4

import jwt
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    RefreshToken,
    TokenError,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from ..mcp_api.identity import PERMISSION, Principal

CALLBACKS = {
    "linq-stage-chatgpt": ("ChatGPT", "https://chatgpt.com/connector_platform_oauth_redirect"),
    "linq-stage-claude": ("Claude", "https://claude.ai/api/mcp/auth_callback"),
}


@dataclass
class Flow:
    client_id: str
    params: AuthorizationParams
    deadline: float
    csrf: str
    sent: bool = False
    attempts: int = 0


@dataclass
class Connection:
    principal: Principal
    access: AccessToken
    refresh: RefreshToken


class Provider:
    """The SDK validates clients, redirects and PKCE. Restarts invalidate all opaque handles."""

    def __init__(self, settings, writer, subject: UUID):
        self.settings = settings
        self.writer = writer
        self.subject = subject
        self.flows: dict[str, Flow] = {}
        self.codes: dict[str, AuthorizationCode] = {}
        self.connections: dict[str, Connection] = {}
        self.last_send = 0.0

    async def get_client(self, client_id):
        if client_id not in CALLBACKS:
            return None
        name, callback = CALLBACKS[client_id]
        return OAuthClientInformationFull(
            client_id=client_id,
            client_name=name,
            redirect_uris=[callback],
            token_endpoint_auth_method="none",
            scope=PERMISSION,
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
        )

    async def authorize(self, client, params):
        if (
            params.resource not in (None, self.settings.resource)
            or (params.scopes and params.scopes != [PERMISSION])
            or not params.redirect_uri_provided_explicitly
            or str(params.redirect_uri) != CALLBACKS[client.client_id][1]
            or not params.state
            or len(params.state) > 2048
            or len(params.code_challenge) != 43
        ):
            raise AuthorizeError(error="invalid_request")
        now = time.time()
        self.flows = {key: f for key, f in self.flows.items() if f.deadline > now}
        if len(self.flows) >= 256:
            raise AuthorizeError(error="temporarily_unavailable")
        handle = secrets.token_urlsafe(32)
        self.flows[handle] = Flow(client.client_id, params, now + 600, secrets.token_urlsafe(32))
        return f"{self.settings.origin}/connect?flow={handle}"

    def approve(self, flow):
        now = time.time()
        self.codes = {key: c for key, c in self.codes.items() if c.expires_at > now}
        code = secrets.token_urlsafe(32)
        self.codes[code] = AuthorizationCode(
            code=code,
            scopes=[PERMISSION],
            expires_at=now + 90,
            client_id=flow.client_id,
            code_challenge=flow.params.code_challenge,
            redirect_uri=flow.params.redirect_uri,
            redirect_uri_provided_explicitly=True,
            resource=self.settings.resource,
            subject=str(self.subject),
        )
        return code

    async def load_authorization_code(self, client, authorization_code):
        return self.codes.get(authorization_code)

    async def exchange_authorization_code(self, client, authorization_code):
        current = self.codes.pop(authorization_code.code, None)
        if not current or current.expires_at <= time.time() or current.client_id != client.client_id:
            raise TokenError(error="invalid_grant")
        principal = Principal(self.subject, client.client_id, uuid4())
        async with self.writer.acquire() as conn, conn.transaction():
            await conn.execute(
                """update linq_mcp.grants set revoked_at=now()
                   where user_id=$1 and client_id=$2 and revoked_at is null""",
                self.subject,
                client.client_id,
            )
            await conn.execute(
                """insert into linq_mcp.grants(grant_id,user_id,client_id,permission,consent_version)
                   values($1,$2,$3,$4,'stage-1')""",
                principal.grant,
                self.subject,
                client.client_id,
                PERMISSION,
            )
        return self.issue(principal, int(time.time()) + 86400)

    def issue(self, principal, deadline):
        now = int(time.time())
        fields = {
            "client_id": principal.client,
            "scopes": [PERMISSION],
            "subject": str(principal.subject),
            "resource": self.settings.resource,
        }
        access = AccessToken(
            token=secrets.token_urlsafe(48), expires_at=min(now + 600, deadline), **fields
        )
        refresh = RefreshToken(token=secrets.token_urlsafe(48), expires_at=deadline, **fields)
        self.connections[principal.client] = Connection(principal, access, refresh)
        return OAuthToken(
            access_token=access.token,
            refresh_token=refresh.token,
            expires_in=access.expires_at - now,
            scope=PERMISSION,
            token_type="Bearer",
        )

    async def load_refresh_token(self, client, refresh_token):
        item = self.connections.get(client.client_id)
        if item and secrets.compare_digest(item.refresh.token, refresh_token):
            return item.refresh
        return None

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        item = self.connections.get(client.client_id)
        if (
            not item
            or scopes != [PERMISSION]
            or item.refresh is not refresh_token
            or item.refresh.expires_at <= time.time()
        ):
            raise TokenError(error="invalid_grant")
        active = await self.writer.fetchval(
            "select exists(select from linq_mcp.grants where grant_id=$1 and revoked_at is null)",
            item.principal.grant,
        )
        if not active or self.connections.get(client.client_id) is not item:
            raise TokenError(error="invalid_grant")
        return self.issue(item.principal, item.refresh.expires_at)

    async def load_access_token(self, token):
        for item in self.connections.values():
            if secrets.compare_digest(token, item.access.token) and item.access.expires_at > time.time():
                return item.access
        return None

    async def verify(self, authorization):
        kind, _, token = authorization.partition(" ")
        if kind.lower() == "bearer" and token.isascii() and len(token) == 64:
            access = await self.load_access_token(token)
            if access is not None:
                return self.connections[access.client_id].principal
        raise jwt.InvalidTokenError()

    async def revoke_token(self, token):
        item = self.connections.get(token.client_id)
        if item and token in (item.access, item.refresh):
            self.connections.pop(token.client_id)
            await self.writer.execute(
                "update linq_mcp.grants set revoked_at=now() where grant_id=$1",
                item.principal.grant,
            )
