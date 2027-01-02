"""A single-issuer OAuth provider. Only hashes of access, refresh and code handles are stored."""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from uuid import uuid4

import asyncpg
import jwt
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizeError,
    RefreshToken,
    TokenError,
)
from mcp.shared.auth import (
    InvalidRedirectUriError,
    OAuthClientInformationFull,
    OAuthToken,
)

from ..mcp_api.identity import PERMISSION, Principal

# Pin the OpenAI and Glama metadata documents and registered callbacks. No
# client-supplied URL is fetched. Only the port can vary within a Codex callback.
CODEX_ID = "https://chatgpt.com/oauth/codex/client.json"
CODEX_REDIRECTS = ("http://127.0.0.1/callback", "http://localhost/callback")
GLAMA_ID = "https://glama.ai/mcp/inspector/oauth/client-metadata.json"
GLAMA_APP_ID = "https://glama.ai/api/app/mcp/oauth/client-metadata.json"
CLAUDE_ID = "https://claude.ai/oauth/mcp-oauth-client-metadata"
CLIENTS = {
    CODEX_ID: ("Codex", CODEX_REDIRECTS[0]),
    GLAMA_ID: (
        "Glama MCP Inspector",
        "https://glama.ai/mcp/inspector/oauth/callback",
    ),
    GLAMA_APP_ID: (
        "Glama",
        "https://glama.ai/api/app/mcp/oauth/callback",
    ),
    "linq-chatgpt": (
        "ChatGPT",
        "https://chatgpt.com/connector_platform_oauth_redirect",
    ),
    CLAUDE_ID: ("Claude", "https://claude.ai/api/mcp/auth_callback"),
    "linq-claude": ("Claude", "https://claude.ai/api/mcp/auth_callback"),
}


def codex_callback(uri: str) -> bool:
    match = re.fullmatch(
        r"http://(127\.0\.0\.1|localhost):([1-9][0-9]{0,4})/callback", uri
    )
    return bool(match and int(match[2]) <= 65535)


class CodexClient(OAuthClientInformationFull):
    def validate_redirect_uri(self, redirect_uri):
        if not codex_callback(str(redirect_uri)):
            raise InvalidRedirectUriError("Expected a Codex loopback callback")
        return redirect_uri


def callback_for(row) -> str:
    if row["client_id"] != CODEX_ID:
        return CLIENTS[row["client_id"]][1]
    uri = row["redirect_uri"]
    if not uri or not codex_callback(uri):
        raise ValueError("Missing or invalid Codex callback")
    return uri


def digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def pair():
    return secrets.token_urlsafe(48), secrets.token_urlsafe(48)


def credentials(access, refresh, remaining=600):
    return OAuthToken(
        access_token=access,
        refresh_token=refresh,
        scope=PERMISSION,
        expires_in=min(600, max(1, int(remaining))),
        token_type="Bearer",
    )


class Provider:
    def __init__(self, settings, pool):
        self.settings = settings
        self.pool = pool

    async def get_client(self, client_id):
        if client_id not in CLIENTS:
            return None
        name, callback = CLIENTS[client_id]
        native = client_id == CODEX_ID
        model = CodexClient if native else OAuthClientInformationFull
        return model(
            client_id=client_id,
            client_name=name,
            redirect_uris=list(CODEX_REDIRECTS) if native else [callback],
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
            or (
                not codex_callback(str(params.redirect_uri))
                if client.client_id == CODEX_ID
                else str(params.redirect_uri) != CLIENTS[client.client_id][1]
            )
            or not params.state
            or len(params.state) > 1024
            or len(params.code_challenge) != 43
        ):
            raise AuthorizeError(error="invalid_request")
        handle = secrets.token_urlsafe(32)
        await self.pool.execute(
            """insert into linq_mcp.pending(handle, client_id, state, challenge, redirect_uri)
               values($1,$2,$3,$4,$5)""",
            digest(handle),
            client.client_id,
            params.state,
            params.code_challenge,
            str(params.redirect_uri) if client.client_id == CODEX_ID else None,
        )
        return self.settings.origin + "/connect?flow=" + handle

    async def load_authorization_code(self, client, authorization_code):
        row = await self.pool.fetchrow(
            """select * from linq_mcp.codes where code_hash=$1 and client_id=$2 and expires_at>now()""",
            digest(authorization_code),
            client.client_id,
        )
        if not row:
            return None
        return AuthorizationCode(
            code=authorization_code,
            client_id=row["client_id"],
            subject=str(row["user_id"]),
            scopes=[PERMISSION],
            resource=self.settings.resource,
            code_challenge=row["challenge"],
            expires_at=row["expires_at"].timestamp(),
            redirect_uri=callback_for(row),
            redirect_uri_provided_explicitly=True,
        )

    async def exchange_authorization_code(self, client, authorization_code):
        access, refresh = pair()
        async with self.pool.acquire() as db, db.transaction():
            code = await db.fetchrow(
                """delete from linq_mcp.codes
                   where code_hash=$1 and client_id=$2 and expires_at>now() returning user_id,consent_version""",
                digest(authorization_code.code),
                client.client_id,
            )
            if not code:
                raise TokenError(error="invalid_grant")
            if not await db.fetchval("select linq_mcp.can_use_mcp($1)", code["user_id"]):
                raise TokenError(
                    error="invalid_grant",
                    error_description="LinQ Premium required",
                )
            if not await db.fetchval(
                "select linq_mcp.bind_personal($1)", code["user_id"]
            ):
                raise TokenError(error="invalid_grant")
            # Multiple installations can share a public client ID. Only the
            # exchanging connection owns this token pair and its refresh chain.
            await db.execute(
                """insert into linq_mcp.grants(
                       grant_id,user_id,client_id,access_hash,refresh_hash,consent_version)
                   values($1,$2,$3,$4,$5,$6)""",
                uuid4(),
                code["user_id"],
                client.client_id,
                digest(access),
                digest(refresh),
                code["consent_version"],
            )
        return credentials(access, refresh)

    async def lookup(self, token, refresh=False):
        if len(token) != 64 or not token.isascii():
            return None
        # Both alternatives are fixed SQL, never an identifier supplied by a client.
        condition = (
            "refresh_hash=$1" if refresh else "access_hash=$1 and access_expiry>now()"
        )
        return await self.pool.fetchrow(
            """select client_id,user_id,grant_id,expires_at,access_expiry
               from linq_mcp.grants where revoked_at is null and expires_at>now()
               and consent_version in ('library-v1','private-v2') and permission='library.read' and """
            + condition
            + " and (select enabled from linq_mcp.control)",
            digest(token),
        )

    async def load_refresh_token(self, client, refresh_token):
        row = await self.lookup(refresh_token, True)
        if row and row["client_id"] == client.client_id:
            return RefreshToken(
                token=refresh_token,
                client_id=row["client_id"],
                subject=str(row["user_id"]),
                expires_at=int(row["expires_at"].timestamp()),
                scopes=[PERMISSION],
            )
        return None

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        if scopes != [PERMISSION]:
            raise TokenError(error="invalid_scope")
        access, refresh = pair()
        # Compare and rotate in one statement so concurrent refreshes cannot fork a session.
        deadline = await self.pool.fetchval(
            """update linq_mcp.grants set access_hash=$1,refresh_hash=$2,
                   access_expiry=least(expires_at,now()+interval '10 minutes')
               where refresh_hash=$3 and client_id=$4 and revoked_at is null and expires_at>now()
                 and permission='library.read' and consent_version in ('library-v1','private-v2')
                 and (select enabled from linq_mcp.control)
                 and linq_mcp.can_use_mcp(user_id) returning expires_at""",
            digest(access),
            digest(refresh),
            digest(refresh_token.token),
            client.client_id,
        )
        if not deadline:
            raise TokenError(error="invalid_grant")
        return credentials(access, refresh, deadline.timestamp() - time.time())

    async def load_access_token(self, token):
        row = await self.lookup(token)
        if row:
            return AccessToken(
                token=token,
                client_id=row["client_id"],
                subject=str(row["user_id"]),
                expires_at=int(row["access_expiry"].timestamp()),
                scopes=[PERMISSION],
                resource=self.settings.resource,
            )
        return None

    async def verify(self, authorization):
        kind, _, token = authorization.partition(" ")
        try:
            row = await self.lookup(token) if kind.lower() == "bearer" else None
        except (asyncpg.PostgresError, OSError) as exc:
            raise RuntimeError("Verification temporarily unavailable") from exc
        if not row or row["client_id"] not in CLIENTS:
            raise jwt.InvalidTokenError()
        return Principal(row["user_id"], row["client_id"], row["grant_id"])

    async def revoke_token(self, token):
        await self.pool.execute(
            """update linq_mcp.grants set revoked_at=now()
               where client_id=$1 and revoked_at is null and (access_hash=$2 or refresh_hash=$2)""",
            token.client_id,
            digest(token.token),
        )
