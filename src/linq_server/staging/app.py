"""Isolated one-worker pilot. Never import the enrichment service or its environment."""

from __future__ import annotations

import os
import re
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID

import asyncpg
import httpx
from cryptography.fernet import Fernet
from fastapi import FastAPI
from mcp.server.auth.routes import build_metadata, create_auth_routes
from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    RequestBodyLimitMiddleware,
    TransportSecuritySettings,
)
from pydantic import AnyHttpUrl
from starlette.responses import JSONResponse, Response

from ..mcp_api.identity import METADATA, PERMISSION, Settings
from ..mcp_api.server import Gateway, metadata, server
from .connect import COOKIE, connect
from .provider import CALLBACKS, Provider

PILOT_ORIGIN = "https://mcp.trylinq.tech"


def configuration():
    origin = os.environ["STAGE_ORIGIN"]
    reader, writer = os.environ["STAGE_READER"], os.environ["STAGE_WRITER"]
    local = os.environ["STAGE_MODE"] == "loopback"
    if local:
        if origin not in {"http://127.0.0.1:55492", PILOT_ORIGIN} and not re.fullmatch(
            r"https://[a-z0-9-]+\.trycloudflare\.com", origin
        ):
            raise ValueError("Unexpected test origin")
        if os.environ["STAGE_TESTER"] != "linq-tester@example.com":
            raise ValueError("Only synthetic email is allowed in the local lab")
        auth_url, headers = "http://127.0.0.1:55491/", {}
    else:
        ref = os.environ["STAGE_SUPABASE_REF"]
        if (
            os.environ["STAGE_MODE"] != "isolated"
            or not re.fullmatch(r"[a-z]{20}", ref)
            or ref in {"btkfngukyxpqijlxrbhm", "etugntohjegqbfxmcfzy"}
            or not re.fullmatch(r"https://linq-mcp-staging[-a-z0-9]*\.onrender\.com", origin)
        ):
            raise ValueError("Expected a separate staging service and database")
        auth_url = f"https://{ref}.supabase.co/auth/v1/"
        headers = {"apikey": os.environ["STAGE_PUBLISHABLE_KEY"]}
        if not headers["apikey"].startswith("sb_publishable_"):
            raise ValueError("Expected a Supabase publishable key")
    for dsn, role in [(reader, "linq_mcp_login"), (writer, "linq_stage_writer")]:
        db = urlsplit(dsn)
        if (
            db.scheme != "postgresql"
            or db.path != "/postgres"
            or db.query
            or db.fragment
            or not db.password
        ):
            raise ValueError("Invalid staging database URI")
        if local:
            allowed = db.hostname == "127.0.0.1" and db.port == 55489 and db.username == role
        else:
            allowed = (db.hostname == f"db.{ref}.supabase.co" and db.username == role) or (
                (db.hostname or "").endswith(".pooler.supabase.com") and db.username == f"{role}.{ref}"
            )
        if not allowed:
            raise ValueError("Staging login and project must match")
    settings = Settings(
        origin, origin + "/", "", frozenset(CALLBACKS), reader, Fernet(Fernet.generate_key())
    )
    return settings, writer, auth_url, headers, local


def create_app():
    settings, writer, auth_url, api_headers, local = configuration()
    host = urlsplit(settings.origin).netloc
    subject = UUID(os.environ["STAGE_SUBJECT"])
    issuer = AnyHttpUrl(settings.issuer)
    provider = Provider(settings, None, subject)

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            options = {
                "min_size": 1,
                "max_size": 3,
                "statement_cache_size": 0,
                "timeout": 5,
                "ssl": False if local else ssl.create_default_context(),
            }
            read_pool = await stack.enter_async_context(asyncpg.create_pool(settings.dsn, **options))
            provider.writer = await stack.enter_async_context(asyncpg.create_pool(writer, **options))
            app.state.email = os.environ["STAGE_TESTER"].strip().lower()
            # A named public tunnel still uses the synthetic loopback mailbox.
            app.state.cooldown = 2 if settings.origin == "http://127.0.0.1:55492" else 60
            app.state.auth = await stack.enter_async_context(
                httpx.AsyncClient(base_url=auth_url, headers=api_headers, timeout=8, trust_env=False)
            )
            app.state.provider = provider
            manager = StreamableHTTPSessionManager(
                app=server(settings, read_pool),
                stateless=True,
                json_response=True,
                max_request_body_size=65536,
                security_settings=TransportSecuritySettings(
                    allowed_hosts=[host], allowed_origins=[settings.origin]
                ),
            )
            await stack.enter_async_context(manager.run())
            app.state.gateway = Gateway(settings, provider, manager)
            yield

    app = FastAPI(
        lifespan=lifespan, docs_url=None, openapi_url=None, redoc_url=None, redirect_slashes=False
    )
    registration = ClientRegistrationOptions(enabled=False, valid_scopes=[PERMISSION])
    revocation = RevocationOptions(enabled=True)
    oauth_meta = build_metadata(issuer, None, registration, revocation).model_dump(
        mode="json", exclude_none=True
    )
    oauth_meta.update(
        authorization_response_iss_parameter_supported=True,
        token_endpoint_auth_methods_supported=["none"],
        revocation_endpoint_auth_methods_supported=["none"],
    )

    @app.get("/.well-known/oauth-authorization-server")
    async def discovery():
        return oauth_meta

    @app.get(METADATA)
    async def resource():
        return metadata(settings)

    @app.get("/health")
    async def health():
        return {"ok": True, "environment": "staging"}

    class Transport:
        async def __call__(self, scope, receive, send):
            await app.state.gateway(scope, receive, send)

    app.add_route("/mcp", Transport(), methods=["POST"])
    app.add_route("/connect", connect, methods=["GET", "POST"])
    for route in create_auth_routes(
        provider, issuer, client_registration_options=registration, revocation_options=revocation
    ):
        if route.path in {"/authorize", "/token", "/revoke"}:
            app.router.routes.append(route)

    @app.middleware("http")
    async def boundary(request, call_next):
        if request.headers.getlist("host") != [host] and request.url.path != "/health":
            return Response(status_code=403)
        if request.url.path in {"/token", "/revoke"}:
            body = await request.body()
            if len(body) > 8192:
                return Response(status_code=413)
            params = parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True)
            if "resource" in params and params["resource"] != [settings.resource]:
                return JSONResponse({"error": "invalid_target"}, status_code=400)
        response = await call_next(request)
        redirect = response.headers.get("location", "")
        if redirect.startswith(settings.origin + "/connect?flow="):
            handle = parse_qs(urlsplit(redirect).query)["flow"][0]
            response.headers["location"] = settings.origin + "/connect"
            response.set_cookie(
                COOKIE,
                handle,
                max_age=600,
                httponly=True,
                samesite="lax",
                secure=settings.origin.startswith("https:"),
                path="/connect",
            )
        elif redirect and redirect.split("?", 1)[0] in [dest for _, dest in CALLBACKS.values()]:
            response.headers["location"] = (
                redirect + ("&" if "?" in redirect else "?") + urlencode({"iss": settings.issuer})
            )
        response.headers["cache-control"] = "no-store"
        response.headers["referrer-policy"] = "no-referrer"
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["content-security-policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    return RequestBodyLimitMiddleware(app, 65536)
