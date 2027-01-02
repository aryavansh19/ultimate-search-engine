"""Standalone MCP service with no enrichment or staging imports."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import ssl
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import asyncpg
import httpx
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from mcp.server.auth.routes import build_metadata, create_auth_routes
from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import (
    RequestBodyLimitMiddleware,
    TransportSecuritySettings,
)
from pydantic import AnyHttpUrl
from starlette.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles

from ..mcp_api.identity import METADATA, PERMISSION, Settings
from ..mcp_api.server import Gateway, metadata, server
from .consent import COOKIE, allowed, connect, connect_callback, keyed
from .provider import CLIENTS, CODEX_ID, Provider, codex_callback

PROJECT = "btkfngukyxpqijlxrbhm"
log = logging.getLogger("linq.connector")


def configuration():
    conf = json.loads(os.environ["LINQ_CONNECTOR_CONFIG"])
    host = os.environ.get(
        "LINQ_CONNECTOR_HOST", os.environ.get("RENDER_EXTERNAL_HOSTNAME", "")
    )
    if host != "mcp.trylinq.tech" and not (
        host == os.environ.get("RENDER_EXTERNAL_HOSTNAME")
        and re.fullmatch(r"linq-mcp[-a-z0-9]*\.onrender\.com", host)
    ):
        raise ValueError("Unexpected connector domain")
    for key, role in (("reader", "linq_mcp_login"), ("writer", "linq_mcp_oauth")):
        db = urlsplit(conf[key])
        if (
            db.scheme != "postgresql"
            or db.path != "/postgres"
            or db.query
            or db.fragment
            or not db.password
            or db.port not in (5432, 6543)
            or not (
                (db.hostname == f"db.{PROJECT}.supabase.co" and db.username == role)
                or (
                    re.fullmatch(
                        r"aws-[0-9]+-ap-northeast-2\.pooler\.supabase\.com",
                        db.hostname or "",
                    )
                    and db.username == f"{role}.{PROJECT}"
                )
            )
        ):
            raise ValueError("Invalid Supabase role or project")
    if not conf["publishable"].startswith("sb_publishable_"):
        raise ValueError("A publishable key is required")
    return conf, "https://" + host


def create_app():
    return build(*configuration())


def build(conf, origin, auth_transport=None):
    testing = auth_transport is not None
    if testing and any(
        urlsplit(conf[key]).hostname != "127.0.0.1" for key in ("reader", "writer")
    ):
        raise ValueError("Fixture transport requires loopback-only databases")
    host = urlsplit(origin).netloc
    settings = Settings(
        origin,
        origin + "/",
        "",
        frozenset(CLIENTS),
        conf["reader"],
        Fernet(conf["key"]),
    )
    issuer = AnyHttpUrl(settings.issuer)
    provider = Provider(settings, None)

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            options = {
                "min_size": 1,
                "max_size": 8,
                "statement_cache_size": 0,
                "timeout": 6,
                "command_timeout": 3,
                "ssl": False if testing else ssl.create_default_context(),
            }
            read_pool = await stack.enter_async_context(
                asyncpg.create_pool(conf["reader"], **options)
            )
            provider.pool = app.state.writer = await stack.enter_async_context(
                asyncpg.create_pool(conf["writer"], **options)
            )
            app.state.origin = origin
            app.state.key = base64.urlsafe_b64decode(conf["key"])
            app.state.cleanup = 0
            app.state.auth = await stack.enter_async_context(
                httpx.AsyncClient(
                    base_url=f"https://{PROJECT}.supabase.co/auth/v1/",
                    headers={"apikey": conf["publishable"]},
                    timeout=8,
                    trust_env=False,
                    transport=auth_transport,
                    follow_redirects=False,
                )
            )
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
        lifespan=lifespan,
        docs_url=None,
        openapi_url=None,
        redoc_url=None,
        redirect_slashes=False,
    )
    registration = ClientRegistrationOptions(enabled=False, valid_scopes=[PERMISSION])
    revocation = RevocationOptions(enabled=True)
    oauth_meta = build_metadata(issuer, None, registration, revocation).model_dump(
        mode="json", exclude_none=True
    )
    oauth_meta.update(
        registration_endpoint=settings.issuer + "register",
        authorization_response_iss_parameter_supported=True,
        client_id_metadata_document_supported=True,
        token_endpoint_auth_methods_supported=["none"],
        revocation_endpoint_auth_methods_supported=["none"],
    )

    pinned_by_callback = {
        callback: (client_id, name)
        for client_id, (name, callback) in CLIENTS.items()
        if client_id != CODEX_ID
    }

    @app.post("/register")
    async def register_client(request: Request):
        # Allow-listed RFC 7591 registration: returns the pinned client_id for
        # verified callback URLs only, keeping client_id_metadata_document intact.
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            return Response(status_code=415)
        raw = await request.body()
        if len(raw) > 8192:
            return Response(status_code=413)
        try:
            body = json.loads(raw)
        except ValueError:
            return JSONResponse({"error": "invalid_client_metadata"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "invalid_client_metadata"}, status_code=400)
        redirects = body.get("redirect_uris")
        if (
            not isinstance(redirects, list)
            or not redirects
            or not all(isinstance(u, str) for u in redirects)
        ):
            return JSONResponse({"error": "invalid_redirect_uri"}, status_code=400)
        unique_redirects = set(redirects)
        if len(unique_redirects) != 1:
            return JSONResponse({"error": "invalid_redirect_uri"}, status_code=400)
        callback = next(iter(unique_redirects))
        pinned = pinned_by_callback.get(callback)
        if pinned is None:
            return JSONResponse({"error": "invalid_redirect_uri"}, status_code=400)
        auth_method = body.get("token_endpoint_auth_method", "none")
        if auth_method != "none":
            return JSONResponse({"error": "invalid_client_metadata"}, status_code=400)
        requested_scope = body.get("scope", PERMISSION)
        if requested_scope not in ("", PERMISSION):
            return JSONResponse({"error": "invalid_client_metadata"}, status_code=400)
        client_id, client_name = pinned
        return JSONResponse(
            {
                "client_id": client_id,
                "client_name": client_name,
                "redirect_uris": [callback],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "scope": PERMISSION,
            },
            status_code=201,
        )

    @app.get("/.well-known/oauth-authorization-server")
    async def discovery():
        return oauth_meta

    @app.get(METADATA)
    async def resource():
        return metadata(settings)

    @app.get("/mcp/.well-known/glama.json")
    async def glama_claim():
        token = os.environ.get("GLAMA_CLAIM_TOKEN", "").strip()
        if not token:
            return Response(status_code=404)
        return {
            "$schema": "https://glama.ai/mcp/schemas/connector.json",
            "claim": token,
        }

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health():
        await app.state.writer.fetchval("select enabled from linq_mcp.control")
        return {"ok": True}

    class Transport:
        async def __call__(self, scope, receive, send):
            await app.state.gateway(scope, receive, send)

    app.add_route("/mcp", Transport(), methods=["POST"])
    app.add_route("/connect", connect, methods=["GET", "POST"])
    app.add_route("/connect/callback", connect_callback, methods=["GET"])
    app.mount(
        "/connect/assets",
        StaticFiles(directory=Path(__file__).with_name("assets")),
        name="connect-assets",
    )
    for route in create_auth_routes(
        provider,
        issuer,
        client_registration_options=registration,
        revocation_options=revocation,
    ):
        if route.path in {"/authorize", "/token", "/revoke"}:
            app.router.routes.append(route)

    async def dispatch(request, call_next):
        path = request.url.path
        if path != "/health" and request.headers.getlist("host") != [host]:
            return Response(status_code=403)
        forwarded = request.headers.get("x-forwarded-for", "")
        forwarded_parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        client_ip = (
            forwarded_parts[-1]
            if forwarded_parts
            else (request.client.host if request.client else "unknown")
        )[:64]
        request.state.client_ip = client_ip
        if path == "/register" and request.method == "POST":
            from collections import deque
            now_mono = time.monotonic()
            reg_buckets = getattr(app.state, "register_buckets", None)
            if reg_buckets is None:
                reg_buckets = {}
                app.state.register_buckets = reg_buckets
            if len(reg_buckets) > 1024:
                stale_ips = [k for k, q in reg_buckets.items() if not q or now_mono - q[-1] >= 60]
                for k in stale_ips:
                    reg_buckets.pop(k, None)
                while len(reg_buckets) > 1024:
                    reg_buckets.pop(next(iter(reg_buckets)), None)
            reg_hits = reg_buckets.setdefault(client_ip, deque())
            while reg_hits and now_mono - reg_hits[0] >= 60:
                reg_hits.popleft()
            if len(reg_hits) >= 30:
                return Response(status_code=429, headers={"Retry-After": "60"})
            reg_hits.append(now_mono)
        if path in {"/authorize", "/connect", "/connect/callback", "/token", "/revoke"}:
            values = request.query_params
            if len(request.url.query) > 8192 or any(
                len(values.getlist(k)) > 1 for k in values
            ):
                return Response(status_code=400)
            if request.method == "POST":
                if (
                    request.headers.get("content-type", "").split(";")[0].strip().lower()
                    != "application/x-www-form-urlencoded"
                ):
                    return Response(status_code=415)
                body = await request.body()
                if len(body) > 8192:
                    return Response(status_code=413)
                params = parse_qs(
                    body.decode("utf-8", "replace"), keep_blank_values=True
                )
                if any(len(v) > 1 for v in params.values()):
                    return Response(status_code=400)
                values = {k: v[0] for k, v in params.items()}
            # Match the original input before the SDK normalizes URL components.
            if (
                values.get("client_id") == CODEX_ID
                and (
                    path == "/authorize"
                    or (path == "/token" and "redirect_uri" in values)
                )
                and not codex_callback(values.get("redirect_uri", ""))
            ):
                return JSONResponse({"error": "invalid_request"}, 400)
            if values.get("resource", settings.resource) != settings.resource:
                return JSONResponse({"error": "invalid_target"}, 400)
            if path == "/authorize" and values.get("code_challenge_method") != "S256":
                return JSONResponse({"error": "invalid_request"}, 400)
            if path in {"/token", "/revoke"}:
                if not await allowed(
                    app.state.writer, keyed(app.state, f"oauth_token:{client_ip}"), 60, 60
                ) or not await allowed(
                    app.state.writer, keyed(app.state, "oauth_token"), 600, 60
                ):
                    return Response(status_code=429, headers={"Retry-After": "60"})
            if path == "/authorize" or (
                path == "/connect" and request.method == "POST"
            ):
                if not await allowed(
                    app.state.writer, keyed(app.state, f"oauth:{client_ip}"), 60, 60
                ) or not await allowed(
                    app.state.writer, keyed(app.state, "oauth"), 600, 60
                ):
                    return Response(status_code=429, headers={"Retry-After": "60"})
                if app.state.cleanup <= time.monotonic():
                    app.state.cleanup = time.monotonic() + 60
                    for table, deadline in (
                        ("pending", "expires_at"),
                        ("codes", "expires_at"),
                        ("limits", "until_at"),
                    ):
                        await app.state.writer.execute(
                            f"delete from linq_mcp.{table} where {deadline}<now()"
                        )
                    await app.state.writer.execute("select linq_mcp.prune_grants()")

        response = await call_next(request)
        redirect = response.headers.get("location", "")
        if redirect.startswith(origin + "/connect?flow="):
            handle = parse_qs(urlsplit(redirect).query)["flow"][0]
            response.headers["location"] = origin + "/connect"
            response.set_cookie(
                COOKIE,
                handle,
                max_age=600,
                httponly=True,
                samesite="lax",
                secure=True,
                path="/",
            )
        elif redirect and (
            codex_callback(redirect.partition("?")[0])
            or any(
                redirect.partition("?")[0] == dest
                for key, (_, dest) in CLIENTS.items()
                if key != CODEX_ID
            )
        ):
            response.headers["location"] = (
                redirect
                + ("&" if "?" in redirect else "?")
                + urlencode({"iss": settings.issuer})
            )
        return response

    @app.middleware("http")
    async def boundary(request, call_next):
        try:
            async with asyncio.timeout(16):
                response = await dispatch(request, call_next)
        except Exception as exc:  # noqa: BLE001 - never log OAuth payloads or database exception details
            log.warning("Connector unavailable category=%s", type(exc).__name__)
            response = JSONResponse({"error": "temporarily_unavailable"}, 503)
        response.headers["cache-control"] = "private, no-store"
        connect_page = request.url.path in {"/connect", "/connect/callback"} and (
            response.headers.get("content-type", "").lower().startswith("text/html")
        )
        # Browsers submit forms with Origin: null under no-referrer.
        response.headers["referrer-policy"] = (
            "same-origin"
            if connect_page
            else "no-referrer"
        )
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["content-security-policy"] = (
            "default-src 'none'; style-src 'self'; img-src 'self'; font-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'"
            if connect_page
            else "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    return RequestBodyLimitMiddleware(app, 65536)
