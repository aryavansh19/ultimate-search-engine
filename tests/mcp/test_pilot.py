"""Exercise real ASGI, SDK, asymmetric JWT verification and disposable Postgres."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import UUID

import asyncpg
import httpx
import jwt
import pgserver
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from linq_server.auth import Caller
from linq_server.mcp_api import server
from linq_server.mcp_api.identity import METADATA, Principal, Settings
from linq_server.models import AnalyzeResponse, EmbedResponse

ROOT = Path(__file__).resolve().parents[2]


def uid(n):
    return str(UUID(int=n))


ALICE, BOB, GRANT_A, GRANT_B, SPACE_A, SPACE_B, SHARED, GROUP, FOREIGN = map(uid, range(1, 10))
FIRST, SECOND, THIRD, OTHER, TRASHED, TEAM = map(uid, range(11, 17))
ORIGIN = "https://linq.test"
ISSUER = "https://issuer.test"


async def setup_database(dsn):
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute("""
            create schema auth;
            create table auth.users(id uuid primary key);
            create table public.spaces(id uuid primary key, created_by uuid);
            create table public.space_members(space_id uuid, user_id uuid, role text);
            create table public.collections(id uuid primary key, name text, user_id uuid,
                space_id uuid, content_ids text, created_at timestamptz default now());
            create table public.bookmarks(id uuid primary key, user_id uuid, space_id uuid,
                created_by uuid, title text, url text, starred boolean, is_trashed boolean,
                collection_ids text, created_at timestamp default '2026-01-01 12:00:00');
        """)
        await conn.execute((ROOT / "deploy/mcp/001_private_library.sql").read_text())
        await conn.execute(f"""
            alter role linq_mcp_login login;
            insert into auth.users values ('{ALICE}'), ('{BOB}');
            insert into spaces values ('{SPACE_A}','{ALICE}'), ('{SPACE_B}','{BOB}'), ('{SHARED}','{ALICE}');
            insert into space_members values ('{SPACE_A}','{ALICE}','owner'), ('{SPACE_B}','{BOB}','owner'),
                ('{SHARED}','{ALICE}','owner'), ('{SHARED}','{BOB}','member');
            insert into linq_mcp.personal_spaces values ('{ALICE}','{SPACE_A}'), ('{BOB}','{SPACE_B}');
            insert into linq_mcp.grants(grant_id,user_id,client_id,permission,consent_version) values
                ('{GRANT_A}','{ALICE}','chat','library.read','v1'), ('{GRANT_B}','{BOB}','chat','library.read','v1');
            insert into collections values
                ('{GROUP}','Design','{ALICE}','{SPACE_A}','{FIRST},{TRASHED},{OTHER},{TEAM}'),
                ('{FOREIGN}','Foreign','{BOB}','{SPACE_B}','{OTHER}');
            insert into bookmarks values
                ('{FIRST}','{ALICE}','{SPACE_A}','{ALICE}','Useful design','https://example.org/article?utm=x',true,false,'{GROUP}'),
                ('{SECOND}','{ALICE}','{SPACE_A}','{ALICE}','More design','https://example.org/a?token=private',false,false,'{GROUP}'),
                ('{THIRD}','{ALICE}','{SPACE_A}','{ALICE}','Outside','https://example.net/path',false,false,''),
                ('{OTHER}','{BOB}','{SPACE_B}','{BOB}','Other design','https://bob.test',true,false,'{GROUP},{FOREIGN}'),
                ('{TRASHED}','{ALICE}','{SPACE_A}','{ALICE}','Trash','https://t.test',true,true,'{GROUP}'),
                ('{TEAM}','{ALICE}','{SHARED}','{ALICE}','Shared','https://s.test',true,false,'{GROUP}');
            update linq_mcp.control set enabled = true;
        """)
    finally:
        await conn.close()


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # No connection string from the environment is used, even on a developer machine.
        cls.data = tempfile.TemporaryDirectory(prefix="linq-mcp-")
        cls.addClassCleanup(cls.data.cleanup)
        cls.pg = pgserver.get_server(Path(cls.data.name) / "cluster")
        cls.addClassCleanup(cls.pg.cleanup)
        cls.dsn = cls.pg.get_uri()
        db = urlsplit(cls.dsn)
        assert db.hostname in {"127.0.0.1", "localhost"}
        asyncio.run(setup_database(cls.dsn))
        cls.reader = f"postgresql://linq_mcp_login@{db.hostname}:{db.port}/postgres"
        cls.settings = Settings(
            ORIGIN,
            ISSUER,
            ISSUER + "/keys",
            frozenset({"chat"}),
            cls.reader,
            Fernet(Fernet.generate_key()),
        )
        cls.private = ec.generate_private_key(ec.SECP256R1())
        jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(cls.private.public_key()))
        cls.jwks = {"keys": [dict(jwk, alg="ES256", kid="test", use="sig")]}

    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "linq_server.pilot_test_app", ROOT / "src/linq_server/main.py"
        )
        main = importlib.util.module_from_spec(spec)
        with (
            patch.dict(os.environ, LINQ_MCP_ENABLED="1"),
            patch.object(Settings, "from_env", return_value=self.settings),
        ):
            spec.loader.exec_module(main)
        self.app = main.app
        self.service = self.enterContext(patch.object(main, "AnalysisService")).return_value
        self.service.capabilities.return_value = {}
        self.enterContext(patch.object(main, "configure_logging"))
        policy = self.enterContext(patch.object(main, "policy"))
        policy.identify.return_value = Caller(user_id=None, kind="shared")
        policy.describe.return_value = {}
        original = asyncpg.create_pool

        def single_pool(dsn, **kwargs):
            self.assertEqual(dsn, self.reader)
            return original(dsn, **dict(kwargs, ssl=False, max_size=1, timeout=2))

        self.enterContext(patch.object(server.asyncpg, "create_pool", single_pool))
        self.enterContext(
            patch.object(
                httpx.AsyncClient,
                "get",
                return_value=httpx.Response(
                    200, json=self.jwks, request=httpx.Request("GET", ISSUER + "/keys")
                ),
            )
        )
        self.client = self.enterContext(TestClient(self.app, base_url=ORIGIN))
        self.headers = {
            "Authorization": "Bearer " + self.token(),
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-11-25",
        }

    def token(self, **kwargs):
        claims = {
            "iss": ISSUER,
            "aud": ORIGIN + "/mcp",
            "sub": ALICE,
            "grant_id": GRANT_A,
            "iat": int(time.time()),
            "exp": int(time.time()) + 300,
            "client_id": "chat",
            "scope": "library.read",
        }
        return jwt.encode(
            dict(claims, **kwargs), self.private, algorithm="ES256", headers={"kid": "test"}
        )

    def rpc(self, method, params, token=None, modern=False):
        headers = self.headers.copy()
        if token:
            headers["Authorization"] = "Bearer " + token
        if modern:
            version = "2026-07-28"
            headers.update({"MCP-Protocol-Version": version, "Mcp-Method": method})
            if method == "tools/call":
                headers["Mcp-Name"] = params["name"]
            params["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        response = self.client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": method,
                "params": params,
            },
        )
        self.assertEqual(response.status_code, 200, response.text[:500])
        self.assertIn("no-store", response.headers["cache-control"])
        self.assertIn("result", response.json(), response.text[:500])
        return response.json()["result"]

    def call(self, name, token=None, modern=False, **args):
        result = self.rpc("tools/call", {"name": name, "arguments": args}, token, modern)
        if result.get("isError"):
            return result["content"][0]["text"]
        return result["structuredContent"]

    def test_discovery(self):
        self.assertEqual(self.client.get(METADATA).json()["resource"], ORIGIN + "/mcp")
        self.assertEqual(self.client.post("/MCP").status_code, 404)
        self.assertEqual(self.client.get("/mcp").status_code, 405)
        init = self.rpc(
            "initialize",
            {
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
                "protocolVersion": "2025-11-25",
            },
        )
        self.assertEqual(set(init["capabilities"]), {"tools"})
        for modern in (False, True):
            tools = self.rpc("tools/list", {}, modern=modern)["tools"]
            self.assertEqual(
                [t["name"] for t in tools],
                [
                    "search_bookmarks",
                    "get_bookmark",
                    "list_bookmarks",
                    "list_collections",
                    "get_collection",
                ],
            )
            for tool in tools:
                self.assertTrue(tool["annotations"]["readOnlyHint"])
                self.assertFalse(tool["inputSchema"]["additionalProperties"])
                self.assertIn("outputSchema", tool)

    def test_authentication(self):
        for token in [
            "shared",
            self.token(iss="other"),
            self.token(exp=1),
            self.token(aud="authenticated"),
            self.token(aud=ORIGIN + "/MCP"),
        ]:
            response = self.client.post("/mcp", headers={"Authorization": "Bearer " + token})
            self.assertEqual(response.status_code, 401)
            self.assertIn(METADATA, response.headers["www-authenticate"])
        for token in [self.token(scope="write"), self.token(client_id="unknown")]:
            self.assertEqual(
                self.client.post("/mcp", headers={"Authorization": "Bearer " + token}).status_code, 403
            )
        self.assertEqual(
            self.client.post("/mcp", headers={"Origin": "https://other.test"}).status_code, 403
        )
        self.assertEqual(self.client.post("/mcp", headers={"x-access-token": "shared"}).status_code, 401)

    def test_all_five_tools(self):
        result = self.call("search_bookmarks", query="design", starred=True, domain="example.org")
        self.assertIsInstance(result, dict, result)
        self.assertEqual([b["id"] for b in result["items"]], [FIRST])
        self.assertEqual(result["items"][0]["url"], "https://example.org/article")
        self.assertEqual(self.call("get_bookmark", bookmark_id=FIRST)["collections"][0]["id"], GROUP)
        self.assertIsNone(self.call("get_bookmark", bookmark_id=SECOND)["url"])
        self.assertEqual(self.call("list_collections", name_prefix="des")["items"][0]["id"], GROUP)
        page = self.call("get_collection", collection_id=GROUP)
        self.assertEqual([b["id"] for b in page["items"]], [FIRST])
        self.assertEqual(self.call("list_bookmarks", collection_id=GROUP)["items"], page["items"])
        self.assertEqual(
            self.call("search_bookmarks", query="example.net", modern=True)["items"][0]["id"], THIRD
        )

    def test_scope_and_pool_reuse(self):
        bob = self.token(sub=BOB, grant_id=GRANT_B)
        for value in [OTHER, TRASHED, TEAM, uid(900)]:
            self.assertEqual(self.call("get_bookmark", bookmark_id=value), "not_found")
        self.assertEqual(self.call("get_collection", collection_id=FOREIGN), "not_found")
        self.assertEqual(self.call("list_bookmarks", collection_id=FOREIGN), "not_found")
        self.assertEqual(self.call("list_bookmarks", token=self.token(sub=BOB)), "access_denied")
        self.assertEqual(self.call("list_bookmarks", token=bob)["items"][0]["id"], OTHER)
        self.assertEqual(len(self.call("list_bookmarks")["items"]), 3)

    def test_cursor(self):
        result = self.call("list_bookmarks", limit=1)
        self.assertIsInstance(result, dict, result)
        self.assertEqual(result["items"][0]["id"], THIRD)
        cursor = result["next_cursor"]
        self.assertEqual(self.call("list_bookmarks", cursor=cursor)["items"][0]["id"], SECOND)
        self.assertEqual(self.call("list_bookmarks", cursor=cursor, starred=True), "invalid_cursor")
        self.assertEqual(self.call("list_bookmarks", cursor="x" + cursor), "invalid_cursor")
        bob = self.token(sub=BOB, grant_id=GRANT_B)
        self.assertEqual(self.call("list_bookmarks", token=bob, cursor=cursor), "invalid_cursor")

    def test_invalid_input(self):
        for args in [{"user_id": BOB}, {"limit": 26}, {"limit": True}, {"saved_before": "2026-01-01"}]:
            self.assertEqual(self.call("list_bookmarks", **args), "invalid_arguments")
        self.assertEqual(self.call("search_bookmarks", query="  "), "invalid_arguments")

    def test_existing_routes_during_mcp(self):
        started, release = threading.Event(), threading.Event()

        def slow_analysis(*args, **kwargs):
            started.set()
            release.wait(5)
            return AnalyzeResponse(url="https://example.org", url_hash="synthetic", summary="Existing")

        self.service.analyze.side_effect = slow_analysis
        self.service.embed.return_value = (EmbedResponse(model="fake", dim=1, vectors=[[0.5]]), 0)
        with ThreadPoolExecutor(max_workers=1) as executor:
            analysis = executor.submit(
                self.client.post, "/v1/analyze", json={"url": "https://example.org"}
            )
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(len(self.call("list_bookmarks")["items"]), 3)
                self.assertFalse(analysis.done())
                with patch.object(server, "bind", side_effect=TimeoutError):
                    self.assertEqual(self.call("list_bookmarks"), "temporarily_unavailable")
                    self.assertTrue(self.client.get("/health").json()["ok"])
                    embedded = self.client.post("/v1/embed", json={"texts": ["sample"]})
                    self.assertEqual(embedded.json()["vectors"], [[0.5]])
            finally:
                release.set()
            self.assertEqual(analysis.result().json()["summary"], "Existing")
        self.service.embed.assert_called_once()
        self.service.analyze.assert_called_once()

    def test_read_role_is_restricted(self):
        async def verify():
            conn = await asyncpg.connect(self.reader)
            try:
                self.assertEqual(await conn.fetchval("select count(*) from linq_mcp.bookmarks"), 0)
                for table in ["public.bookmarks", "linq_mcp.grants", "public.collections"]:
                    with self.assertRaises(asyncpg.InsufficientPrivilegeError):
                        await conn.fetch("select * from " + table)
                self.assertFalse(
                    await conn.fetchval(
                        "select has_table_privilege(current_user,'public.bookmarks','UPDATE')"
                    )
                )
            finally:
                await conn.close()

        asyncio.run(verify())

    def test_request_limits(self):
        resp = self.client.post("/mcp", headers=self.headers, json={"oversize": "x" * 66000})
        self.assertEqual(resp.status_code, 413)
        gateway = self.app.state.mcp_gateway
        gateway.windows.clear()
        principal = Principal(UUID(ALICE), "chat", UUID(GRANT_A))
        for _ in range(60):
            self.assertTrue(gateway.admit(principal))
        self.assertEqual(self.client.post("/mcp", headers=self.headers).status_code, 429)

    def test_revocation_and_membership(self):
        async def execute(sql):
            conn = await asyncpg.connect(self.dsn)
            try:
                await conn.execute(sql)
            finally:
                await conn.close()

        for update, restore in [
            ("update linq_mcp.grants set revoked_at=now()", "update linq_mcp.grants set revoked_at=null"),
            ("update linq_mcp.control set enabled=false", "update linq_mcp.control set enabled=true"),
            (
                f"insert into space_members values ('{SPACE_A}', '{BOB}', 'member')",
                f"delete from space_members where space_id='{SPACE_A}' and user_id='{BOB}'",
            ),
        ]:
            asyncio.run(execute(update))
            try:
                self.assertEqual(self.call("list_bookmarks"), "access_denied")
            finally:
                asyncio.run(execute(restore))
