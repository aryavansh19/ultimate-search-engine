"""Local ASGI tests for pinned Glama MCP Inspector OAuth client registration."""

import hashlib
import hmac
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlencode

from cryptography.fernet import Fernet
from starlette.testclient import TestClient

from linq_server.connector.app import build
from linq_server.connector.provider import CODEX_ID, GLAMA_ID

CONF = {
    "reader": "postgresql://test@127.0.0.1:5432/postgres",
    "writer": "postgresql://test@127.0.0.1:5432/postgres",
    "key": Fernet.generate_key().decode(),
    "publishable": "test-publishable-key",
}
ORIGIN = "https://mcp.trylinq.tech"
CHALLENGE = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


class _FakePoolCM:
    def __init__(self, pending_store):
        self.pending_store = pending_store
        self.pool = MagicMock()
        self.pool.fetchval = AsyncMock(return_value=1)
        self.pool.execute = AsyncMock(side_effect=self._execute)
        self.pool.fetchrow = AsyncMock(side_effect=self._fetchrow)
        self.pool.get_size.return_value = 0
        self.pool.get_max_size.return_value = 3

    async def _execute(self, sql, *args):
        if "insert into linq_mcp.pending" in sql:
            handle_hash, client_id, state, challenge, redirect_uri = args
            self.pending_store[handle_hash] = {
                "handle": handle_hash,
                "client_id": client_id,
                "state": state,
                "challenge": challenge,
                "redirect_uri": redirect_uri,
                "email_hash": None,
                "user_id": None,
                "attempts": 0,
            }
        return "OK"

    async def _fetchrow(self, sql, *args):
        if "from linq_mcp.pending" in sql:
            return self.pending_store.get(args[0])
        return None

    async def __aenter__(self):
        return self.pool

    async def __aexit__(self, exc_type, exc, tb):
        return False


class GlamaInspectorOAuthTests(unittest.TestCase):
    def setUp(self):
        self.pending = {}
        self.pool_patch = patch(
            "asyncpg.create_pool", side_effect=lambda *a, **kw: _FakePoolCM(self.pending)
        )
        self.pool_patch.start()
        self.addCleanup(self.pool_patch.stop)
        self.app = build(CONF, ORIGIN)
        self.client_cm = TestClient(self.app, base_url=ORIGIN)
        self.client = self.client_cm.__enter__()
        self.addCleanup(lambda: self.client_cm.__exit__(None, None, None))

    def _authorize(self, **overrides):
        params = {
            "response_type": "code",
            "client_id": GLAMA_ID,
            "redirect_uri": "https://glama.ai/mcp/inspector/oauth/callback",
            "scope": "library.read",
            "state": "glamastate123",
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
        }
        params.update(overrides)
        return self.client.get("/authorize?" + urlencode(params), follow_redirects=False)

    def test_glama_authorize_redirects_and_connect_page_hides_openai_icon(self):
        resp = self._authorize()
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(resp.headers["location"], ORIGIN + "/connect")
        cookie = resp.cookies.get("__Host-linq-flow")
        self.assertIsNotNone(cookie)
        self.assertEqual(len(self.pending), 1)
        stored = next(iter(self.pending.values()))
        self.assertEqual(stored["client_id"], GLAMA_ID)
        self.assertIsNone(stored["redirect_uri"])

        connect_resp = self.client.get("/connect", follow_redirects=False)
        self.assertEqual(connect_resp.status_code, 200)
        self.assertIn("Connect Glama MCP Inspector to LinQ", connect_resp.text)
        self.assertNotIn("openai.png", connect_resp.text)
        self.assertNotIn("claude.ico", connect_resp.text)

    def test_existing_clients_preserved(self):
        for cid, redir in (
            ("linq-claude", "https://claude.ai/api/mcp/auth_callback"),
            ("linq-chatgpt", "https://chatgpt.com/connector_platform_oauth_redirect"),
            (CODEX_ID, "http://127.0.0.1:53120/callback"),
            (
                "https://glama.ai/api/app/mcp/oauth/client-metadata.json",
                "https://glama.ai/api/app/mcp/oauth/callback",
            ),
        ):
            with self.subTest(client_id=cid):
                resp = self._authorize(client_id=cid, redirect_uri=redir)
                self.assertEqual(resp.status_code, 302)

    def test_negative_cases_rejected(self):
        bad_400_cases = [
            {"redirect_uri": "https://evil.example/callback"},
            {"redirect_uri": "http://glama.ai/mcp/inspector/oauth/callback"},
            {"code_challenge_method": "plain"},
            {"client_id": "https://evil.example/oauth/client-metadata.json"},
        ]
        for overrides in bad_400_cases:
            with self.subTest(overrides=overrides):
                resp = self._authorize(**overrides)
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(len(self.pending), 0)

        bad_scope = self._authorize(scope="library.write")
        self.assertEqual(bad_scope.status_code, 302)
        self.assertIn("error=invalid_scope", bad_scope.headers["location"])
        self.assertEqual(len(self.pending), 0)

    def test_migration_includes_all_four_clients(self):
        mig = (
            Path(__file__).resolve().parents[1]
            / "deploy/mcp/supabase/migrations/20261223120000_glama_app_oauth.sql"
        ).read_text(encoding="utf-8")
        for cid in (
            "linq-chatgpt",
            "linq-claude",
            CODEX_ID,
            GLAMA_ID,
            "https://glama.ai/api/app/mcp/oauth/client-metadata.json",
        ):
            self.assertIn(cid, mig)


if __name__ == "__main__":
    unittest.main()
