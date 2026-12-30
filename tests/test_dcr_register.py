"""Local ASGI tests for allow-listed RFC 7591 dynamic client registration."""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from cryptography.fernet import Fernet
from starlette.testclient import TestClient

from linq_server.connector.app import build
from linq_server.connector.provider import CLAUDE_ID, CLIENTS, GLAMA_APP_ID, GLAMA_ID

CONF = {
    "reader": "postgresql://test@127.0.0.1:5432/postgres",
    "writer": "postgresql://test@127.0.0.1:5432/postgres",
    "key": Fernet.generate_key().decode(),
    "publishable": "test-publishable-key",
}
ORIGIN = "https://mcp.trylinq.tech"


class _FakePoolCM:
    def __init__(self):
        self.pool = MagicMock()
        self.pool.fetchval = AsyncMock(return_value=1)
        self.pool.execute = AsyncMock(return_value="OK")
        self.pool.fetchrow = AsyncMock(return_value=None)
        self.pool.get_size.return_value = 0
        self.pool.get_max_size.return_value = 3

    async def __aenter__(self):
        return self.pool

    async def __aexit__(self, exc_type, exc, tb):
        return False


class AllowlistedDCRTests(unittest.TestCase):
    def setUp(self):
        self.pool_patch = patch("asyncpg.create_pool", side_effect=lambda *a, **kw: _FakePoolCM())
        self.pool_patch.start()
        self.addCleanup(self.pool_patch.stop)
        self.app = build(CONF, ORIGIN)
        self.client_cm = TestClient(self.app, base_url=ORIGIN)
        self.client = self.client_cm.__enter__()
        self.addCleanup(lambda: self.client_cm.__exit__(None, None, None))

    def test_discovery_exposes_register_and_preserves_cimd(self):
        resp = self.client.get("/.well-known/oauth-authorization-server")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["registration_endpoint"], ORIGIN + "/register")
        self.assertTrue(data["client_id_metadata_document_supported"])

    def test_register_claude_returns_pinned_public_client(self):
        resp = self.client.post(
            "/register",
            json={
                "client_name": "Claude",
                "redirect_uris": ["https://claude.ai/api/mcp/auth_callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertEqual(data["client_id"], "linq-claude")
        self.assertEqual(data["redirect_uris"], ["https://claude.ai/api/mcp/auth_callback"])
        self.assertEqual(data["token_endpoint_auth_method"], "none")
        self.assertEqual(data["scope"], "library.read")

    def test_claude_cimd_client_id_is_pinned(self):
        self.assertEqual(CLIENTS[CLAUDE_ID], ("Claude", "https://claude.ai/api/mcp/auth_callback"))

    def test_register_chatgpt_and_glama_return_pinned_clients(self):
        cases = [
            ("https://chatgpt.com/connector_platform_oauth_redirect", "linq-chatgpt"),
            ("https://glama.ai/api/app/mcp/oauth/callback", GLAMA_APP_ID),
            ("https://glama.ai/mcp/inspector/oauth/callback", GLAMA_ID),
        ]
        for uri, expected_id in cases:
            resp = self.client.post("/register", json={"redirect_uris": [uri]})
            self.assertEqual(resp.status_code, 201)
            self.assertEqual(resp.json()["client_id"], expected_id)

    def test_register_rejects_unknown_redirect_and_invalid_metadata(self):
        bad_uri = self.client.post(
            "/register", json={"redirect_uris": ["https://evil.example/callback"]}
        )
        self.assertEqual(bad_uri.status_code, 400)
        self.assertEqual(bad_uri.json()["error"], "invalid_redirect_uri")

        mixed = self.client.post(
            "/register",
            json={
                "redirect_uris": [
                    "https://claude.ai/api/mcp/auth_callback",
                    "https://evil.example/callback",
                ]
            },
        )
        self.assertEqual(mixed.status_code, 400)

        bad_auth = self.client.post(
            "/register",
            json={
                "redirect_uris": ["https://claude.ai/api/mcp/auth_callback"],
                "token_endpoint_auth_method": "client_secret_post",
            },
        )
        self.assertEqual(bad_auth.status_code, 400)
        self.assertEqual(bad_auth.json()["error"], "invalid_client_metadata")

        bad_scope = self.client.post(
            "/register",
            json={
                "redirect_uris": ["https://claude.ai/api/mcp/auth_callback"],
                "scope": "library.write",
            },
        )
        self.assertEqual(bad_scope.status_code, 400)


if __name__ == "__main__":
    unittest.main()
