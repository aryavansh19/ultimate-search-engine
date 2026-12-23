"""Local ASGI tests for Google OAuth PKCE sign-in on /connect and /connect/callback."""

import base64
import hashlib
import json
import re
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID

import httpx
from cryptography.fernet import Fernet
from starlette.testclient import TestClient

from linq_server.connector.app import build

CONF = {
    "reader": "postgresql://test@127.0.0.1:5432/postgres",
    "writer": "postgresql://test@127.0.0.1:5432/postgres",
    "key": Fernet.generate_key().decode(),
    "publishable": "test-publishable-key",
}
ORIGIN = "https://mcp.trylinq.tech"
CHALLENGE = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
USER_ID = "11111111-2222-3333-4444-555555555555"


class _FakePoolCM:
    def __init__(self, pending_store):
        self.pending_store = pending_store
        self.pool = MagicMock()
        self.pool.fetchval = AsyncMock(side_effect=self._fetchval)
        self.pool.execute = AsyncMock(side_effect=self._execute)
        self.pool.fetchrow = AsyncMock(side_effect=self._fetchrow)
        self.pool.get_size.return_value = 0
        self.pool.get_max_size.return_value = 3

    async def _fetchval(self, sql, *args):
        if "insert into linq_mcp.limits" in sql:
            return 1
        if "update linq_mcp.pending set oauth_verifier=$1" in sql:
            verifier, handle = args
            row = self.pending_store.get(handle)
            if not row or row["email_hash"] is not None or row["user_id"] is not None:
                return None
            row["oauth_verifier"] = verifier
            return True
        if "update linq_mcp.pending set oauth_verifier=null" in sql:
            handle = args[0]
            row = self.pending_store.get(handle)
            if not row or not row["oauth_verifier"] or row["user_id"] is not None:
                return None
            v = row["oauth_verifier"]
            row["oauth_verifier"] = None
            return v
        return 1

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
                "oauth_verifier": None,
                "attempts": 0,
            }
        elif "update linq_mcp.pending set oauth_verifier=null" in sql:
            row = self.pending_store.get(args[0])
            if row:
                row["oauth_verifier"] = None
        return "OK"

    async def _fetchrow(self, sql, *args):
        if "update linq_mcp.pending set user_id=$1, email_hash=$2" in sql:
            uid, ehash, handle = args
            row = self.pending_store.get(handle)
            if not row or row["user_id"] is not None:
                return None
            row["user_id"] = uid
            row["email_hash"] = ehash
            if "oauth_verifier=null" in sql:
                row["oauth_verifier"] = None
            return dict(row)
        if "from linq_mcp.pending" in sql:
            row = self.pending_store.get(args[0])
            if not row:
                return None
            if "user_id is null" in sql and row["user_id"] is not None:
                return None
            return dict(row)
        return None

    async def __aenter__(self):
        return self.pool

    async def __aexit__(self, exc_type, exc, tb):
        return False


class ConnectGoogleOAuthTests(unittest.TestCase):
    def _build(self, user_override=None):
        self.pending = {}
        self.auth_calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.auth_calls.append((request.method, str(request.url), request.content.decode()))
            if request.url.path.endswith("/token"):
                user = {
                    "id": USER_ID,
                    "email": "user@gmail.com",
                    "email_confirmed_at": "2026-12-01T00:00:00Z",
                    "is_anonymous": False,
                }
                if user_override:
                    user.update(user_override)
                return httpx.Response(200, json={"access_token": "sb-tok", "user": user})
            if request.url.path.endswith("/logout"):
                self.assertEqual(request.url.query, b"scope=local")
                self.assertEqual(request.headers.get("authorization"), "Bearer sb-tok")
                return httpx.Response(204)
            return httpx.Response(404)

        self.pool_patch = patch(
            "asyncpg.create_pool", side_effect=lambda *a, **kw: _FakePoolCM(self.pending)
        )
        self.pool_patch.start()
        self.addCleanup(self.pool_patch.stop)
        app = build(CONF, ORIGIN, auth_transport=httpx.MockTransport(handler))
        cm = TestClient(app, base_url=ORIGIN)
        client = cm.__enter__()
        self.addCleanup(lambda: cm.__exit__(None, None, None))
        return client

    def _start_flow(self, client):
        auth = client.get(
            "/authorize?"
            + urlencode(
                {
                    "response_type": "code",
                    "client_id": "linq-claude",
                    "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                    "scope": "library.read",
                    "state": "st1",
                    "code_challenge": CHALLENGE,
                    "code_challenge_method": "S256",
                }
            ),
            follow_redirects=False,
        )
        self.assertEqual(auth.status_code, 302)
        page = client.get("/connect", follow_redirects=False)
        self.assertEqual(page.status_code, 200)
        self.assertIn("Continue with Google", page.text)
        m = re.search(r'name="csrf" value="([0-9a-f]+)"', page.text)
        self.assertIsNotNone(m)
        return m.group(1)

    def test_apple_pkce_redirect(self):
        client = self._build()
        csrf = self._start_flow(client)

        go = client.post(
            "/connect",
            data={"csrf": csrf, "action": "apple"},
            headers={"Origin": ORIGIN},
            follow_redirects=False,
        )
        self.assertEqual(go.status_code, 303)
        qs = parse_qs(urlsplit(go.headers["location"]).query)
        self.assertEqual(qs["provider"], ["apple"])
        self.assertEqual(qs["redirect_to"], [ORIGIN + "/connect/callback"])
        self.assertEqual(qs["code_challenge_method"], ["S256"])

    def test_google_pkce_happy_path_and_local_logout(self):
        client = self._build()
        csrf = self._start_flow(client)

        go = client.post(
            "/connect",
            data={"csrf": csrf, "action": "google"},
            headers={"Origin": ORIGIN},
            follow_redirects=False,
        )
        self.assertEqual(go.status_code, 303)
        loc = urlsplit(go.headers["location"])
        self.assertTrue(loc.path.endswith("/auth/v1/authorize"))
        qs = parse_qs(loc.query)
        self.assertEqual(qs["provider"], ["google"])
        self.assertEqual(qs["redirect_to"], [ORIGIN + "/connect/callback"])
        self.assertEqual(qs["code_challenge_method"], ["S256"])

        stored = next(iter(self.pending.values()))
        verifier = stored["oauth_verifier"]
        self.assertIsNotNone(verifier)
        expected_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        self.assertEqual(qs["code_challenge"], [expected_challenge])

        cb = client.get("/connect/callback?code=sb-code-99", follow_redirects=False)
        self.assertEqual(cb.status_code, 303)
        self.assertEqual(cb.headers["location"], ORIGIN + "/connect")
        self.assertIsNone(stored["oauth_verifier"])
        self.assertEqual(stored["user_id"], UUID(USER_ID))

        # Verify PKCE exchange + immediate local-only logout occurred
        self.assertEqual(len(self.auth_calls), 2)
        self.assertIn("grant_type=pkce", self.auth_calls[0][1])
        self.assertEqual(
            json.loads(self.auth_calls[0][2]),
            {"auth_code": "sb-code-99", "code_verifier": verifier},
        )
        self.assertIn("logout?scope=local", self.auth_calls[1][1])

        consent = client.get("/connect", follow_redirects=False)
        self.assertEqual(consent.status_code, 200)
        self.assertIn("Allow Claude to read your bookmarks?", consent.text)

        # Replay of callback must fail cleanly without calling Supabase again
        replay = client.get("/connect/callback?code=sb-code-99", follow_redirects=False)
        self.assertEqual(replay.status_code, 400)
        self.assertEqual(len(self.auth_calls), 2)

    def test_google_callback_error_and_unconfirmed_user_rejected(self):
        client = self._build(user_override={"email_confirmed_at": None})
        csrf = self._start_flow(client)

        client.post(
            "/connect",
            data={"csrf": csrf, "action": "google"},
            headers={"Origin": ORIGIN},
            follow_redirects=False,
        )
        cancel = client.get("/connect/callback?error=access_denied", follow_redirects=False)
        self.assertEqual(cancel.status_code, 200)
        self.assertIn("Google sign-in was canceled or failed", cancel.text)
        self.assertIsNone(next(iter(self.pending.values()))["oauth_verifier"])

        # Re-start Google flow and test unconfirmed user rejection
        client.post(
            "/connect",
            data={"csrf": csrf, "action": "google"},
            headers={"Origin": ORIGIN},
            follow_redirects=False,
        )
        bad_user = client.get("/connect/callback?code=sb-code-1", follow_redirects=False)
        self.assertEqual(bad_user.status_code, 200)
        self.assertIn("cannot be used for LinQ MCP sign-in", bad_user.text)
        self.assertIsNone(next(iter(self.pending.values()))["user_id"])

        # Missing cookie fails with expired
        no_cookie = TestClient(client.app, base_url=ORIGIN).get(
            "/connect/callback?code=abc", follow_redirects=False
        )
        self.assertEqual(no_cookie.status_code, 400)


if __name__ == "__main__":
    unittest.main()
