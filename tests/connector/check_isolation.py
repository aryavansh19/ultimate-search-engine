"""Integration checks for a labeled, disposable loopback container. No hosted credentials."""

import asyncio
import base64
import hashlib
import json
import re
import secrets
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import asyncpg
import httpx
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from linq_server.connector.app import PROJECT, build
from linq_server.connector.provider import CLIENTS, CODEX_ID

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "https://mcp.trylinq.tech"
USERS = {f"tester-{i}@example.com": uuid4() for i in (1, 2)}
A, B = USERS.values()
SA, SB, DUP, OTHER, GROUP, INVITED, FORMER = [uuid4() for _ in range(7)]
BA, BB, CA, CB = [uuid4() for _ in range(4)]
SECRET = secrets.token_urlsafe(32)
READER, WRITER = secrets.token_hex(26), secrets.token_hex(26)
CONF = {
    "reader": f"postgresql://linq_mcp_login:{READER}@127.0.0.1:55495/postgres",
    "writer": f"postgresql://linq_mcp_oauth:{WRITER}@127.0.0.1:55495/postgres",
    "key": Fernet.generate_key().decode(),
    "publishable": "fixture",
}


async def local_db():
    label = await asyncio.to_thread(
        subprocess.check_output,
        [
            "docker",
            "inspect",
            "-f",
            '{{index .Config.Labels "linq.disposable"}}',
            "linq-mcp-connector-test",
        ],
        text=True,
    )
    if label.strip() != "connector-integration":
        raise RuntimeError("Disposable database required")
    password = (ROOT / ".venv/connector-lab.env").read_text().strip().split("=", 1)[1]
    return await asyncpg.connect(
        host="127.0.0.1",
        port=55495,
        database="postgres",
        user="postgres",
        password=password,
        ssl=False,
    )


async def prepare():
    db = await local_db()
    try:
        await db.execute("set time zone 'UTC'")
        if not await db.fetchval("select to_regnamespace('linq_mcp') is not null"):
            await db.execute((ROOT / "tests/connector/schema.sql").read_text())
            for migration in sorted(
                (ROOT / "deploy/mcp/supabase/migrations").glob("*.sql")
            ):
                await db.execute(migration.read_text())
            assert not await db.fetchval("select enabled from linq_mcp.control")
        await db.execute(f"alter role linq_mcp_login login password '{READER}'")
        await db.execute(f"alter role linq_mcp_oauth login password '{WRITER}'")
        await db.execute("update linq_mcp.control set enabled=true")
        await db.execute("insert into auth.users(id) values($1),($2)", A, B)
        for space, owner in (
            (SA, A),
            (SB, B),
            (DUP, A),
            (OTHER, A),
            (GROUP, A),
            (INVITED, A),
            (FORMER, A),
        ):
            await db.execute(
                "insert into public.spaces(id,created_by,name) values($1,$2,$3)",
                space,
                owner,
                "Team" if space == OTHER else "Personal",
            )
            await db.execute(
                "insert into public.space_members(space_id,user_id) values($1,$2)",
                space,
                owner,
            )
        await db.execute(
            "insert into public.space_members(space_id,user_id) values($1,$2)", GROUP, B
        )
        await db.execute("insert into public.space_invites values ($1)", INVITED)
        await db.execute(
            "insert into public.space_events values ($1, 'member_left')", FORMER
        )
        hidden = uuid4()
        await db.execute(
            """insert into public.bookmarks(id,user_id,created_by,space_id,title,url)
               values($1,$2,$2,$3,'REDACT','https://example.org/hidden')""",
            hidden,
            A,
            SA,
        )
        await db.execute(
            "insert into public.space_bookmark_user_states values($1,$2,$3,true)",
            A,
            SA,
            hidden,
        )
        for user, space, book, coll, label in (
            (A, SA, BA, CA, "Alpha"),
            (B, SB, BB, CB, "Beta"),
        ):
            await db.execute(
                """insert into public.collections(id,user_id,space_id,name,content_ids)
                            values($1,$2,$3,$4,$5)""",
                coll,
                user,
                space,
                label,
                str(book),
            )
            await db.execute(
                """insert into public.bookmarks(id,user_id,created_by,space_id,title,url,
                            collection_ids,notes,starred) values($1,$2,$2,$3,$4,$5,$6,'REDACT_NOTE',true)""",
                book,
                user,
                space,
                label,
                "https://example.org/story?utm_source=REDACT_QUERY",
                str(coll),
            )
        await db.execute(
            """insert into public.search_enrichments(bookmark_id,user_id,summary,tags)
               values ($1,$2,'बैटरी checklist','["notebook"]')""",
            BA, A,
        )
        for space, author, trash in (
            (OTHER, A, False),
            (GROUP, A, False),
            (INVITED, A, False),
            (FORMER, A, False),
            (SA, B, False),
            (SA, A, True),
            (DUP, A, False),
        ):
            await db.execute(
                """insert into public.bookmarks(id,user_id,created_by,space_id,title,url,is_trashed)
                                values($1,$2,$3,$4,$5,'https://example.org/test',$6)""",
                uuid4(),
                A,
                author,
                space,
                {DUP: "Second private save", OTHER: "Custom private save"}.get(
                    space, "REDACT"
                ),
                trash,
            )
        for role in ("anon", "authenticated", "service_role"):
            assert not await db.fetchval(
                "select has_schema_privilege($1::text,'linq_mcp','USAGE')", role
            )
        for role in ("linq_mcp_login", "linq_mcp_oauth"):
            for table in (
                "public.bookmarks",
                "public.collections",
                "public.search_enrichments",
                "auth.users",
            ):
                assert not await db.fetchval(
                    "select has_table_privilege($1::text,$2::text,'SELECT,INSERT,UPDATE,DELETE')",
                    role,
                    table,
                )
        print("Role separation and restricted table access passed")
    finally:
        await db.close()


async def control(action):
    db = await local_db()
    try:
        if action in ("on", "off"):
            await db.execute("update linq_mcp.control set enabled=$1", action == "on")
        if action == "legacy":
            await db.execute(
                "update linq_mcp.grants set consent_version='library-v1' where user_id=$1 and client_id='linq-claude'",
                A,
            )
        if action == "share":
            await db.execute(
                "insert into public.space_members(space_id,user_id) values($1,$2)",
                SA,
                B,
            )
        if action == "unshare":
            await db.execute(
                "delete from public.space_members where space_id=$1 and user_id=$2",
                SA,
                B,
            )
        if action == "finish":
            await db.execute("update linq_mcp.control set enabled=false")
            await db.execute("delete from linq_mcp.limits")
    finally:
        await db.close()


def auth(request):
    assert request.url.host == PROJECT + ".supabase.co"
    if request.url.path.endswith("logout"):
        assert request.url.params["scope"] == "local"
        return httpx.Response(204)
    body = json.loads(request.content)
    if request.url.path.endswith("otp"):
        assert body["create_user"] is False
        return httpx.Response(200, json={})
    if body.get("token") != "12345678" and body.get("password") != SECRET:
        return httpx.Response(400, json={})
    email = body["email"]
    return httpx.Response(
        200,
        json={
            "user": {
                "email": email,
                "id": str(USERS[email]),
                "email_confirmed_at": "verified",
            },
            "access_token": SECRET,
        },
    )


def signin(c, cid, email, cancel=False, password=False, callback=None):
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    callback = callback or CLIENTS[cid][1]
    params = {
        "client_id": cid,
        "response_type": "code",
        "code_challenge_method": "S256",
        "code_challenge": challenge,
        "state": secrets.token_urlsafe(30),
        "redirect_uri": callback,
        "resource": ORIGIN + "/mcp",
        "scope": "library.read",
    }
    assert (
        c.get(
            "/authorize", params=dict(params, redirect_uri="https://example.org/")
        ).status_code
        == 400
    )
    assert (
        c.get(
            "/authorize", params=dict(params, resource="https://example.org/")
        ).status_code
        == 400
    )
    if cid == CODEX_ID:
        for invalid in (
            "http://127.0.0.1:65536/callback",
            "http://127.0.0.1:8123/other",
            "http://localhost:8123/callback?extra=1",
            "http://localhost.example.org:8123/callback",
            "http://127.0.0.1:8123/sub/../callback",
        ):
            rejected = c.get("/authorize", params=dict(params, redirect_uri=invalid))
            assert rejected.status_code == 400 and "location" not in rejected.headers
        unknown = c.get(
            "/authorize",
            params=dict(params, client_id="https://example.org/client.json"),
        )
        assert unknown.status_code == 400 and "location" not in unknown.headers
    response = c.get("/authorize", params=params)
    assert response.headers.get("location") == ORIGIN + "/connect", response.status_code
    assert "secure" in response.headers["set-cookie"].lower()
    assert response.headers["referrer-policy"] == "no-referrer"
    form = c.get("/connect")
    assert form.headers["referrer-policy"] == "same-origin"
    assert "Connect " + CLIENTS[cid][0] + " to LinQ" in form.text
    assert 'value="show_password"' in form.text and 'type="password"' not in form.text
    assert "<script" not in form.text and "/connect/assets/connect.css" in form.text
    policy = form.headers["content-security-policy"]
    assert "style-src 'self'" in policy and "'unsafe-inline'" not in policy
    for asset in (
        "connect.css",
        "meadow.webp",
        "linq-icon.png",
        "geist.woff2",
        "openai.png",
        "claude.ico",
    ):
        assert c.get("/connect/assets/" + asset).status_code == 200
    csrf = re.search('name="csrf" value="([^"]+)"', form.text)[1]

    def post(action, **kw):
        return c.post(
            "/connect",
            headers={"origin": ORIGIN},
            data={"action": action, "csrf": csrf, **kw},
        )

    for headers in ({}, {"origin": "null"}, {"origin": "https://example.org"}):
        rejected = c.post(
            "/connect", headers=headers, data={"action": "cancel", "csrf": csrf}
        )
        assert rejected.status_code == 403
    assert post("allow_private", csrf="invalid").status_code == 403
    assert post("allow_private").status_code == 400
    if cancel:
        location = post("cancel").headers["location"]
        assert location.partition("?")[0] == callback
        args = parse_qs(urlsplit(location).query)
        assert args["state"] == [params["state"]] and args["error"] == ["access_denied"]
        assert args["iss"] == [ORIGIN + "/"]
        return
    if password:
        reflected = post("show_password", email='"><script>alert(1)</script>')
        assert "<script>" not in reflected.text and "&lt;script&gt;" in reflected.text
        switch = post("show_password", email=email)
        assert 'type="password"' in switch.text and f'value="{email}"' in switch.text
        assert 'type="password"' not in post("show_code", email=email).text
        assert 'type="password"' in post("show_password", email=email).text
        consent = post("password", email=email, password=SECRET)
    else:
        prompt = post("send", email=email)
        assert prompt.headers["referrer-policy"] == "same-origin"
        assert "One-time code" in prompt.text
        assert "Sign-in failed" in post("verify", email=email, code="000000").text
        consent = post("verify", email=email, code="12345678")
    assert "Allow read access" in consent.text and SECRET not in consent.text, (
        consent.status_code
    )
    assert consent.headers["referrer-policy"] == "same-origin"
    assert "custom spaces" in consent.text
    assert post("allow").status_code == 400
    approved = post("allow_private")
    assert approved.status_code == 303, approved.status_code
    assert approved.headers["referrer-policy"] == "no-referrer"
    url = approved.headers["location"]
    args = parse_qs(urlsplit(url).query)
    assert (
        url.split("?")[0] == callback
        and args["state"] == [params["state"]]
        and args["iss"] == [ORIGIN + "/"]
    )
    body = {
        "client_id": cid,
        "code": args["code"][0],
        "redirect_uri": callback,
        "grant_type": "authorization_code",
        "resource": ORIGIN + "/mcp",
        "code_verifier": verifier,
    }
    assert c.post("/token", data=dict(body, code_verifier="z" * 64)).status_code == 400
    if cid == CODEX_ID:
        for invalid in (
            "http://127.0.0.1:5556/callback",
            "http://localhost:5555/callback",
        ):
            assert (
                c.post("/token", data=dict(body, redirect_uri=invalid)).status_code
                == 400
            )
    result = c.post("/token", data=body)
    assert result.status_code == 200, result.status_code
    assert c.post("/token", data=body).status_code == 400
    return result.json()


def rpc(c, token, name=None, **kwargs):
    return c.post(
        "/mcp",
        headers={
            "authorization": "Bearer " + token["access_token"],
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": "2025-11-25",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call" if name else "tools/list",
            "params": {"name": name, "arguments": kwargs} if name else {},
        },
    )


async def check_settings():
    db = await local_db()
    try:
        for fn in ("linq_connected_assistants(uuid)", "linq_disconnect_assistant(uuid,text)"):
            assert not await db.fetchval(
                "select has_function_privilege('anon', $1, 'EXECUTE')", fn
            )
        async with db.transaction():
            await db.execute("set local role authenticated")
            await db.fetchval("select set_config('request.jwt.claim.sub', $1, true)", str(A))
            clients = "select * from public.linq_connected_assistants($1)"
            disconnect = "select public.linq_disconnect_assistant($1, 'linq-chatgpt')"
            assert not await db.fetch(clients, B)
            assert not await db.fetchval(disconnect, B)
            assert {row[0] for row in await db.fetch(clients, A)} == {"linq-chatgpt", "linq-claude"}
            assert await db.fetchval(disconnect, A)
            assert await db.fetchval(disconnect, A)
            assert [row[0] for row in await db.fetch(clients, A)] == ["linq-claude"]
    finally:
        await db.close()


def suite():
    chat, claude = "linq-chatgpt", "linq-claude"
    first, second = USERS

    def client():
        return TestClient(
            build(CONF, ORIGIN, httpx.MockTransport(auth)),
            base_url=ORIGIN,
            follow_redirects=False,
        )

    with client() as c:
        assert c.post("/mcp").status_code == 401
        assert c.get("/v1/analyze").status_code == 404
        assert (
            c.get("/.well-known/oauth-authorization-server").json()["issuer"]
            == ORIGIN + "/"
        )
        metadata = c.get("/.well-known/oauth-authorization-server").json()
        assert metadata["client_id_metadata_document_supported"]
        assert metadata["authorization_response_iss_parameter_supported"]
        assert metadata["registration_endpoint"] == ORIGIN + "/register"
        signin(
            c, CODEX_ID, first, cancel=True, callback="http://localhost:53120/callback"
        )
        desktop = signin(
            c, CODEX_ID, first, password=True, callback="http://127.0.0.1:5555/callback"
        )
        signin(c, chat, first, cancel=True)
        a = signin(c, chat, first)
        second_install = signin(c, chat, first, password=True)
        b = signin(c, chat, second)
        other = signin(c, claude, first, password=True)
        asyncio.run(control("legacy"))
        print(
            "Two accounts, three clients, OTP/password, consent, cancellation, PKCE and single-use codes passed"
        )
    with client() as c:
        refresh = {
            "grant_type": "refresh_token",
            "refresh_token": desktop["refresh_token"],
        }
        assert c.post("/token", data=dict(refresh, client_id=chat)).status_code == 400
        new = c.post("/token", data=dict(refresh, client_id=CODEX_ID))
        assert new.status_code == 200 and rpc(c, desktop).status_code == 401
        desktop = new.json()
        print(
            "Codex discovery, cancellation, callback binding, issuer and refresh passed"
        )
        legacy = rpc(c, other, "list_bookmarks").json()["result"]["structuredContent"]
        assert legacy["total_count"] == 2 and all(
            "Custom" not in item["title"] for item in legacy["items"]
        )
        for t, own, foreign, book, coll, otherbook, othercoll, count in (
            (desktop, "Alpha", "Beta", BA, CA, BB, CB, 3),
            (a, "Alpha", "Beta", BA, CA, BB, CB, 3),
            (b, "Beta", "Alpha", BB, CB, BA, CA, 1),
        ):
            tools = rpc(c, t).json()["result"]["tools"]
            assert len(tools) == 5
            for tool in tools:
                hints = tool["annotations"]
                assert hints["title"] == tool["name"].replace("_", " ").capitalize()
                assert hints["readOnlyHint"] and not hints["destructiveHint"]

            def call(name, t=t, foreign=foreign, **kw):
                resp = rpc(c, t, name, **kw)
                assert foreign not in resp.text and "REDACT" not in resp.text
                result = resp.json()["result"]
                assert not result.get("isError"), (name, result["content"][0]["text"])
                return result["structuredContent"]

            page = call("list_bookmarks", limit=1)
            assert page["total_count"] == count
            if page["has_more"]:
                assert (
                    call("list_bookmarks", cursor=page["next_cursor"])["total_count"]
                    == count
                )
            assert len(call("list_bookmarks")["items"]) == count
            assert call("list_bookmarks", starred=True)["total_count"] == 1
            assert call("search_bookmarks", query=foreign)["total_count"] == 0
            for query in ("बैटरी", "notebook", "notebook checklist"):
                match = call("search_bookmarks", query=query)
                assert match["total_count"] == int(own == "Alpha")
                if own == "Alpha":
                    assert match["items"][0]["id"] == str(BA)
                    if query == "notebook checklist":
                        assert set(match["items"][0]["matched_on"]) == {"tags", "summary"}
            assert call("list_collections")["total_count"] == 1
            assert call("get_collection", collection_id=str(coll))["total_count"] == 1
            assert call("search_bookmarks", query="Custom")["total_count"] == int(
                own == "Alpha"
            )
            assert call("get_bookmark", bookmark_id=str(book))["title"] == own
            assert call("search_bookmarks", query=own)["items"][0]["id"] == str(book)
            assert not call("search_bookmarks", query=foreign)["items"]
            assert len(call("list_collections")["items"]) == 1
            assert len(call("get_collection", collection_id=str(coll))["items"]) == 1
            for name, params in (
                ("get_bookmark", {"bookmark_id": str(otherbook)}),
                ("get_collection", {"collection_id": str(othercoll)}),
                ("list_bookmarks", {"user_id": str(A)}),
            ):
                assert rpc(c, t, name, **params).json()["result"]["isError"]
        cursor = rpc(c, a, "list_bookmarks", limit=1).json()["result"][
            "structuredContent"
        ]["next_cursor"]
        assert rpc(c, b, "list_bookmarks", limit=1, cursor=cursor).json()["result"][
            "isError"
        ]
        assert rpc(c, second_install, "list_bookmarks", limit=1, cursor=cursor).json()[
            "result"
        ]["isError"]
        assert (
            rpc(c, second_install, "list_bookmarks").json()["result"][
                "structuredContent"
            ]["total_count"]
            == 3
        )
        print(
            "All five tools passed after restart, including cross-user ID and cursor rejection"
        )
        body = {
            "client_id": chat,
            "grant_type": "refresh_token",
            "refresh_token": a["refresh_token"],
        }
        assert c.post("/token", data=dict(body, client_id=claude)).status_code == 400
        rotated = c.post("/token", data=body)
        assert rotated.status_code == 200
        assert (
            c.post("/token", data=body).status_code == 400
            and rpc(c, a).status_code == 401
        )
        a = rotated.json()
        assert (
            c.post(
                "/revoke", data={"client_id": chat, "token": a["refresh_token"]}
            ).status_code
            == 200
        )
        assert rpc(c, a).status_code == 401
        assert rpc(c, b).status_code == 200 and rpc(c, other).status_code == 200
        assert rpc(c, second_install).status_code == 200
        assert rpc(c, desktop).status_code == 200
        assert (
            c.post(
                "/revoke",
                data={"client_id": CODEX_ID, "token": desktop["refresh_token"]},
            ).status_code
            == 200
        )
        assert rpc(c, desktop).status_code == 401 and rpc(c, other).status_code == 200
        sibling = c.post(
            "/token", data=dict(body, refresh_token=second_install["refresh_token"])
        )
        assert sibling.status_code == 200 and rpc(c, sibling.json()).status_code == 200
        print(
            "Independent ChatGPT grants, scoped totals, private spaces and refresh passed"
        )
        asyncio.run(check_settings())
        assert rpc(c, sibling.json()).status_code == 401
        assert rpc(c, other).status_code == 200 and rpc(c, b).status_code == 200
        print("Settings list and per-assistant disconnect passed")
        asyncio.run(control("off"))
        assert rpc(c, b).status_code == 401
        asyncio.run(control("on"))
        for action in ("share", "unshare"):
            asyncio.run(control(action))
            assert rpc(c, other, "get_bookmark", bookmark_id=str(BA)).json()["result"][
                "isError"
            ]
        print(
            "Refresh rotation, revocation, emergency shutdown, sharing and unsharing passed"
        )


if __name__ == "__main__":
    asyncio.run(prepare())
    try:
        suite()
    finally:
        asyncio.run(control("finish"))
