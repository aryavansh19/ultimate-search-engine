"""Loopback-only OAuth + Supabase integration. Never follow a redirect to real clients."""

import base64
import hashlib
import os
import re
import secrets
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from linq_server.staging.app import PILOT_ORIGIN, create_app
from linq_server.staging.provider import CALLBACKS

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "http://127.0.0.1:55492"
RESOURCE = ORIGIN + "/mcp"
MAIL = "http://127.0.0.1:55490/api/v1"
EMAIL = "linq-tester@example.com"


def code_from_local_mail(old):
    with httpx.Client(base_url=MAIL, trust_env=False) as mail:
        for _ in range(25):
            items = mail.get("messages").json()["messages"]
            for msg in items:
                if msg["ID"] in old or msg["To"][0]["Address"] != EMAIL:
                    continue
                content = mail.get("message/" + msg["ID"]).json()
                match = re.search(r"<strong>(\d{6,10})</strong>", content["HTML"])
                if not match:
                    raise RuntimeError("Mail arrived without expected OTP template")
                return match[1]
            time.sleep(0.25)
    raise RuntimeError("No new message in the private staging inbox")


def run_auth(client, client_id, deny=False):
    origin = str(client.base_url).rstrip("/")
    if origin not in {ORIGIN, PILOT_ORIGIN} or client.follow_redirects:
        raise RuntimeError("Only the isolated LinQ pilot can receive test authentication")
    callback = CALLBACKS[client_id][1]
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    params = {
        "client_id": client_id,
        "response_type": "code",
        "state": secrets.token_urlsafe(24),
        "redirect_uri": callback,
        "resource": origin + "/mcp",
        "scope": "library.read",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    redirect = client.get("/authorize", params=params)
    assert redirect.headers.get("location") == origin + "/connect", redirect.status_code
    page = client.get("/connect")
    assert page.status_code == 200
    csrf = re.search('name="csrf" value="([^"]+)"', page.text)[1]

    def submit(**fields):
        return client.post("/connect", headers={"origin": origin}, data={"csrf": csrf, **fields})

    if deny:
        rejected = submit(action="cancel")
        args = parse_qs(urlsplit(rejected.headers["location"]).query)
        assert args["error"] == ["access_denied"] and args["state"] == [params["state"]]
        assert args["iss"] == [origin + "/"]
        return None

    old = {row["ID"] for row in httpx.get(MAIL + "/messages", trust_env=False).json()["messages"]}
    sent = submit(action="send", email=EMAIL)
    if "Please wait before requesting" in sent.text:
        raise RuntimeError("The pilot is cooling down. Wait one minute before re-running.")
    assert "One-time code" in sent.text, sent.status_code
    accepted = submit(action="allow", code=code_from_local_mail(old))
    assert accepted.status_code == 303, accepted.status_code
    location = accepted.headers["location"]
    assert location.split("?")[0] == callback
    args = parse_qs(urlsplit(location).query)
    assert args["state"] == [params["state"]] and args["iss"] == [origin + "/"]
    exchange = {
        "client_id": client_id,
        "code": args["code"][0],
        "redirect_uri": callback,
        "grant_type": "authorization_code",
        "resource": origin + "/mcp",
        "code_verifier": verifier,
    }
    assert client.post("/token", data=dict(exchange, code_verifier="x" * 64)).status_code == 400
    result = client.post("/token", data=exchange)
    assert result.status_code == 200, (result.status_code, result.json().get("error"))
    assert client.post("/token", data=exchange).status_code == 400
    return result.json()


def rpc(client, token, method, params):
    return client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        headers={
            "authorization": "Bearer " + token,
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": "2025-11-25",
        },
    )


def verify_library(client, token):
    def call(name, **kwargs):
        data = rpc(client, token, "tools/call", {"name": name, "arguments": kwargs}).json()["result"]
        if data.get("isError"):
            raise RuntimeError(name + " failed: " + data["content"][0]["text"])
        return data["structuredContent"]

    result = rpc(client, token, "tools/list", {})
    assert result.status_code == 200
    assert len(result.json()["result"]["tools"]) == 5
    matches = call("search_bookmarks", query="design", starred=True)
    assert matches["has_more"] and len(matches["items"]) == 10
    item = call("get_bookmark", bookmark_id=matches["items"][0]["id"])
    assert item["collections"][0]["name"] == "Design"
    recent = call("list_bookmarks")
    assert len(recent["items"]) == 10
    assert (
        call("list_bookmarks", cursor=recent["next_cursor"])["items"][0]["id"] != recent["items"][0]["id"]
    )
    groups = call("list_collections")
    assert [g["name"] for g in groups["items"]] == ["Design", "Reading"]
    assert len(call("get_collection", collection_id=groups["items"][0]["id"])["items"]) == 10


def main():
    load_dotenv(ROOT / ".venv" / "staging-service.env", override=True)
    if os.environ["STAGE_MODE"] != "loopback" or os.environ["STAGE_ORIGIN"] != ORIGIN:
        raise RuntimeError("Use the private local sandbox")
    with TestClient(create_app(), base_url=ORIGIN, follow_redirects=False) as client:
        assert client.get("/v1/analyze").status_code == 404
        assert client.post("/mcp").status_code == 401
        assert client.get("/.well-known/oauth-protected-resource/mcp").json()["resource"] == RESOURCE
        connections = {}
        for cid in CALLBACKS:
            run_auth(client, cid, deny=True)
            tokens = run_auth(client, cid)
            verify_library(client, tokens["access_token"])
            body = {
                "client_id": cid,
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
            }
            updated = client.post("/token", data=body)
            assert updated.status_code == 200, updated.status_code
            assert client.post("/token", data=body).status_code == 400
            assert rpc(client, tokens["access_token"], "tools/list", {}).status_code == 401
            connections[cid] = updated.json()
            print(cid, "passed local OTP, consent, PKCE, all five tools and token rotation")
            time.sleep(2.1)
        for cid, result in connections.items():
            verify_library(client, result["access_token"])
            response = client.post("/revoke", data={"client_id": cid, "token": result["refresh_token"]})
            assert response.status_code == 200
            assert rpc(client, result["access_token"], "tools/list", {}).status_code == 401
        print("Independent client access and revocation passed")


if __name__ == "__main__":
    main()
