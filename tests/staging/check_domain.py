"""Opt-in smoke test for the named pilot only. Redirects never reach third-party clients."""

import asyncio
import time

import httpx
from check_local import CALLBACKS, rpc, run_auth
from check_running import check

from linq_server.staging.app import PILOT_ORIGIN


def main():
    resource = PILOT_ORIGIN + "/mcp"
    with httpx.Client(
        base_url=PILOT_ORIGIN, trust_env=False, timeout=20, follow_redirects=False
    ) as browser:
        discovery = browser.get("/.well-known/oauth-protected-resource/mcp").json()
        assert discovery["resource"] == resource
        issuer = browser.get("/.well-known/oauth-authorization-server").json()["issuer"]
        assert issuer == PILOT_ORIGIN + "/"
        challenge = browser.post("/mcp")
        assert challenge.status_code == 401, challenge.status_code
        assert PILOT_ORIGIN + "/.well-known/oauth-protected-resource/mcp" in challenge.headers[
            "www-authenticate"
        ]
        for path in ("/", "/health", "/MCP", "/v1/analyze"):
            assert browser.get(path).status_code == 404, path
        print("Discovery, authentication challenge and tunnel routing passed")
        for index, client_id in enumerate(CALLBACKS):
            if index:
                time.sleep(61)  # Remote OTP requests share a one-minute cooldown.
            run_auth(browser, client_id, deny=True)
            tokens = run_auth(browser, client_id)
            try:
                asyncio.run(check(tokens["access_token"], resource))
            finally:
                response = browser.post(
                    "/revoke", data={"client_id": client_id, "token": tokens["refresh_token"]}
                )
                assert response.status_code == 200
            assert rpc(browser, tokens["access_token"], "tools/list", {}).status_code == 401
            print(client_id, "passed consent, OTP, PKCE, SDK calls and revocation over HTTPS")


if __name__ == "__main__":
    main()
