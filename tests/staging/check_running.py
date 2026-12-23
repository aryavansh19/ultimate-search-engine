"""Test the running loopback app over HTTP with the official MCP client."""

import asyncio
import time

import httpx
import httpx2
from check_local import CALLBACKS, ORIGIN, RESOURCE, run_auth
from mcp.client import Client


class Auth(httpx2.Auth):
    def __init__(self, token):
        self.token = token

    def auth_flow(self, request):
        request.headers["authorization"] = "Bearer " + self.token
        yield request


async def check(access, resource=RESOURCE):
    async with Client(resource, auth=Auth(access)) as client:
        listing = await client.list_tools()
        tools = getattr(listing, "tools", listing)
        assert len(tools) == 5
        print("Official SDK discovered", [t.name for t in tools])

        async def call(name, **inputs):
            result = await client.call_tool(name, inputs)
            assert not result.is_error, name
            return result.structured_content

        matched = await call("search_bookmarks", query="design", starred=True)
        details = await call("get_bookmark", bookmark_id=matched["items"][0]["id"])
        assert details["starred"] and details["collections"][0]["name"] == "Design"
        assert (await call("list_bookmarks"))["has_more"]
        collections = (await call("list_collections"))["items"]
        group = await call("get_collection", collection_id=collections[1]["id"])
        assert group["collection"]["name"] == "Reading" and len(group["items"]) == 10
        print("All five tools succeeded over HTTP")


if __name__ == "__main__":
    with httpx.Client(base_url=ORIGIN, trust_env=False, follow_redirects=False) as browser:
        for client_id in CALLBACKS:
            tokens = run_auth(browser, client_id)
            try:
                asyncio.run(check(tokens["access_token"]))
            finally:
                response = browser.post(
                    "/revoke", data={"client_id": client_id, "token": tokens["refresh_token"]}
                )
                assert response.status_code == 200
            time.sleep(2.1)
