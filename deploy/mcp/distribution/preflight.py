"""Check public release dependencies without using real accounts or tokens."""
import json
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

root = Path(__file__).resolve().parent
server = json.loads((root / "server.json").read_text())
plugin = json.loads((root / "openai/.codex-plugin/plugin.json").read_text())
entry = json.loads((root / "openai/.mcp.json").read_text())["mcpServers"][plugin["name"]]
auth = entry["extensions"]["com.openai"]["auth"]
endpoint = entry["url"]
origin = "https://" + urlsplit(endpoint).netloc


def fetch(url, method="GET", expected=200):
    start = time.monotonic()
    args = ["curl", "--silent", "--show-error", "--proto", "=https", "--max-time", "75",
            "-X", method, "-w", "\\n%{http_code}", url]
    body, code = subprocess.check_output(args, text=True).rsplit("\n", 1)
    print(method, url, code, round(time.monotonic() - start, 2), "s")
    if int(code) != expected:
        raise SystemExit("Unexpected HTTP status")
    return body


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


require(endpoint == server["remotes"][0]["url"] == "https://mcp.trylinq.tech/mcp", "Endpoint mismatch")
require(json.loads(fetch(origin + "/health")).get("ok"), "Health check failed")
oauth = json.loads(fetch(origin + "/.well-known/oauth-authorization-server"))
resource = json.loads(fetch(origin + "/.well-known/oauth-protected-resource/mcp"))
require(oauth["authorization_endpoint"] == auth["authorizationUrl"]
        and oauth["token_endpoint"] == auth["tokenUrl"]
        and oauth["issuer"] in resource["authorization_servers"]
        and "S256" in oauth["code_challenge_methods_supported"]
        and resource["resource"] == endpoint
        and resource["scopes_supported"] == ["library.read"], "OAuth metadata mismatch")
fetch(endpoint, "POST", 401)
ui = plugin["interface"]
for field in ("supportURL", "privacyPolicyURL", "termsOfServiceURL"):
    fetch(ui[field])
page = fetch(ui["websiteURL"])
require(all(item in page for item in (endpoint, 'id="claude"', 'id="chatgpt"', 'id="codex"')),
        "Setup guide missing on the public website. Deploy the website before submitting.")
print("Public prerequisites passed. Authenticated host tests are separate.")
