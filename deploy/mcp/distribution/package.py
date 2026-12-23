"""Build an allowlisted remote plugin package without credentials or project files."""
import json
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
plugin = root / "openai"
server = json.loads((root / "server.json").read_text())
manifest = json.loads((plugin / ".codex-plugin/plugin.json").read_text())
config = json.loads((plugin / ".mcp.json").read_text())
entry = config["mcpServers"][manifest["name"]]
if server["remotes"] != [{"type": "streamable-http", "url": entry["url"]}]:
    sys.exit("Server metadata and plugin disagree")
if server["version"] != manifest["version"]:
    sys.exit("Version mismatch")
if len(sys.argv) != 2:
    sys.exit("Usage: python3 package.py OUTPUT.zip")
with zipfile.ZipFile(sys.argv[1], "x", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in (".codex-plugin/plugin.json", ".mcp.json", "assets/icon.png"):
        archive.write(plugin / name, name)
