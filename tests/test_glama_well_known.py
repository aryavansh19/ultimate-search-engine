"""Local-only unit tests for the Glama connector ownership verification route."""

import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_glama_route_and_order():
    app_path = (
        Path(__file__).resolve().parents[1] / "src/linq_server/connector/app.py"
    )
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    build_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build"
    )
    glama_fn = next(
        n
        for n in ast.walk(build_fn)
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "glama_claim"
    )
    glama_fn.decorator_list = []
    ns = {"os": os}
    exec(compile(ast.Module(body=[glama_fn], type_ignores=[]), "app.py", "exec"), ns)
    glama_pos = source.index('@app.get("/mcp/.well-known/glama.json")')
    mcp_pos = source.index('app.add_route("/mcp", Transport(), methods=["POST"])')
    return ns["glama_claim"], glama_pos, mcp_pos


glama_claim, glama_pos, mcp_pos = _load_glama_route_and_order()


class GlamaWellKnownTests(unittest.IsolatedAsyncioTestCase):
    def test_route_registered_before_mcp_handler(self):
        self.assertLess(glama_pos, mcp_pos)

    async def test_returns_schema_and_placeholder_without_env(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GLAMA_CLAIM_TOKEN", None)
            payload = await glama_claim()
        self.assertEqual(
            payload,
            {
                "$schema": "https://glama.ai/mcp/schemas/connector.json",
                "claim": "REPLACE_WITH_GLAMA_CLAIM_TOKEN",
            },
        )

    async def test_returns_env_claim_token_when_configured(self):
        with patch.dict(os.environ, {"GLAMA_CLAIM_TOKEN": "test-glama-claim-123"}):
            payload = await glama_claim()
        self.assertEqual(
            payload,
            {
                "$schema": "https://glama.ai/mcp/schemas/connector.json",
                "claim": "test-glama-claim-123",
            },
        )


if __name__ == "__main__":
    unittest.main()
