"""Production defaults must remain independent of the optional MCP stack."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


class OptionalMCP(unittest.TestCase):
    def test_inactive_or_misconfigured_does_not_change_the_live_api(self):
        for flag in ("0", "1"):
            with (
                self.subTest(flag=flag),
                patch.dict(os.environ, LINQ_MCP_ENABLED=flag, LINQ_MCP_ORIGIN=""),
            ):
                spec = importlib.util.spec_from_file_location(
                    "linq_server.isolation_test_app", ROOT / "src/linq_server/main.py"
                )
                main = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(main)
                with (
                    patch.object(main, "AnalysisService") as service,
                    patch.object(main, "configure_logging"),
                    patch.object(main, "policy") as policy,
                ):
                    service.return_value.capabilities.return_value = {}
                    policy.describe.return_value = {}
                    with TestClient(main.app) as client:
                        self.assertTrue(client.get("/health").json()["ok"])
                        self.assertIn("/v1/analyze", main.app.openapi()["paths"])
                        self.assertIn("/v1/embed", main.app.openapi()["paths"])
                        self.assertEqual(client.post("/mcp").status_code, 404)
                        self.assertEqual(
                            client.get("/.well-known/oauth-protected-resource/mcp").status_code, 404
                        )
                    service.return_value.close.assert_called_once()

    def test_pilot_dependencies_track_production(self):
        def requirements(file):
            return {
                line
                for line in (ROOT / file).read_text().splitlines()
                if line.strip() and not line.startswith("#")
            }

        base = requirements("requirements.txt")
        pilot = requirements("requirements-mcp.txt")
        self.assertEqual(base - pilot, {"pydantic==2.9.2"})
        self.assertEqual(
            pilot - base,
            {
                "pydantic==2.12.5",
                "mcp==2.4.0",
                "starlette==0.41.3",
                "sse-starlette==3.0.3",
                "asyncpg==0.31.0",
            },
        )
