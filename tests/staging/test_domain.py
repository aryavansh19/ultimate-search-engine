"""Exercise hostname and resource boundaries without touching DNS or sending mail."""

import os
import unittest
from unittest.mock import patch

from linq_server.staging.app import PILOT_ORIGIN, configuration


class DomainTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "STAGE_MODE": "loopback",
                    "STAGE_TESTER": "linq-tester@example.com",
                    "STAGE_READER": "postgresql://linq_mcp_login:fixture@127.0.0.1:55489/postgres",
                    "STAGE_WRITER": "postgresql://linq_stage_writer:fixture@127.0.0.1:55489/postgres",
                    "STAGE_ORIGIN": PILOT_ORIGIN,
                },
                clear=True,
            )
        )

    def test_exact_origin(self):
        settings, _, auth, _, local = configuration()
        self.assertTrue(local)
        self.assertEqual(auth, "http://127.0.0.1:55491/")
        self.assertEqual(settings.resource, "https://mcp.trylinq.tech/mcp")
        self.assertEqual(settings.issuer, "https://mcp.trylinq.tech/")

    def test_live_site_and_alternate_hosts_rejected(self):
        for value in (
            "https://trylinq.tech",
            "https://www.trylinq.tech",
            "https://mcp.trylinq.tech.example.org",
            "https://mcp.trylinq.tech/mcp",
            "http://mcp.trylinq.tech",
        ):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, STAGE_ORIGIN=value),
                self.assertRaises(ValueError),
            ):
                configuration()

    def test_requires_synthetic_data(self):
        for key, value in (
            ("STAGE_TESTER", "other@example.com"),
            ("STAGE_READER", "postgresql://linq_mcp_login:fixture@db.example.org:5432/postgres"),
            ("STAGE_MODE", "isolated"),
        ):
            with (
                self.subTest(key=key),
                patch.dict(os.environ, {key: value}),
                self.assertRaises((KeyError, ValueError)),
            ):
                configuration()
