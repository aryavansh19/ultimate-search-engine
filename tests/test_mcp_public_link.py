"""Focused unit tests for public_link() URL safety and recall."""

import ast
import ipaddress
import re
import unittest
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit


def _load_public_link():
    source = (
        Path(__file__).resolve().parents[1] / "src/linq_server/mcp_api/library.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "public_link"
    )
    namespace = {
        "ipaddress": ipaddress,
        "re": re,
        "parse_qs": parse_qs,
        "parse_qsl": parse_qsl,
        "urlencode": urlencode,
        "urlsplit": urlsplit,
    }
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "library.py", "exec"), namespace)
    return namespace["public_link"]


public_link = _load_public_link()


class PublicLinkTests(unittest.TestCase):
    def test_allows_real_public_urls_that_were_previously_redacted(self):
        cases = [
            (
                "https://www.reddit.com/r/Xcode/s/3vsH97wL7j",
                ("www.reddit.com", "https://www.reddit.com/r/Xcode/s/3vsH97wL7j"),
            ),
            (
                "https://www.reddit.com/r/Xcode/comments/1ynz7no/do_i_need_to_upgrade_my_current_macbook/",
                (
                    "www.reddit.com",
                    "https://www.reddit.com/r/Xcode/comments/1ynz7no/do_i_need_to_upgrade_my_current_macbook/",
                ),
            ),
            (
                "https://www.notebookcheck.net/Tired-of-ads-in-Bluestacks-Nox-MuMu-and-others-try-this-instead.999999.0.html",
                (
                    "www.notebookcheck.net",
                    "https://www.notebookcheck.net/Tired-of-ads-in-Bluestacks-Nox-MuMu-and-others-try-this-instead.999999.0.html",
                ),
            ),
            (
                "https://unstop.com/hackathons/ghanex-end-of-year-buildathon-2026-123456",
                (
                    "unstop.com",
                    "https://unstop.com/hackathons/ghanex-end-of-year-buildathon-2026-123456",
                ),
            ),
            (
                "https://en.wikipedia.org/wiki/Caf%C3%A9",
                ("en.wikipedia.org", "https://en.wikipedia.org/wiki/Caf%C3%A9"),
            ),
            (
                "https://community.atlassian.com/learning?keyword=jira&gclid=abc123",
                ("community.atlassian.com", "https://community.atlassian.com/learning"),
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(public_link(raw), expected)

    def test_preserves_safe_query_params_and_strips_tracking(self):
        self.assertEqual(
            public_link("https://example.org/article?utm=x"),
            ("example.org", "https://example.org/article"),
        )
        self.assertEqual(
            public_link("https://example.org/products/cam?variant=41751&utm_source=ig"),
            ("example.org", "https://example.org/products/cam?variant=41751"),
        )
        self.assertEqual(
            public_link("https://news.ycombinator.com/item?id=42345678"),
            ("news.ycombinator.com", "https://news.ycombinator.com/item?id=42345678"),
        )
        self.assertEqual(
            public_link("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=12"),
            ("www.youtube.com", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
        )

    def test_keeps_blocking_sensitive_and_private_urls(self):
        blocked = [
            "https://example.org/a?token=private",
            "https://example.org/a?api_key=123",
            "https://example.org/a?access_token=123",
            "https://example.org/a?token",
            "https://example.org/reset/123",
            "https://example.org/auth/callback",
            "https://example.org/invite/team",
            "https://example.org/magic/login",
            "https://example.org/share/doc",
            "https://notion.example.com/s/private-page",
            "https://example.org/" + "a" * 32,
            "https://example.org/file%2fsecret",
            "https://example.org/file%00name",
            "https://example.org/page?variant=1&auth=secret",
        ]
        for raw in blocked:
            with self.subTest(raw=raw):
                host, url = public_link(raw)
                self.assertIsNone(url, f"Expected URL redacted for {raw}, got {url} (host={host})")

        for raw in (
            "http://127.0.0.1/admin",
            "https://localhost/test",
            "https://internal.local/doc",
            "ftp://example.org/file",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(public_link(raw), (None, None))


if __name__ == "__main__":
    unittest.main()
