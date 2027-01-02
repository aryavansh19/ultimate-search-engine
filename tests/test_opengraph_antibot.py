import unittest
from unittest.mock import MagicMock, patch

from enrichment.config import EnrichmentConfig
from enrichment.enricher import _sanitize_enrichment
from enrichment.providers.heuristic import HeuristicProvider
from enrichment.schema import Enrichment, EnrichmentMode
from extractor.config import ExtractorConfig
from extractor.envelope import ExtractionTarget, ExtractionTier, Platform
from extractor.extractors.opengraph import (
    OpenGraphExtractor,
    _extract_meta_refresh_url,
    _looks_blocked,
    _looks_empty_shell,
)


class AntiBotAndFallbackTests(unittest.TestCase):
    def setUp(self):
        self.extractor = OpenGraphExtractor(ExtractorConfig())
        self.target = ExtractionTarget(
            original_url="https://www.imdb.com/title/tt0495034/",
            canonical_url="https://www.imdb.com/title/tt0495034/",
            url_hash="imdb-tt0495034",
            platform=Platform.WEB,
        )

    def test_imdb_awswaf_and_empty_shell_detected(self):
        imdb_html = (
            "<html><head><title>IMDb</title></head>"
            "<body>JavaScript is disabled. In order to continue, we need to verify "
            "that you're not a robot.</body></html>"
        )
        self.assertTrue(_looks_blocked(imdb_html, "IMDb"))
        empty_html = "<html><head><title>inf.laris.ua</title></head><body><div id='root'></div></body></html>"
        self.assertTrue(_looks_empty_shell({}, empty_html))

    def test_meta_refresh_follows_public_and_blocks_private(self):
        html = '<meta http-equiv="refresh" content="0; url=https://docs.swift.org/swift-book/documentation/the-swift-programming-language/">'
        self.assertEqual(
            _extract_meta_refresh_url(html, "https://docs.swift.org/swift-book/"),
            "https://docs.swift.org/swift-book/documentation/the-swift-programming-language/",
        )
        ssrf_html = '<meta http-equiv="refresh" content="0; url=http://127.0.0.1:8080/admin">'
        self.assertIsNone(_extract_meta_refresh_url(ssrf_html, "https://example.com/"))

    def test_multi_layer_cascade_falls_through_to_zenrows(self):
        blocked_resp = MagicMock(
            status_code=200,
            headers={"content-type": "text/html"},
            text="<html><title>Human Verification</title><body>JavaScript is disabled</body></html>",
            url=self.target.canonical_url,
        )
        zenrows_html = (
            '<html><head><title>Golmaal: Fun Unlimited (2006) - IMDb</title>'
            '<meta property="og:description" content="Four runaway friends take shelter with a blind couple in this comedy.">'
            "</head><body><article>Four runaway friends take shelter with a blind couple in a hilarious Hindi comedy directed by Rohit Shetty.</article></body></html>"
        )
        client = MagicMock()
        client.get.return_value = blocked_resp

        with patch("extractor.extractors.opengraph.assert_public_url"), \
             patch("extractor.extractors.opengraph.get_shared_client", return_value=client), \
             patch.object(self.extractor, "_fetch_via_curl_cffi", return_value=blocked_resp.text) as curl_mock, \
             patch.object(self.extractor, "_from_reader_proxy", return_value={"title": "Robot", "article_text": "verify that you're not a robot"}) as jina_mock, \
             patch.object(self.extractor, "_fetch_via_zenrows", return_value=zenrows_html) as zen_mock:
            fields = self.extractor._from_html(self.target)

        curl_mock.assert_called_once()
        jina_mock.assert_called_once()
        zen_mock.assert_called_once()
        self.assertIn("Golmaal", fields["title"])
        self.assertIn("blind couple", fields["caption"])

    def test_all_layers_blocked_returns_empty_not_captcha(self):
        blocked_html = "<html><title>IMDb</title><body>Anti-bot verification required. Enable JavaScript and then reload.</body></html>"
        resp = MagicMock(
            status_code=200,
            headers={"content-type": "text/html"},
            text=blocked_html,
            url=self.target.canonical_url,
        )
        client = MagicMock()
        client.get.return_value = resp

        with patch("extractor.extractors.opengraph.assert_public_url"), \
             patch("extractor.extractors.opengraph.get_shared_client", return_value=client), \
             patch.object(self.extractor, "_fetch_via_curl_cffi", return_value=None), \
             patch.object(self.extractor, "_from_reader_proxy", return_value=None), \
             patch.object(self.extractor, "_fetch_via_zenrows", return_value=blocked_html):
            self.assertEqual(self.extractor._from_html(self.target), {})

    def test_post_enrichment_trash_gate_and_empty_tag_backfill(self):
        cfg = EnrichmentConfig()
        imdb_env = ExtractionTarget(
            original_url="https://www.imdb.com/title/tt0495034/",
            canonical_url="https://www.imdb.com/title/tt0495034/",
            url_hash="imdb-1",
            platform=Platform.WEB,
        ).envelope(ExtractionTier.OPEN_GRAPH, title="Golmaal: Fun Unlimited (2006)")
        bad = Enrichment(
            url_hash=imdb_env.url_hash,
            summary="JavaScript is disabled In order to continue, we need to verify that you're not a robot.",
            category="technology",
            tags=["captcha"],
        )
        clean, notes = _sanitize_enrichment(bad, imdb_env, cfg)
        self.assertTrue(clean.degraded)
        self.assertEqual(clean.summary, "Golmaal: Fun Unlimited (2006)")
        self.assertNotIn("robot", clean.summary.lower())
        self.assertTrue(clean.tags)
        self.assertTrue(notes)

        uuid_env = ExtractionTarget(
            original_url="https://appleteacher.apple.com/aws/mopac/public/250001846020",
            canonical_url="https://appleteacher.apple.com/aws/mopac/public/250001846020",
            url_hash="uuid-1",
            platform=Platform.WEB,
        ).envelope(ExtractionTier.OPEN_GRAPH, title="2399bfbf-cdad-405b-8e03-9be230411571")
        uuid_bad = Enrichment(url_hash=uuid_env.url_hash, summary="2399bfbf-cdad-405b-8e03-9be230411571", tags=[])
        uuid_clean, _ = _sanitize_enrichment(uuid_bad, uuid_env, cfg)
        self.assertEqual(uuid_clean.summary, "Saved link from appleteacher.apple.com")
        self.assertTrue(uuid_clean.tags)

        valid_no_tags = Enrichment(
            url_hash=imdb_env.url_hash,
            summary="Instagram post covering financial sector employment and real estate finance.",
            category="business-finance",
            tags=[],
        )
        backfilled, b_notes = _sanitize_enrichment(valid_no_tags, imdb_env, cfg)
        self.assertFalse(backfilled.degraded)
        self.assertTrue(backfilled.tags)
        self.assertTrue(b_notes)

    def test_sports_keywords_map_to_sports(self):
        from enrichment.taxonomy import CATEGORIES, CONTENT_TYPES, coerce_category, coerce_content_type

        for cat in CATEGORIES:
            self.assertEqual(coerce_category(cat), cat)
        for ct in CONTENT_TYPES:
            self.assertEqual(coerce_content_type(ct), ct)
        env = ExtractionTarget(
            original_url="https://example.com/cricket-odi",
            canonical_url="https://example.com/cricket-odi",
            url_hash="sports-1",
            platform=Platform.WEB,
        ).envelope(ExtractionTier.OPEN_GRAPH, title="India vs New Zealand 5th ODI Cricket Highlights")
        enriched = HeuristicProvider(EnrichmentConfig()).enrich(env, EnrichmentMode.HEURISTIC, env.search_document())
        self.assertEqual(enriched.category, "sports")


if __name__ == "__main__":
    unittest.main()
