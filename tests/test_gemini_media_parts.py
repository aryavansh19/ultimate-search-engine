"""Regression tests for GeminiProvider._media_parts MIME handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from enrichment.config import EnrichmentConfig
from enrichment.providers.gemini import GeminiProvider
from extractor.envelope import ContentEnvelope, Platform


class GeminiMediaPartsTests(unittest.TestCase):
    def _make_provider(self) -> GeminiProvider:
        cfg = EnrichmentConfig(
            api_key="fake-test-key",
            compress_video=False,
            max_analyze_seconds=180.0,
        )
        return GeminiProvider(cfg)

    def _run_media_parts(self, filename: str, returned_mime: str) -> dict:
        provider = self._make_provider()
        with tempfile.TemporaryDirectory() as tmp:
            media_path = Path(tmp) / filename
            media_path.write_bytes(b"fake-bytes")
            envelope = ContentEnvelope(
                canonical_url="https://example.com/item",
                url_hash="abc123",
                platform=Platform.WEB,
                media_url=str(media_path),
                duration_s=300.0,
            )
            with patch.object(
                provider,
                "_upload_bytes",
                return_value=("https://generativelanguage.googleapis.com/v1beta/files/1", returned_mime),
            ):
                parts, _ = provider._media_parts(envelope, api_key="fake-test-key")
        return parts[0]

    def test_audio_omits_video_metadata(self) -> None:
        part = self._run_media_parts("track.m4a", "audio/mp4")
        self.assertEqual(part["fileData"]["mimeType"], "audio/mp4")
        self.assertNotIn("videoMetadata", part)

    def test_image_omits_video_metadata(self) -> None:
        part = self._run_media_parts("shot.png", "image/png")
        self.assertEqual(part["fileData"]["mimeType"], "image/png")
        self.assertNotIn("videoMetadata", part)

    def test_uncompressed_video_includes_video_metadata(self) -> None:
        part = self._run_media_parts("clip.mp4", "video/mp4")
        self.assertEqual(part["fileData"]["mimeType"], "video/mp4")
        self.assertEqual(part["videoMetadata"], {"startOffset": "0s", "endOffset": "180s"})

    def test_uppercase_video_mime_includes_video_metadata(self) -> None:
        part = self._run_media_parts("clip.mp4", "VIDEO/MP4")
        self.assertEqual(part["videoMetadata"], {"startOffset": "0s", "endOffset": "180s"})

    def test_quaternary_fallback_defaults_to_gemini_3_5_flash(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            cfg = EnrichmentConfig(api_key="fake-test-key")
        self.assertEqual(cfg.text_quaternary_model, "gemini-3.5-flash")


if __name__ == "__main__":
    unittest.main()
