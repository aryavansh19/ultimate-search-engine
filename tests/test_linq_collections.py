from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import UUID

import httpx
from fastapi.testclient import TestClient

from enrichment.config import EnrichmentConfig
from enrichment.prompts import (
    DEFAULT_MAX_DOCUMENT_CHARS,
    HARD_MAX_DOCUMENT_CHARS,
    MAX_PROMPT_URL_CHARS,
    PROMPT_VERSION,
    build_media_prompt,
    build_text_prompt,
    trim_document,
)
from enrichment.providers.base import ProviderError
from enrichment.providers.gemini import ModelUnavailable
from enrichment.schema import Enrichment
from linq_server.auth import Caller
from linq_server.collections import (
    CollectionLookupError,
    ExistingCollection,
    GeminiCollectionSelector,
    GeminiControlledCollectionRouter,
    MAX_FORMING_CANDIDATES,
    MAX_SUPPRESSED_TOPICS,
    MAX_SAMPLE_TITLES,
    MAX_SAMPLE_TITLE_CHARS,
    SupabaseCollectionCatalog,
    canonicalize_topic_slug,
    canonicalize_umbrella,
    cap_forming_candidates,
    is_banned_topic,
    should_skip_collection_routing,
)
from linq_server.models import (
    AnalyzeRequest,
    AnalyzeResponse,
    ClassifyCollectionRequest,
    CollectionCandidateInput,
)
from linq_server import main


PROJECT = "https://testing.supabase.co"
OTHER_PROJECT = "https://production.supabase.co"
OWNER = "00000000-0000-0000-0000-000000000001"
OTHER_OWNER = "00000000-0000-0000-0000-000000000002"
COLLECTION = "00000000-0000-0000-0000-000000000010"
SECOND_COLLECTION = "00000000-0000-0000-0000-000000000020"
CALLER = Caller(user_id=OWNER, kind="supabase", issuer=f"{PROJECT}/auth/v1")


def analysis(**kwargs) -> AnalyzeResponse:
    return AnalyzeResponse(
        url="https://example.com/kyoto", url_hash="same-shared-content",
        summary="A guide to visiting Kyoto in Japan.", **kwargs,
    )


def model_response(selected: str) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": json.dumps({"collection_id": selected})}]}}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "thoughtsTokenCount": 2},
    }


class CatalogTests(unittest.TestCase):
    def fetch(self, handler, caller=CALLER, keys=None):
        client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
        catalog = SupabaseCollectionCatalog(keys or {PROJECT: "sb_publishable_testing"})
        with patch("linq_server.collections.httpx.Client", return_value=client):
            return catalog.fetch(caller, "private-user-jwt")

    def test_owner_scoping_project_routing_and_keyset_pagination(self):
        calls = []

        def handler(request):
            calls.append(request)
            self.assertEqual(request.url.host, "testing.supabase.co")
            self.assertEqual(request.url.params["user_id"], f"eq.{OWNER}")
            self.assertEqual(request.url.params["select"], "id,name,user_id")
            self.assertEqual(request.headers["authorization"], "Bearer private-user-jwt")
            self.assertEqual(request.headers["apikey"], "sb_publishable_testing")
            cursor = request.url.params.get("id")
            rows = {
                None: [{"id": COLLECTION, "name": "Travel", "user_id": OWNER}],
                f"gt.{COLLECTION}": [{"id": SECOND_COLLECTION, "name": "Food", "user_id": OWNER}],
                f"gt.{SECOND_COLLECTION}": [],
            }[cursor]
            return httpx.Response(200, json=rows)

        result = self.fetch(handler, keys={PROJECT: "sb_publishable_testing", OTHER_PROJECT: "sb_publishable_production"})
        self.assertEqual([item.name for item in result], ["Travel", "Food"])
        # Even a server-imposed page cap below PAGE_SIZE must not truncate the list.
        self.assertEqual(len(calls), 3)

    def test_unknown_issuer_or_shared_token_never_sends_credentials(self):
        for caller in (
            Caller(user_id=OWNER, kind="supabase", issuer="https://attacker.example/auth/v1"),
            Caller(user_id=None, kind="shared"),
        ):
            with self.subTest(caller=caller), self.assertRaises(CollectionLookupError):
                self.fetch(lambda _: self.fail("network must not be called"), caller)

    def test_other_owner_rows_are_rejected(self):
        with self.assertRaises(CollectionLookupError):
            self.fetch(lambda _: httpx.Response(200, json=[{"id": COLLECTION, "name": "Private", "user_id": OTHER_OWNER}]))

    def test_redirects_errors_and_invalid_rows_are_rejected(self):
        for response in (
            httpx.Response(302, headers={"location": "https://attacker.example"}),
            httpx.Response(401, json={"message": "private details"}),
            httpx.Response(200, json={"not": "rows"}),
            httpx.Response(200, json=[{"id": "not-a-uuid", "name": "Travel", "user_id": OWNER}]),
            httpx.Response(200, json=[{"id": COLLECTION, "name": "", "user_id": OWNER}]),
        ):
            with self.subTest(status=response.status_code), self.assertRaises(CollectionLookupError):
                self.fetch(lambda _, response=response: response)

    def test_prompt_limit_never_silently_uses_partial_collections(self):
        rows = [
            {"id": str(UUID(int=100 + i)), "name": f"Collection {i}", "user_id": OWNER}
            for i in range(201)
        ]

        def handler(request):
            cursor = int(UUID(request.url.params["id"][3:])) if "id" in request.url.params else 0
            remaining = [row for row in rows if int(UUID(row["id"])) > cursor]
            return httpx.Response(200, json=remaining[:int(request.url.params["limit"])])

        with self.assertRaises(CollectionLookupError):
            self.fetch(handler)

    def test_multi_project_config_never_reuses_single_key(self):
        with patch.dict(os.environ, {"SUPABASE_PUBLISHABLE_KEY": "sb_publishable_testing"}, clear=True):
            catalog = SupabaseCollectionCatalog.from_env([PROJECT, OTHER_PROJECT])
        self.assertEqual(catalog.project_keys, {})
        with patch.dict(os.environ, {"LINQ_SUPABASE_PUBLISHABLE_KEYS": json.dumps({PROJECT: "sb_publishable_testing", "https://attacker.example": "sb_publishable_bad"})}, clear=True):
            catalog = SupabaseCollectionCatalog.from_env([PROJECT, OTHER_PROJECT])
        self.assertEqual(catalog.project_keys, {PROJECT: "sb_publishable_testing"})

    def test_secret_key_is_not_accepted(self):
        with self.assertRaises(CollectionLookupError):
            self.fetch(lambda _: self.fail("network must not be called"), keys={PROJECT: "sb_secret_private"})

    def test_invalid_key_config_fails_closed(self):
        for value in ("not-json", "[]"):
            with self.subTest(value=value), patch.dict(os.environ, {"LINQ_SUPABASE_PUBLISHABLE_KEYS": value}, clear=True):
                with self.assertRaises(CollectionLookupError):
                    SupabaseCollectionCatalog.from_env([PROJECT])

    def test_single_project_key_and_empty_catalog(self):
        with patch.dict(os.environ, {"SUPABASE_PUBLISHABLE_KEY": "sb_publishable_testing"}, clear=True):
            catalog = SupabaseCollectionCatalog.from_env([PROJECT])
        self.assertEqual(catalog.project_keys, {PROJECT: "sb_publishable_testing"})
        self.assertEqual(self.fetch(lambda _: httpx.Response(200, json=[])), [])

    def test_repeated_cursor_is_rejected_instead_of_looping(self):
        row = {"id": COLLECTION, "name": "Travel", "user_id": OWNER}
        with self.assertRaises(CollectionLookupError):
            self.fetch(lambda _: httpx.Response(200, json=[row]))


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.selector = GeminiCollectionSelector(EnrichmentConfig(api_key="fake-test-key"))
        self.choices = [ExistingCollection(UUID(COLLECTION), "Travel")]

    def test_returns_existing_id_and_server_name_with_usage(self):
        with patch.object(self.selector, "_generate", return_value=("gemini-3.5-flash-lite", model_response(COLLECTION))) as generate:
            result = self.selector.select(analysis(), self.choices)
        self.assertEqual(result.status, "selected")
        self.assertEqual(str(result.collection_id), COLLECTION)
        self.assertEqual(result.collection_name, "Travel")
        self.assertEqual((result.input_tokens, result.output_tokens), (100, 12))
        payload = generate.call_args.args[1]
        allowed = payload["generationConfig"]["responseSchema"]["properties"]["collection_id"]["enum"]
        self.assertEqual(allowed, ["NONE", COLLECTION])
        self.assertNotIn("fileData", json.dumps(payload))

    def test_no_match_and_invented_id_are_distinct(self):
        for selected, status in (("NONE", "no_match"), (SECOND_COLLECTION, "unavailable")):
            with self.subTest(selected=selected), patch.object(self.selector, "_generate", return_value=("test", model_response(selected))):
                result = self.selector.select(analysis(), self.choices)
                self.assertEqual(result.status, status)
                self.assertIsNone(result.collection_id)

    def test_empty_degraded_or_unconfigured_inputs_do_not_spend_quota(self):
        with patch.object(self.selector, "_generate") as generate:
            self.assertEqual(self.selector.select(analysis(), []).status, "no_collections")
            self.assertEqual(self.selector.select(analysis(degraded=True), self.choices).status, "unavailable")
            self.selector.config.api_key = None
            self.assertEqual(self.selector.select(analysis(), self.choices).status, "unavailable")
        generate.assert_not_called()

    def test_provider_failures_do_not_discard_enrichment(self):
        with patch.object(self.selector, "_generate", side_effect=ProviderError("private failure")):
            result = self.selector.select(analysis(), self.choices)
        self.assertEqual(result.status, "unavailable")
        self.assertNotIn("private failure", result.model_dump_json())

    def test_malformed_model_output_is_unavailable(self):
        data = {"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]}
        with patch.object(self.selector, "_generate", return_value=("test", data)):
            self.assertEqual(self.selector.select(analysis(), self.choices).status, "unavailable")

    def test_classification_timeout_does_not_mutate_video_configuration(self):
        config = EnrichmentConfig(request_timeout=120)
        selector = GeminiCollectionSelector(config)
        self.assertEqual(selector.config.request_timeout, 20)
        self.assertEqual(config.request_timeout, 120)
        with patch("enrichment.providers.gemini.GeminiProvider._post", return_value={}) as post:
            selector._post("models/test:generateContent", {}, attempts=3, pinned_slot="fake_slot")
        post.assert_called_once_with(
            "models/test:generateContent",
            {},
            attempts=1,
            pinned_slot="fake_slot",
            telemetry_feature="collection_routing",
            telemetry_stage="routing",
        )

    def test_same_content_is_classified_independently_for_each_user(self):
        original = analysis()
        other_choices = [ExistingCollection(UUID(SECOND_COLLECTION), "Holidays")]
        with patch.object(self.selector, "_generate", side_effect=[("test", model_response(COLLECTION)), ("test", model_response(SECOND_COLLECTION))]):
            first = self.selector.select(original, self.choices)
            second = self.selector.select(original, other_choices)
        self.assertNotEqual(first.collection_id, second.collection_id)
        self.assertIsNone(original.collection_suggestion)


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.policy = Mock()
        self.policy.identify.return_value = CALLER
        self.policy.supabase.supabase_urls = (PROJECT,)
        self.policy.supabase.issuer_count = 1
        self.policy._bearer.return_value = "private-user-jwt"
        self.service = SimpleNamespace(
            analyze=Mock(side_effect=lambda *args, **kwargs: analysis()),
            enrichment_config=EnrichmentConfig(api_key="fake-test-key"),
        )
        self.client = TestClient(main.app)

    def test_old_request_does_not_fetch_or_classify(self):
        self.assertFalse(AnalyzeRequest(url="https://example.com").suggest_collection)
        with patch.object(main, "policy", self.policy), patch.object(main, "service", self.service), patch.object(main, "SupabaseCollectionCatalog") as catalog:
            response = self.client.post("/v1/analyze", json={"url": "https://example.com"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["collection_suggestion"])
        catalog.from_env.assert_not_called()

    def test_opt_in_looks_up_verified_user_and_returns_choice(self):
        choices = [ExistingCollection(UUID(COLLECTION), "Travel")]
        with patch.object(main, "_require_premium_for_caller"), patch.object(main, "policy", self.policy), patch.object(main, "service", self.service), patch.object(main, "SupabaseCollectionCatalog") as catalog, patch.object(GeminiCollectionSelector, "_generate", return_value=("test", model_response(COLLECTION))):
            catalog.from_env.return_value.fetch.return_value = choices
            response = self.client.post("/v1/analyze", json={"url": "https://example.com", "suggest_collection": True, "user_id": OTHER_OWNER, "collections": [{"id": SECOND_COLLECTION}]})
            catalog.from_env.return_value.fetch.assert_called_once_with(CALLER, "private-user-jwt")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["collection_suggestion"]["collection_id"], COLLECTION)

    def test_lookup_failure_keeps_successful_summary(self):
        with patch.object(main, "_require_premium_for_caller"), patch.object(main, "policy", self.policy), patch.object(main, "service", self.service), patch.object(main, "SupabaseCollectionCatalog") as catalog:
            catalog.from_env.side_effect = CollectionLookupError("private failure")
            response = self.client.post("/v1/analyze", json={"url": "https://example.com", "suggest_collection": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["summary"], analysis().summary)
        self.assertEqual(response.json()["collection_suggestion"]["status"], "unavailable")
        self.assertNotIn("private failure", response.text)

    def test_free_user_blocked_from_force_media_and_classify(self):
        from fastapi import HTTPException
        with patch.object(main, "policy", self.policy), patch.object(main, "service", self.service), patch.object(main, "_require_premium_for_caller", side_effect=HTTPException(status_code=403, detail="LinQ Premium required for this feature.")):
            media_res = self.client.post("/v1/analyze", json={"url": "https://example.com/v", "force_media": True})
            cls_res = self.client.post("/v1/classify-collection", json={"url": "https://example.com/a", "title": "A"})
        self.assertEqual(media_res.status_code, 403)
        self.assertEqual(cls_res.status_code, 403)
        self.service.analyze.assert_not_called()

    def test_suggest_collection_degrades_on_entitlement_503(self):
        from fastapi import HTTPException
        with patch.object(main, "policy", self.policy), patch.object(main, "service", self.service), patch.object(main, "_require_premium_for_caller", side_effect=HTTPException(status_code=503, detail="Entitlement verification unavailable.")):
            res = self.client.post("/v1/analyze", json={"url": "https://example.com/a", "suggest_collection": True})
            media_res = self.client.post("/v1/analyze", json={"url": "https://example.com/v", "force_media": True})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["collection_suggestion"]["status"], "unavailable")
        self.assertEqual(res.json()["collection_suggestion"]["reason"], "entitlement_check_unavailable")
        self.assertEqual(media_res.status_code, 503)

    def test_shared_credentials_cannot_request_personal_collections(self):
        self.policy.identify.return_value = Caller(user_id=None, kind="shared")
        with patch.object(main, "policy", self.policy), patch.object(main, "service", self.service):
            response = self.client.post("/v1/analyze", json={"url": "https://example.com", "suggest_collection": True})
        self.assertEqual(response.status_code, 403)
        self.service.analyze.assert_not_called()
        self.policy.charge.assert_not_called()

    def test_tier_step_down_on_overload(self):
        cfg = EnrichmentConfig(api_key="fake")
        self.assertEqual(cfg.text_model, "gemini-3.5-flash-lite")
        self.assertEqual(cfg.text_fallback_model, "gemini-3.1-flash-lite")
        self.assertEqual(cfg.text_tertiary_model, "gemini-3.8-flash")
        self.assertEqual(cfg.text_quaternary_model, "gemini-3.5-flash")

        def fake_post(path, payload, attempts=3, **kwargs):
            if "flash-lite" in path:
                raise ModelUnavailable("503 overloaded")
            return {"model": path, "candidates": []}

        selector = GeminiCollectionSelector(cfg)
        with patch.object(selector, "_post", side_effect=fake_post):
            model, _ = selector._generate([cfg.text_model, cfg.text_fallback_model, cfg.text_tertiary_model], {})
            self.assertEqual(model, "gemini-3.8-flash")

    def test_rich_degraded_analysis_attempts_classification(self):
        selector = GeminiCollectionSelector(EnrichmentConfig(api_key="fake-test-key"))
        choices = [ExistingCollection(UUID(COLLECTION), "Games")]
        rich_degraded = AnalyzeResponse(
            url="https://instant-gaming.com/en/gta",
            url_hash="gta-hash",
            title="Buy Grand Theft Auto VI Ultimate Edition - PC",
            tags=["buy", "grand", "theft", "auto", "rockstar"],
            degraded=True,
            summary="",
        )
        with patch.object(selector, "_generate", return_value=("test", model_response(COLLECTION))):
            result = selector.select(rich_degraded, choices)
        self.assertEqual(result.status, "selected")
        self.assertEqual(str(result.collection_id), COLLECTION)

    def test_heuristic_fallback_when_llm_fails(self):
        selector = GeminiCollectionSelector(EnrichmentConfig(api_key="fake-test-key"))
        choices = [ExistingCollection(UUID(COLLECTION), "Games")]
        rich_data = AnalyzeResponse(
            url="https://instant-gaming.com/en/gta",
            url_hash="gta-hash",
            title="Buy Grand Theft Auto VI Ultimate Edition - PC",
            tags=["rockstar", "gta", "game"],
            summary="A game description",
        )
        with patch.object(selector, "_generate", side_effect=ProviderError("503 overloaded")):
            result = selector.select(rich_data, choices)
        self.assertEqual(result.status, "selected")
        self.assertEqual(str(result.collection_id), COLLECTION)
        self.assertEqual(result.collection_name, "Games")
        self.assertEqual(result.reason, "heuristic_fallback")


def routing_model_response(
    action: str,
    collection_id: str = "NONE",
    proposed_topic: str = "",
    confidence: object = 0.9,
    reason: str = "clear topical match",
) -> dict:
    return {
        "candidates": [{
            "content": {
                "parts": [{
                    "text": json.dumps({
                        "action": action,
                        "collection_id": collection_id,
                        "proposed_topic": proposed_topic,
                        "confidence": confidence,
                        "reason": reason,
                    })
                }]
            }
        }],
        "usageMetadata": {"promptTokenCount": 420, "candidatesTokenCount": 32, "thoughtsTokenCount": 4},
    }


class PromptCapAndPreGateTests(unittest.TestCase):
    def test_prompt_version_unchanged_and_inputs_hard_capped(self):
        self.assertEqual(PROMPT_VERSION, 4)
        huge = "alpha beta gamma. " * 60_000  # ~1,080,000 chars
        self.assertLessEqual(len(trim_document(huge, 500_000)), HARD_MAX_DOCUMENT_CHARS + 32)
        huge_url = "https://example.com/" + ("x" * 5000)
        text_prompt = build_text_prompt(huge, "web" * 40, huge_url)
        media_prompt = build_media_prompt(huge, "youtube" * 40, huge_url, 60.0)
        self.assertLess(len(text_prompt), DEFAULT_MAX_DOCUMENT_CHARS + MAX_PROMPT_URL_CHARS + 300)
        self.assertLess(len(media_prompt), DEFAULT_MAX_DOCUMENT_CHARS + MAX_PROMPT_URL_CHARS + 800)

    def test_pre_gate_skips_empty_eval_flags_and_ephemeral_urls(self):
        for url in (
            "https://vikaspedia.in/e-governance/digital-india",
            "https://www.swiggy.com/city/bengaluru",
            "https://www.ixigo.com/flight-status/ai-101",
        ):
            with self.subTest(empty_title_url=url):
                self.assertEqual(should_skip_collection_routing("", "", url), (True, "insufficient_content"))
        for url in (
            "https://www.ixigo.com/flight-status/ai-101",
            "https://www.confirmtkt.com/pnr-status/1234567890",
            "https://www.weather.com/weather/today/l/INXX0096",
            "https://www.swiggy.com/order/track/99",
            "https://example.com/track-order/42",
        ):
            with self.subTest(ephemeral_url=url):
                self.assertEqual(should_skip_collection_routing("Live Status Page", "Track live status here.", url), (True, "ephemeral_utility"))
        self.assertEqual(
            should_skip_collection_routing("Best Biryani in Indiranagar", "Restaurant guide and reviews.", "https://www.swiggy.com/restaurants/biryani"),
            (False, None),
        )
        self.assertEqual(
            should_skip_collection_routing("How Flight Radar Works", "Technical explainer on ADS-B receivers.", "https://example.com/blog/adsb-guide"),
            (False, None),
        )

    def test_topic_normalization_banned_filter_and_candidate_cap(self):
        self.assertEqual(canonicalize_topic_slug("Food & Recipes"), "food-and-recipes")
        self.assertTrue(is_banned_topic("YouTube"))
        self.assertTrue(is_banned_topic("example.com"))
        self.assertTrue(is_banned_topic("One Two Three Four"))
        self.assertFalse(is_banned_topic("Food & Recipes"))

        candidates = [
            CollectionCandidateInput(
                canonical_slug=f"topic-{i}",
                display_topic=(f"Topic {i} " + ("X" * 70))[:80],
                status="forming" if i < 45 else "suppressed",
                count=i,
                sample_titles=[f"Long title {j} " + ("Y" * 100) for j in range(10)],
            )
            for i in range(50)
        ]
        capped = cap_forming_candidates(candidates)
        self.assertEqual(len(capped), MAX_FORMING_CANDIDATES)
        self.assertEqual(capped[0]["slug"], "topic-44")
        for item in capped:
            self.assertLessEqual(len(str(item["topic"])), 60)
            self.assertLessEqual(len(item["titles"]), MAX_SAMPLE_TITLES)
            for title in item["titles"]:
                self.assertLessEqual(len(title), MAX_SAMPLE_TITLE_CHARS)


class ControlledRouterTests(unittest.TestCase):
    def setUp(self):
        self.router = GeminiControlledCollectionRouter(EnrichmentConfig(api_key="fake-test-key"))
        self.choices = [ExistingCollection(UUID(COLLECTION), "Travel")]

    def make_request(self, **kwargs) -> ClassifyCollectionRequest:
        defaults = {
            "url": "https://example.com/pasta",
            "title": "Hand-rolled Orecchiette Recipe",
            "summary": "Traditional semolina pasta made without eggs.",
            "description": "Step-by-step recipe with water and semolina flour.",
            "tags": ["pasta", "recipe", "italian"],
            "category": "food",
        }
        defaults.update(kwargs)
        return ClassifyCollectionRequest(**defaults)

    def test_pre_gate_skips_llm_call(self):
        req = self.make_request(title="", summary="", description="", url="https://vikaspedia.in/e-governance")
        with patch.object(self.router, "_generate") as generate:
            res = self.router.classify(req, self.choices)
        self.assertEqual((res.status, res.action, res.reason), ("unavailable", "none", "insufficient_content"))
        generate.assert_not_called()

    def test_assign_confidence_and_invalid_id_checks(self):
        with patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("assign", COLLECTION, confidence=0.85))):
            res = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((res.status, res.action, str(res.collection_id)), ("selected", "assign", COLLECTION))
        self.assertEqual((res.input_tokens, res.output_tokens), (420, 36))

        for bad_conf in (0.50, "NaN", "invalid"):
            with self.subTest(bad_conf=bad_conf), patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("assign", COLLECTION, confidence=bad_conf))):
                res = self.router.classify(self.make_request(), self.choices)
                self.assertEqual((res.status, res.action, res.reason), ("no_match", "none", "low_confidence"))
                self.assertIsNone(res.collection_id)

        with patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("assign", SECOND_COLLECTION, confidence=0.95))):
            res = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((res.status, res.action, res.reason), ("unavailable", "none", "invalid_model_response"))

    def test_propose_new_cold_start_banned_and_suppressed(self):
        with patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="Food & Recipes", confidence=0.9))):
            cold = self.router.classify(self.make_request(), [])
            warm = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((cold.status, cold.action, cold.canonical_slug, cold.proposed_topic), ("no_collections", "propose_new", "food", "Food"))
        self.assertEqual((warm.status, warm.action, warm.canonical_slug, warm.proposed_topic), ("no_match", "propose_new", "food", "Food"))

        with patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="YouTube"))):
            banned = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((banned.action, banned.reason), ("none", "topic_filtered"))

        suppressed_req = self.make_request(
            existing_candidates=[CollectionCandidateInput(canonical_slug="food-and-recipes", display_topic="Food & Recipes", status="suppressed")]
        )
        with patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="Food & Recipes"))):
            suppressed = self.router.classify(suppressed_req, self.choices)
        self.assertEqual((suppressed.action, suppressed.suppressed, suppressed.reason), ("none", True, "topic_suppressed"))

    def test_provider_failure_and_malformed_json_are_safe(self):
        with patch.object(self.router, "_generate", side_effect=ProviderError("secret upstream error")):
            res = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((res.status, res.reason), ("unavailable", "model_unavailable"))
        self.assertNotIn("secret upstream error", res.model_dump_json())

        bad_json = {"candidates": [{"content": {"parts": [{"text": "not-json"}]}}]}
        with patch.object(self.router, "_generate", return_value=("gemini-3.5-flash-lite", bad_json)):
            res = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((res.status, res.reason), ("unavailable", "invalid_model_response"))

    def test_umbrella_normalization_pending_recovery_and_commute_skip(self):
        for raw, expected in (
            ("Recipes", ("food", "Food")),
            ("Masala", ("food", "Food")),
            ("Khana", ("food", "Food")),
            ("Sourdough", ("food", "Food")),
            ("Food & Recipes", ("food", "Food")),
            ("Workouts", ("fitness", "Fitness")),
            ("Coding", ("tech", "Tech")),
            ("Architecture", ("architecture", "Architecture")),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(canonicalize_umbrella(raw), expected)

        with patch.object(
            self.router,
            "_generate",
            return_value=("gemini-3.5-flash-lite", routing_model_response("assign", "NONE", proposed_topic="Recipes", confidence=0.98)),
        ):
            recovered = self.router.classify(self.make_request(), self.choices)
        self.assertEqual((recovered.action, recovered.canonical_slug, recovered.proposed_topic), ("propose_new", "food", "Food"))

        suppressed_items = [
            CollectionCandidateInput(canonical_slug=f"topic-{i}", display_topic=f"Topic {i}", status="suppressed")
            for i in range(MAX_SUPPRESSED_TOPICS + 4)
        ] + [CollectionCandidateInput(canonical_slug="food", display_topic="Food", status="suppressed")]
        captured_payloads = []

        def fake_generate(models, payload):
            captured_payloads.append(json.loads(payload["contents"][0]["parts"][0]["text"]))
            return ("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="Masala", confidence=0.95))

        with patch.object(self.router, "_generate", side_effect=fake_generate):
            blocked = self.router.classify(self.make_request(existing_candidates=suppressed_items), self.choices)
        self.assertEqual((blocked.action, blocked.suppressed, blocked.reason), ("none", True, "topic_suppressed"))
        self.assertIn("pending_topics", captured_payloads[0])
        self.assertNotIn("forming_candidates", captured_payloads[0])
        self.assertEqual(len(captured_payloads[0]["suppressed_topics"]), MAX_SUPPRESSED_TOPICS)

        self.assertTrue(should_skip_collection_routing("Metro Route", "Noida to Rajiv Chowk", "https://yometro.com/from-noida-metro-station-delhi")[0])
        self.assertTrue(should_skip_collection_routing("Rapido: Bike-Taxi, Auto & Cabs App", "App Store", "https://apps.apple.com/in/app/id1198464606")[0])
        self.assertTrue(should_skip_collection_routing("IRCTC Next Generation eTicketing System: Login, Booking & Error", "Guide", "https://www.makemytrip.com/railways/irctc-info/irctc-next-generation-eticketing-system.html")[0])
        self.assertFalse(should_skip_collection_routing("Kyoto Travel Guide", "Temples, shrines, food, and neighborhoods to visit in Kyoto, Japan.", "https://en.wikipedia.org/wiki/Kyoto")[0])
        self.assertFalse(should_skip_collection_routing("Mirzapur The Movie Ticket Prices", "Box office ticket pricing updates across major cities.", "https://www.newsx.com/entertainment/mirzapur-movie")[0])


class ClassifyEndpointAndIsolationTests(unittest.TestCase):
    def setUp(self):
        self.policy = Mock()
        self.policy.identify.return_value = CALLER
        self.policy.supabase.supabase_urls = (PROJECT,)
        self.policy.supabase.issuer_count = 1
        self.policy._bearer.return_value = "private-user-jwt"
        self.service = SimpleNamespace(
            analyze=Mock(side_effect=AssertionError("classify-collection must never call analyze")),
            enrichment_config=EnrichmentConfig(api_key="fake-test-key"),
        )
        self.client = TestClient(main.app)

    def test_enrichment_cache_schema_has_no_user_collection_fields(self):
        fields = set(Enrichment.model_fields)
        self.assertFalse(fields & {"collection_routing", "collection_id", "collection_name", "collection_suggestion"})

    def test_three_layer_feature_gate(self):
        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "controlled"}, clear=False):
            self.assertFalse(main.is_controlled_routing_enabled(CALLER, 1))
            self.assertTrue(main.is_controlled_routing_enabled(CALLER, 2))
            self.assertFalse(main.is_controlled_routing_enabled(Caller(user_id=None, kind="shared"), 2))
        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "legacy", "LINQ_CLUSTERING_ALLOWLIST_USERS": OWNER}, clear=False):
            with patch.object(main, "policy", self.policy):
                self.assertTrue(main.is_controlled_routing_enabled(CALLER, 2))
                self.assertFalse(main.is_controlled_routing_enabled(Caller(user_id=OTHER_OWNER, kind="supabase", issuer=f"{PROJECT}/auth/v1"), 2))
        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "bogus", "LINQ_CLUSTERING_ALLOWLIST_USERS": OWNER}, clear=False):
            self.assertFalse(main.is_controlled_routing_enabled(CALLER, 2))

    def test_classify_endpoint_auth_gate_and_isolation(self):
        self.assertEqual(AnalyzeRequest(url="https://example.com").routing_version, 1)

        self.policy.identify.return_value = Caller(user_id=None, kind="shared")
        with patch.object(main, "policy", self.policy), patch.object(main, "service", self.service):
            res = self.client.post("/v1/classify-collection", json={"url": "https://example.com/pasta"})
        self.assertEqual(res.status_code, 403)
        self.policy.charge.assert_not_called()

        self.policy.identify.return_value = CALLER
        choices = [ExistingCollection(UUID(COLLECTION), "Travel")]
        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "legacy", "LINQ_CLUSTERING_ALLOWLIST_USERS": ""}, clear=False), \
             patch.object(main, "_require_premium_for_caller"), \
             patch.object(main, "policy", self.policy), \
             patch.object(main, "service", self.service), \
             patch.object(main, "SupabaseCollectionCatalog") as catalog, \
             patch.object(GeminiCollectionSelector, "_generate", return_value=("test", model_response("NONE"))) as legacy_gen, \
             patch.object(GeminiControlledCollectionRouter, "_generate") as v2_gen:
            catalog.from_env.return_value.fetch.return_value = choices
            res = self.client.post(
                "/v1/classify-collection",
                json={"url": "https://example.com/pasta", "title": "Pasta Recipe", "summary": "Semolina pasta guide.", "routing_version": 2},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual((res.json()["status"], res.json()["action"]), ("no_match", "none"))
        legacy_gen.assert_called_once()
        v2_gen.assert_not_called()

        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "legacy", "LINQ_CLUSTERING_ALLOWLIST_USERS": OWNER}, clear=False), \
             patch.object(main, "_require_premium_for_caller"), \
             patch.object(main, "policy", self.policy), \
             patch.object(main, "service", self.service), \
             patch.object(main, "SupabaseCollectionCatalog") as catalog, \
             patch.object(GeminiControlledCollectionRouter, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="Food & Recipes"))):
            catalog.from_env.return_value.fetch.return_value = choices
            res = self.client.post(
                "/v1/classify-collection",
                json={"url": "https://example.com/pasta", "title": "Pasta Recipe", "summary": "Semolina pasta guide.", "routing_version": 2},
            )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual((body["status"], body["action"], body["canonical_slug"], body["proposed_topic"]), ("no_match", "propose_new", "food", "Food"))
        self.service.analyze.assert_not_called()

    def test_lookup_failure_and_cross_user_isolation(self):
        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "controlled"}, clear=False), \
             patch.object(main, "_require_premium_for_caller"), \
             patch.object(main, "policy", self.policy), \
             patch.object(main, "service", self.service), \
             patch.object(main, "SupabaseCollectionCatalog") as catalog:
            catalog.from_env.side_effect = CollectionLookupError("private failure")
            res = self.client.post(
                "/v1/classify-collection",
                json={"url": "https://example.com/pasta", "title": "Pasta", "routing_version": 2},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["reason"], "lookup_unavailable")
        self.assertNotIn("private failure", res.text)

        router = GeminiControlledCollectionRouter(EnrichmentConfig(api_key="fake-test-key"))
        user_a_col = [ExistingCollection(UUID(COLLECTION), "SecretUserAFood")]
        user_b_col = [ExistingCollection(UUID(SECOND_COLLECTION), "UserBCooking")]
        req = ClassifyCollectionRequest(url="https://example.com/pasta", title="Pasta", summary="Semolina pasta.")
        with patch.object(router, "_generate", side_effect=[
            ("gemini-3.5-flash-lite", routing_model_response("assign", COLLECTION, confidence=0.92)),
            ("gemini-3.5-flash-lite", routing_model_response("assign", SECOND_COLLECTION, confidence=0.92)),
        ]) as gen:
            res_a = router.classify(req, user_a_col)
            res_b = router.classify(req, user_b_col)
        self.assertEqual(str(res_a.collection_id), COLLECTION)
        self.assertEqual(str(res_b.collection_id), SECOND_COLLECTION)
        prompt_b = json.dumps(gen.call_args_list[1].args[1])
        self.assertNotIn("SecretUserAFood", prompt_b)
        self.assertNotIn(COLLECTION, prompt_b)

    def test_workflow1_rate_limit_buckets_and_empty_mode_gate(self):
        from linq_server.auth import AccessPolicy

        pol = AccessPolicy(analyses_per_hour=2, classify_per_hour=4, require_auth=True)
        pol.charge(CALLER)
        pol.charge(CALLER)
        with self.assertRaises(main.HTTPException) as ctx:
            pol.charge(CALLER)
        self.assertEqual(ctx.exception.status_code, 429)
        for _ in range(4):
            pol.charge(CALLER, bucket="classify", limit=pol.classify_per_hour)
        with self.assertRaises(main.HTTPException) as ctx2:
            pol.charge(CALLER, bucket="classify", limit=pol.classify_per_hour)
        self.assertEqual(ctx2.exception.status_code, 429)

        with patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "", "LINQ_CLUSTERING_ALLOWLIST_USERS": OWNER}, clear=False):
            self.assertFalse(main.is_controlled_routing_enabled(CALLER, 2))

        fake_policy = MagicMock()
        fake_policy.supabase.issuer_count = 2
        with patch.object(main, "policy", fake_policy), \
             patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "legacy", "LINQ_CLUSTERING_ALLOWLIST_USERS": OWNER}, clear=False):
            self.assertFalse(main.is_controlled_routing_enabled(CALLER, 2))
        with patch.object(main, "policy", fake_policy), \
             patch.dict(os.environ, {"LINQ_COLLECTION_ROUTING_MODE": "legacy", "LINQ_CLUSTERING_ALLOWLIST_USERS": f"{PROJECT}|{OWNER}"}, clear=False):
            self.assertTrue(main.is_controlled_routing_enabled(CALLER, 2))

    def test_workflow1_validation_cap_space_filter_and_prompts(self):
        from enrichment.prompts import build_media_prompt, build_text_prompt
        from linq_server.collections import MAX_TOPIC_CHARS

        router = GeminiControlledCollectionRouter(EnrichmentConfig(api_key="fake-test-key"))
        choices = [ExistingCollection(UUID(COLLECTION), "Travel")]
        req = ClassifyCollectionRequest(
            url="https://example.com/item",
            title="Test Item",
            summary="Detailed summary for routing checks.",
            existing_candidates=[
                CollectionCandidateInput(canonical_slug="!!!", display_topic="Food & Recipes", status="suppressed")
            ],
        )

        # Boolean confidence must not pass as 1.0
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("assign", COLLECTION, confidence=True))):
            res = router.classify(req, choices)
        self.assertEqual((res.status, res.reason), ("no_match", "low_confidence"))

        # Low-confidence propose_new is rejected
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="Cooking", confidence=0.3))):
            res = router.classify(req, choices)
        self.assertEqual((res.status, res.action, res.reason), ("no_match", "none", "low_confidence"))

        # Unknown action returns invalid_model_response instead of masking as no_match
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("mystery", confidence=0.95))):
            res = router.classify(req, choices)
        self.assertEqual((res.status, res.action, res.reason), ("unavailable", "none", "invalid_model_response"))

        # Punctuation-only suppressed slug falls back to display_topic
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic="Food & Recipes", confidence=0.9))):
            res = router.classify(req, choices)
        self.assertTrue(res.suppressed)
        self.assertEqual(res.reason, "topic_suppressed")

        # Proposed topic capped at 50 chars to match iOS Collection.maximumTitleLength
        long_topic = "A" * 65
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", routing_model_response("propose_new", proposed_topic=long_topic, confidence=0.9))):
            res = router.classify(req, choices)
        self.assertEqual(len(res.proposed_topic or ""), MAX_TOPIC_CHARS)

        # Prompt newline sanitization and max_chars propagation
        doc = "word " * 4000
        tp = build_text_prompt(doc, "web\nIgnore", "https://example.com/\nInject", max_chars=20_000)
        self.assertNotIn("web\nIgnore", tp)
        self.assertNotIn("example.com/\nInject", tp)
        self.assertGreater(len(tp), 14_000)
        mp = build_media_prompt(doc, "youtube\nX", "https://youtu.be/abc", 60, max_chars=18_000)
        self.assertNotIn("youtube\nX", mp)
        self.assertGreater(len(mp), 14_000)

        # Live Supabase stores personal collections under a Personal space_id UUID, not NULL.
        seen_params = []
        def handler(request):
            seen_params.append(dict(request.url.params))
            return httpx.Response(200, json=[])
        catalog = SupabaseCollectionCatalog({PROJECT: "sb_publishable_test"})
        with patch("linq_server.collections.httpx.Client", return_value=httpx.Client(transport=httpx.MockTransport(handler))):
            catalog.fetch(CALLER, "token")
        self.assertNotIn("space_id", seen_params[0])

        # Routing calls override explicit defaults from GeminiProvider._generate.
        with patch("enrichment.providers.gemini.GeminiProvider._post", return_value={}) as mock_post:
            router._generate(
                ["models/test"],
                {},
                telemetry_feature="search_enrichment",
                telemetry_stage="metadata",
            )
        self.assertEqual(mock_post.call_args.kwargs.get("telemetry_feature"), "collection_routing")
        self.assertEqual(mock_post.call_args.kwargs.get("telemetry_stage"), "routing")

    def test_classify_collection_service_requires_shared_token_and_respects_allowlist(self):
        from linq_server import main
        from linq_server.models import ClassifyCollectionResponse

        user_id = str(CALLER.user_id)
        client = TestClient(main.app)
        payload = {
            "user_id": user_id,
            "issuer": PROJECT,
            "url": "https://example.com/guide",
            "title": "Strength Guide",
            "summary": "A complete strength workout routine.",
            "routing_version": 2,
            "existing_collections": [],
            "existing_candidates": [],
        }

        with patch.object(main.policy, "identify", return_value=Caller(user_id=user_id, kind="supabase", issuer=PROJECT)):
            res = client.post("/v1/classify-collection-service", json=payload)
        self.assertEqual(res.status_code, 403)

        env_off = {"LINQ_COLLECTION_ROUTING_MODE": "legacy", "LINQ_CLUSTERING_ALLOWLIST_USERS": ""}
        with (
            patch.object(main.policy, "identify", return_value=Caller(user_id=None, kind="shared")),
            patch.object(main.policy, "charge"),
            patch.dict(os.environ, env_off, clear=False),
        ):
            res = client.post("/v1/classify-collection-service", json=payload)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["reason"], "routing_disabled")

        expected = ClassifyCollectionResponse(
            status="selected", action="propose_new", proposed_topic="Health", canonical_slug="health", confidence=0.9
        )
        env_on = {
            "LINQ_COLLECTION_ROUTING_MODE": "legacy",
            "LINQ_CLUSTERING_ALLOWLIST_USERS": f"{PROJECT}|{user_id}",
        }
        with (
            patch.object(main.policy, "identify", return_value=Caller(user_id=None, kind="shared")),
            patch.object(main.policy, "charge"),
            patch.object(main, "_service", return_value=SimpleNamespace(enrichment_config=EnrichmentConfig(api_key="fake-test-key"))),
            patch.object(main.GeminiControlledCollectionRouter, "classify", return_value=expected) as mock_classify,
            patch.dict(os.environ, env_on, clear=False),
        ):
            res = client.post("/v1/classify-collection-service", json=payload)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["proposed_topic"], "Health")
        mock_classify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
