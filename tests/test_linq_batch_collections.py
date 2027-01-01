from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from pydantic import ValidationError

from enrichment.config import EnrichmentConfig
from enrichment.providers.base import ProviderError
from linq_server import main
from linq_server.batch_collections import (
    GeminiBatchCollectionRouter,
    _collect_suppressed,
    adaptive_thresholds,
    build_batch_plan,
    is_generic_collection_name,
    normalize_url_for_dedup,
    summarize_proposals_for_consolidation,
    update_running_proposals,
)
from linq_server.collections import should_skip_collection_routing
from linq_server.models import (
    BatchAssignment,
    BatchBookmarkInput,
    BatchClassifyChunkRequest,
    BatchClassifyChunkResponse,
    BatchExistingCollectionProfile,
    CollectionCandidateInput,
    ConsolidateDecision,
    ConsolidateTopicsRequest,
    ProposedTopicSummary,
)

OWNER = UUID("00000000-0000-0000-0000-000000000001")
ISSUER = "https://testing.supabase.co/auth/v1"
COL_TECH = UUID("00000000-0000-0000-0000-000000000010")
COL_LATER = UUID("00000000-0000-0000-0000-000000000020")


def _gemini_payload(obj: dict, *, finish_reason: str = "STOP", prompt_tokens: int = 500, out_tokens: int = 120) -> dict:
    return {
        "candidates": [{"finishReason": finish_reason, "content": {"parts": [{"text": json.dumps(obj)}]}}],
        "usageMetadata": {"promptTokenCount": prompt_tokens, "candidatesTokenCount": out_tokens, "thoughtsTokenCount": 0},
    }


def _config() -> EnrichmentConfig:
    return EnrichmentConfig(api_key="test-key")


def _bm(title: str, *, url: str | None = None, category: str = "software-engineering", tags=None, summary: str = "", description: str = "") -> BatchBookmarkInput:
    bid = uuid4()
    return BatchBookmarkInput(
        bookmark_id=bid,
        url=url or f"https://example.com/{bid}",
        title=title,
        category=category,
        tags=list(tags or ["swift", "ios"]),
        summary=summary or f"Summary about {title}.",
        description=description,
    )


class SecurityAndPreGateTests(unittest.TestCase):
    def test_model_override_allowlist_rejects_arbitrary_models(self):
        bm = _bm("Test")
        with self.assertRaises(ValidationError):
            BatchClassifyChunkRequest(
                user_id=OWNER, issuer=ISSUER, job_id="j", chunk_index=0,
                bookmarks=[bm], model_override="gemini-3.1-pro",
            )
        with self.assertRaises(ValidationError):
            BatchClassifyChunkRequest(
                user_id=OWNER, issuer=ISSUER, job_id="j", chunk_index=0,
                bookmarks=[bm], model_override="foo/../bar",
            )
        with self.assertRaises(ValidationError):
            ConsolidateTopicsRequest(
                user_id=OWNER, issuer=ISSUER, job_id="j",
                proposed_topics=[], model_override="evil-model",
            )
        ok = BatchClassifyChunkRequest(
            user_id=OWNER, issuer=ISSUER, job_id="j", chunk_index=0,
            bookmarks=[bm], model_override="gemini-3.5-flash-lite",
        )
        self.assertEqual(ok.model_override, "gemini-3.5-flash-lite")

    def test_bot_challenge_and_shell_pages_skipped(self):
        for title, url, desc in [
            ("Just a moment...", "https://example.com/a", "Wait"),
            ("Bloomberg - Are you a robot?", "https://www.bloomberg.com/news/1", "Please verify"),
            ("Checking your browser", "https://site.com/1", ""),
            ("Security Verification", "https://site.com/2", ""),
            ("Reddit - Prove your humanity", "https://reddit.com/r/x", ""),
            ("Welcome to Reddit", "https://old.reddit.com/login", ""),
            ("- YouTube", "https://youtube.com/watch?v=1", ""),
            ("nytimes.com", "https://www.nytimes.com/2026/a", ""),
            ("na | Substack", "https://x.substack.com/p/1", "short"),
        ]:
            skip, reason = should_skip_collection_routing(title, desc, url)
            self.assertTrue(skip, f"Expected skip for {title!r}")
            self.assertIn(reason, ("bot_or_shell_page", "insufficient_content", "ephemeral_utility"))
        # Legitimate titles mentioning YouTube/Reddit/Security Checklist remain eligible.
        skip_ok, _ = should_skip_collection_routing("Best YouTube Channels for Learning Rust", "Curated guide", "https://blog.example.com/rust")
        self.assertFalse(skip_ok)
        skip_sec, _ = should_skip_collection_routing("Kubernetes Security Checklist", "Production hardening tips", "https://k8s.example.com/sec")
        self.assertFalse(skip_sec)

    def test_url_dedup_exact_tracking_scheme_and_spa_hash(self):
        self.assertNotEqual(
            normalize_url_for_dedup("https://shop.example.com/item?size=large&site=us"),
            normalize_url_for_dedup("https://shop.example.com/item?size=small&site=india"),
        )
        self.assertNotEqual(
            normalize_url_for_dedup("https://api.example.com/logs?since=2024&refresh=1&sid=123"),
            normalize_url_for_dedup("https://api.example.com/logs?since=2026&refresh=0&sid=999"),
        )
        self.assertEqual(
            normalize_url_for_dedup("http://www.example.com/post/?utm_source=x&fbclid=abc&ref=home"),
            normalize_url_for_dedup("https://example.com/post"),
        )
        self.assertNotEqual(
            normalize_url_for_dedup("https://docs.example.com/#/auth"),
            normalize_url_for_dedup("https://docs.example.com/#/billing"),
        )


class AdaptiveThresholdTests(unittest.TestCase):
    def test_scales_across_library_sizes(self):
        self.assertEqual((adaptive_thresholds(25, 0).min_primary, adaptive_thresholds(25, 0).soft_cap), (3, 4))
        self.assertEqual((adaptive_thresholds(50, 0).min_primary, adaptive_thresholds(50, 0).soft_cap), (4, 6))
        self.assertEqual(adaptive_thresholds(100, 0).min_primary, 4)
        self.assertEqual(adaptive_thresholds(100, 4).min_primary, 5)
        self.assertEqual(adaptive_thresholds(500, 5).min_primary, 6)
        self.assertEqual(adaptive_thresholds(500, 5).soft_cap, 18)
        self.assertLessEqual(adaptive_thresholds(500, 5).hard_cap, 24)

    def test_generic_collection_detection(self):
        self.assertTrue(is_generic_collection_name("Read Later"))
        self.assertTrue(is_generic_collection_name("  saved  "))
        self.assertFalse(is_generic_collection_name("Design Systems"))


class BatchRouterValidationTests(unittest.TestCase):
    def test_validates_allowlist_quirk_generic_suppressed_missing_and_dup_input(self):
        bm_existing = _bm("Swift Concurrency Actors")
        bm_generic_low = _bm("Random Link", category="other", tags=["misc"])
        bm_generic_ok = _bm("Python Tip", category="tech", tags=["python"])
        bm_suppressed = _bm("Hyderabadi Biryani Recipe", category="food-cooking", tags=["biryani"])
        bm_quirk = _bm("Dune Movie Essay", category="entertainment", tags=["cinema"])
        bm_missing = _bm("Forgotten Item", category="science", tags=["space"])
        bm_eph = BatchBookmarkInput(
            bookmark_id=uuid4(),
            url="https://www.confirmtkt.com/pnr-status/999",
            title="PNR Status Check",
            summary="Live train tracker",
        )

        req = BatchClassifyChunkRequest(
            user_id=OWNER,
            issuer=ISSUER,
            job_id="job-1",
            chunk_index=0,
            existing_collections=[
                BatchExistingCollectionProfile(id=COL_TECH, name="Tech", bookmark_count=20, top_tags=["swift", "ios"]),
                BatchExistingCollectionProfile(id=COL_LATER, name="Read Later", bookmark_count=10, top_tags=["python"]),
            ],
            suppressed_topics=[CollectionCandidateInput(canonical_slug="food", display_topic="Food", status="suppressed")],
            bookmarks=[bm_existing, bm_existing, bm_generic_low, bm_generic_ok, bm_suppressed, bm_quirk, bm_missing, bm_eph],
        )

        model_out = {
            "items": [
                {"i": 0, "a": "existing", "ci": 0, "t": "", "c": 0.91},
                {"i": 1, "a": "existing", "ci": 1, "t": "", "c": 0.86},
                {"i": 2, "a": "existing", "ci": 1, "t": "", "c": 0.94},
                {"i": 3, "a": "proposed", "ci": -1, "t": "Biryani", "c": 0.95},
                {"i": 4, "a": "existing", "ci": -1, "t": "Movies", "c": 0.88},
                {"i": 0, "a": "none", "ci": -1, "t": "", "c": 0.1},
                {"i": 99, "a": "proposed", "ci": -1, "t": "Hallucinated", "c": 0.99},
            ]
        }

        router = GeminiBatchCollectionRouter(_config())
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", _gemini_payload(model_out))):
            res = router.classify_chunk(req)

        self.assertEqual(res.status, "ok")
        self.assertEqual(res.skipped_count, 1)
        self.assertEqual(res.missing_count, 1)
        self.assertEqual(res.duplicate_count, 1)
        self.assertEqual(res.duplicate_input_count, 1)
        by_id = {a.bookmark_id: a for a in res.assignments}
        self.assertEqual(by_id[bm_eph.bookmark_id].action, "skipped")
        self.assertEqual(by_id[bm_existing.bookmark_id].collection_id, COL_TECH)
        self.assertEqual(by_id[bm_generic_low.bookmark_id].action, "none")
        self.assertEqual(by_id[bm_generic_ok.bookmark_id].collection_id, COL_LATER)
        self.assertTrue(by_id[bm_suppressed.bookmark_id].suppressed)
        self.assertEqual(by_id[bm_quirk.bookmark_id].action, "assign_proposed")
        self.assertEqual(by_id[bm_quirk.bookmark_id].canonical_slug, "movies")
        self.assertEqual(by_id[bm_missing.bookmark_id].reason, "missing_in_response")

    def test_collect_suppressed_ignores_forming_and_handles_devanagari(self):
        slugs, topics = _collect_suppressed([
            CollectionCandidateInput(canonical_slug="food", display_topic="Food", status="forming"),
            CollectionCandidateInput(canonical_slug="खाना", display_topic="खाना", status="suppressed"),
        ])
        self.assertNotIn("food", slugs)
        self.assertIn("खाना", slugs)
        self.assertIn("खाना", topics)

    def test_classify_chunk_keeps_cost_on_json_error_and_unicode_topic(self):
        bm = _bm("घर का खाना रेसिपी", category="food-cooking", tags=["hindi"])
        req = BatchClassifyChunkRequest(user_id=OWNER, issuer=ISSUER, job_id="j-u", chunk_index=0, bookmarks=[bm])
        router = GeminiBatchCollectionRouter(_config())
        bad = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "{bad"}]}}], "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 50}}
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", bad)):
            res = router.classify_chunk(req)
        self.assertEqual(res.status, "unavailable")
        self.assertEqual(res.reason, "invalid_model_response")
        self.assertEqual(res.input_tokens, 400)
        self.assertGreater(res.cost_usd, 0.0)

        uni = {"items": [{"i": 0, "a": "proposed", "ci": -1, "t": "खाना", "c": 0.9}]}
        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", _gemini_payload(uni))):
            res_u = router.classify_chunk(req)
        self.assertEqual(res_u.assignments[0].canonical_slug, "खाना")

    def test_no_heuristic_fallback_on_provider_error(self):
        bm = _bm("SwiftUI Actors")
        req = BatchClassifyChunkRequest(user_id=OWNER, issuer=ISSUER, job_id="job-err", chunk_index=0, bookmarks=[bm])
        router = GeminiBatchCollectionRouter(_config())
        with patch.object(router, "_generate", side_effect=ProviderError("503")):
            res = router.classify_chunk(req)
        self.assertEqual(res.status, "unavailable")
        self.assertEqual(res.assignments, [])


class ConsolidateAndPlanTests(unittest.TestCase):
    def test_consolidate_blocks_generic_merges_collisions_handles_max_tokens_and_cost_unknown(self):
        req = ConsolidateTopicsRequest(
            user_id=OWNER,
            issuer=ISSUER,
            job_id="c-1",
            existing_collections=[
                BatchExistingCollectionProfile(id=COL_LATER, name="Read Later", is_generic_name=True, top_tags=["python"]),
                BatchExistingCollectionProfile(id=COL_TECH, name="Tech", top_tags=["software"]),
            ],
            proposed_topics=[
                ProposedTopicSummary(canonical_slug="pasta", display_topic="Pasta", count=2, sample_titles=["A"]),
                ProposedTopicSummary(canonical_slug="Pasta!", display_topic="Pasta", count=3, sample_titles=["B"]),
                ProposedTopicSummary(canonical_slug="ai-tools", display_topic="AI Tools", count=4, sample_titles=["LLM"]),
            ],
        )
        router = GeminiBatchCollectionRouter(_config())
        out = {
            "decisions": [
                {"source_slug": "pasta", "action": "map_existing", "target_collection_id": str(COL_LATER), "target_slug": "", "target_topic": "", "reason": "bad generic"},
                {"source_slug": "ai-tools", "action": "merge_proposed", "target_collection_id": "NONE", "target_slug": "tech", "target_topic": "Tech", "reason": "same"},
            ]
        }
        with patch.object(router, "_generate", return_value=("unpriced-test-model", _gemini_payload(out))):
            res = router.consolidate_topics(req)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.reason, "cost_unknown")
        by_src = {d.source_slug: d for d in res.decisions}
        # Generic mapping MUST be downgraded to 'keep'.
        self.assertEqual(by_src["pasta"].action, "keep")
        self.assertEqual(by_src["ai-tools"].target_slug, "tech")

        with patch.object(router, "_generate", return_value=("gemini-3.5-flash-lite", _gemini_payload(out, finish_reason="MAX_TOKENS"))):
            res_t = router.consolidate_topics(req)
        self.assertEqual(res_t.status, "unavailable")
        self.assertEqual(res_t.reason, "output_truncated")
        self.assertGreater(res_t.cost_usd, 0.0)

    def test_plan_generic_consolidation_cycle_labels_dedup_overflow_and_forming_candidates(self):
        # 1) Generic consolidation blocked even if decision tries forcing map_existing.
        pasta = [_bm(f"Pasta {i}", category="food-cooking", tags=["pasta"]) for i in range(4)]
        # 2) Suppressed duplicate URL never overwritten into Read Later.
        dup_a = _bm("Dup Link", url="https://example.com/same", category="other", tags=["python"])
        dup_b = _bm("Dup Link Copy", url="https://example.com/same?utm_source=x", category="food-cooking", tags=["biryani"])
        # 3) Cycle merge + native label preserved (ai-tools -> tech, tech kept -> label must be 'Tech', not 'Ai Tools').
        ai_bms = [_bm(f"AI {i}", category="ai-ml") for i in range(3)]
        tech_bms = [_bm(f"Tech {i}", category="software-engineering") for i in range(4)]
        # 4) Forming candidates: 2-link Travel (2/3) + 1-link Pets (1/3) MUST be saved in forming_candidates!
        travel_bms = [_bm("Kyoto", category="travel"), _bm("Goa", category="travel")]
        pet_bm = [_bm("Puppy Training", category="lifestyle")]
        # 5) Cycle a <-> b resolves deterministically to smallest slug 'alpha'.
        cyc_a = [_bm("A1"), _bm("A2"), _bm("A3")]
        cyc_b = [_bm("B1"), _bm("B2")]

        all_bms = pasta + [dup_a, dup_b] + ai_bms + tech_bms + travel_bms + pet_bm + cyc_a + cyc_b
        raw = [BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug="pasta", proposed_topic="Pasta", confidence=0.75) for b in pasta]
        raw += [
            BatchAssignment(bookmark_id=dup_a.bookmark_id, action="assign_existing", collection_id=COL_LATER, collection_name="Read Later", confidence=0.95),
            BatchAssignment(bookmark_id=dup_b.bookmark_id, action="none", reason="topic_suppressed", suppressed=True),
        ]
        raw += [BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug="ai-tools", proposed_topic="Ai Tools", confidence=0.9) for b in ai_bms]
        raw += [BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug="tech", proposed_topic="Tech", confidence=0.92) for b in tech_bms]
        raw += [BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug="travel", proposed_topic="Travel", confidence=0.86) for b in travel_bms]
        raw += [BatchAssignment(bookmark_id=pet_bm[0].bookmark_id, action="assign_proposed", canonical_slug="pets", proposed_topic="Pets", confidence=0.82)]
        raw += [BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug="beta", proposed_topic="Beta", confidence=0.85) for b in cyc_a]
        raw += [BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug="alpha", proposed_topic="Alpha", confidence=0.85) for b in cyc_b]

        decisions = [
            ConsolidateDecision(source_slug="pasta", action="map_existing", target_collection_id=COL_LATER),
            ConsolidateDecision(source_slug="ai-tools", action="merge_proposed", target_slug="tech"),
            ConsolidateDecision(source_slug="tech", action="keep"),
            ConsolidateDecision(source_slug="beta", action="merge_proposed", target_slug="alpha"),
            ConsolidateDecision(source_slug="alpha", action="merge_proposed", target_slug="beta"),
        ]
        plan = build_batch_plan(
            bookmarks=all_bms,
            raw_assignments=raw,
            existing_collections=[BatchExistingCollectionProfile(id=COL_LATER, name="Read Later", is_generic_name=True, top_tags=["python"])],
            consolidation_decisions=decisions,
            suppressed_topics=[CollectionCandidateInput(canonical_slug="food", display_topic="Food", status="suppressed")],
        )
        # Pasta was blocked from Read Later AND blocked as food? Wait: slug 'pasta' maps to food in umbrella, so it's suppressed!
        self.assertEqual(plan["existing_groups"], [{"collection_id": str(COL_LATER), "collection_name": "Read Later", "count": 1, "mean_confidence": 0.95, "bookmark_ids": [str(dup_a.bookmark_id)], "default_selected": True}])
        proposed_by_slug = {g["canonical_slug"]: g for g in plan["proposed_groups"]}
        self.assertEqual(proposed_by_slug["tech"]["display_topic"], "Tech")
        self.assertEqual(proposed_by_slug["tech"]["count"], 7)
        self.assertEqual(proposed_by_slug["alpha"]["count"], 5)
        # Single-save parity: forming_candidates retains Travel (2/3) AND Pets (1/3)!
        forming_by_slug = {c["canonical_slug"]: c for c in plan["forming_candidates"]}
        self.assertEqual(forming_by_slug["travel"]["count"], 2)
        self.assertEqual(forming_by_slug["pets"]["count"], 1)
        self.assertEqual(forming_by_slug["travel"]["status"], "forming")
        self.assertIn(str(travel_bms[0].bookmark_id), plan["unorganized_bookmark_ids"])

    def test_soft_cap_overflow_goes_to_more_ideas_not_unorganized(self):
        bms = []
        raw = []
        for idx, topic in enumerate(["food", "travel", "music", "books", "sports"]):
            for j in range(5):
                b = _bm(f"{topic} {j}", category="other")
                bms.append(b)
                raw.append(BatchAssignment(bookmark_id=b.bookmark_id, action="assign_proposed", canonical_slug=topic, proposed_topic=topic.title(), confidence=0.85))
        # N=25 -> soft_cap=4, hard_cap=6, min_primary=3; 5th cluster has conf=0.85 (<0.88 optional) -> MUST enter more_ideas!
        plan = build_batch_plan(bookmarks=bms, raw_assignments=raw, existing_collections=[])
        self.assertEqual(len(plan["proposed_groups"]), 4)
        self.assertEqual(len(plan["more_ideas"]), 1)
        self.assertEqual(plan["unorganized_count"], 0)

    def test_running_proposals_and_consolidation_summary(self):
        bm1, bm2 = _bm("Alpha"), _bm("Beta")
        proposals = {}
        updated = update_running_proposals(
            [
                BatchAssignment(bookmark_id=bm1.bookmark_id, action="assign_proposed", canonical_slug="tech", proposed_topic="Tech", confidence=0.9),
                BatchAssignment(bookmark_id=bm2.bookmark_id, action="assign_proposed", canonical_slug="tech", proposed_topic="Tech", confidence=0.88),
            ],
            {bm1.bookmark_id: "Alpha", bm2.bookmark_id: "Beta"},
            proposals,
        )
        self.assertEqual(updated[0].count, 2)
        summary = summarize_proposals_for_consolidation(
            [BatchAssignment(bookmark_id=bm1.bookmark_id, action="assign_proposed", canonical_slug="tech", proposed_topic="Tech", confidence=0.9)],
            {bm1.bookmark_id: "Alpha"},
        )
        self.assertEqual(summary[0].canonical_slug, "tech")


class BatchEndpointAuthTests(unittest.TestCase):
    def test_requires_shared_service_token_and_rejects_bad_model(self):
        client = TestClient(main.app)
        bm = _bm("Test Link")
        payload = {
            "user_id": str(OWNER),
            "issuer": ISSUER,
            "job_id": "job-auth",
            "chunk_index": 0,
            "bookmarks": [bm.model_dump(mode="json")],
        }
        fake_svc = type("Svc", (), {"enrichment_config": _config()})()
        with patch.object(main, "_service", return_value=fake_svc), patch.object(
            main.policy, "identify", return_value=main.Caller(user_id=str(OWNER), kind="supabase", issuer=ISSUER)
        ):
            self.assertEqual(client.post("/v1/classify-collection-batch", json=payload).status_code, 403)
            self.assertEqual(
                client.post(
                    "/v1/consolidate-collection-topics",
                    json={"user_id": str(OWNER), "issuer": ISSUER, "job_id": "j", "proposed_topics": []},
                ).status_code,
                403,
            )

        bad_payload = dict(payload, model_override="gemini-3.1-pro")
        with patch.object(main, "_service", return_value=fake_svc), patch.object(
            main.policy, "identify", return_value=main.Caller(user_id=None, kind="shared", issuer=None)
        ):
            self.assertEqual(client.post("/v1/classify-collection-batch", json=bad_payload).status_code, 422)

        with patch.object(main, "_service", return_value=fake_svc), patch.object(
            main.policy, "identify", return_value=main.Caller(user_id=None, kind="shared", issuer=None)
        ), patch.object(main.policy, "charge", return_value=None), patch.object(
            GeminiBatchCollectionRouter,
            "classify_chunk",
            return_value=BatchClassifyChunkResponse(status="ok", job_id="job-auth", chunk_index=0),
        ):
            r_ok = client.post("/v1/classify-collection-batch", json=payload)
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["status"], "ok")


class EvalSuiteDryRunTests(unittest.TestCase):
    def test_fixtures_and_scorer_invariants(self):
        eval_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "batch_collections_eval"
        if str(eval_dir) not in sys.path:
            sys.path.insert(0, str(eval_dir))
        import generate_fixtures
        import run_eval
        import scorer

        # Verify scorer catches leaks in more_ideas and handles all-NO_CLUSTER cleanly.
        dummy_bm = {"bookmark_id": "1", "expected_label": "NO_CLUSTER", "is_noise": True, "is_ephemeral": False}
        leak_plan = {"existing_groups": [], "proposed_groups": [], "more_ideas": [{"canonical_slug": "x", "bookmark_ids": ["1"], "count": 1}], "skipped_bookmark_ids": [], "unorganized_bookmark_ids": []}
        self.assertEqual(scorer.score_plan({"id": "t", "existing_collections": [], "suppressed_topics": [], "bookmarks": [dummy_bm]}, leak_plan)["noise_false_positive_rate"], 1.0)
        self.assertEqual(scorer.adjusted_rand_index(["NO_CLUSTER", "NO_CLUSTER"], ["NO_CLUSTER", "NO_CLUSTER"]), 1.0)

        scenarios = generate_fixtures.build_all()
        self.assertEqual(len(scenarios), 9)
        for name, fixture in scenarios.items():
            plan = run_eval._run_oracle_dry_run(fixture)
            metrics = scorer.score_plan(fixture, plan)
            self.assertEqual(metrics["invalid_or_missing_id_count"], 0, name)
            self.assertEqual(metrics["suppressed_leak_rate"], 0.0, name)
            self.assertEqual(metrics["micro_collection_rate"], 0.0, name)
            self.assertEqual(metrics["duplicate_proposed_topic_rate"], 0.0, name)


if __name__ == "__main__":
    unittest.main()
