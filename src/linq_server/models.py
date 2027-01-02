"""Request and response shapes for the LinQ service.

These are the contract the Swift client codes against, so they are written to be boring:
flat, explicitly typed, no polymorphism, and every field the app is expected to persist has
a direct counterpart in the LinQ SQLite schema.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALLOWED_BATCH_MODELS: frozenset[str] = frozenset({
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
})


class AnalyzeRequest(BaseModel):
    """What the app knows about a link at save time.

    Only `url` is required. Everything else is metadata the app already scraped on device,
    passed through so the server does not have to re-fetch the page — which matters because
    a logged-in iPhone can read an Instagram page that a datacenter IP cannot. These map
    onto the extraction cascade's client-payload tier.
    """

    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=4, max_length=2048)

    title: str | None = Field(default=None, max_length=512)
    caption: str | None = Field(default=None, max_length=10_000)
    description: str | None = Field(default=None, max_length=10_000)
    author: str | None = Field(default=None, max_length=256)
    keywords: list[str] = Field(default_factory=list, max_length=30)
    thumbnail_url: str | None = Field(default=None, max_length=2048)
    media_url: str | None = Field(default=None, max_length=2048)
    duration_s: float | None = Field(default=None, ge=0.0, le=86_400.0)

    # Full rendered DOM or plain innerText from a session-bearing WKWebView.
    # Passing on-device extracted text beats every server-side scraper and bypasses Cloudflare/CAPTCHAs.
    html: str | None = Field(default=None, max_length=200_000)
    article_text: str | None = Field(default=None, max_length=100_000)

    force_media: bool = Field(
        default=False,
        description=(
            "Force the video path even when the text already looks informative. This is "
            "the 'Analyse video' action — it costs real money, so it is opt-in."
        ),
    )
    embed: bool = Field(
        default=True, description="Also return vectors, so saving is one round trip."
    )
    suggest_collection: bool = Field(
        default=False,
        description="Suggest one existing collection for the authenticated user. Never creates or assigns collections.",
    )
    routing_version: int = Field(
        default=1,
        ge=1,
        description="Collection routing contract version. Clients omitting this remain on legacy Build 1 behavior.",
    )
    user_id: UUID | None = Field(
        default=None,
        description="Target user ID for per-user metering when called via shared service token.",
    )
    issuer: str | None = Field(
        default=None,
        description="Supabase project issuer for per-user metering when called via shared service token.",
    )

    def has_substantial_content(self) -> bool:
        """Whether the client actually captured content, as opposed to just a label.

        A title and a hostname are not content. A real page description or rendered article
        text is content: on session-gated or CAPTCHA-protected sites such as DexScreener,
        Instagram, or G2, it is often the only useful text the signed-in iPhone can hand to
        a server running from a datacenter.
        """
        return any(
            isinstance(value, str) and bool(value.strip())
            for value in (self.html, self.article_text, self.caption, self.description, self.media_url)
        )

    def client_payload(self) -> dict[str, Any]:
        """Flat payload for `ClientPayloadExtractor`, which aliases these key names.

        **Returns empty unless the client captured real content**, and that is the whole
        point of this method.
        """
        if not self.has_substantial_content():
            return {}

        caption = next(
            (
                value.strip()
                for value in (self.caption, self.description)
                if isinstance(value, str) and value.strip()
            ),
            None,
        )
        payload: dict[str, Any] = {
            "title": self.title,
            "caption": caption,
            "author": self.author,
            "thumbnail_url": self.thumbnail_url,
            "media_url": self.media_url,
        }
        if self.html:
            payload["html"] = self.html
        if self.article_text:
            payload["article_text"] = self.article_text
        if self.keywords:
            payload["tags"] = list(self.keywords)
        if self.duration_s is not None:
            payload["duration_s"] = self.duration_s
        return {key: value for key, value in payload.items() if value not in (None, "", [])}


class EmbeddingBlock(BaseModel):
    """Vectors for one document, plus the identity needed to compare them safely.

    `model` and `dim` are not decoration. Cosine similarity between vectors from different
    models is meaningless, and LinQ's `VectorMath.cosineSimilarity` returns 0 on a length
    mismatch rather than raising — so a mixed index degrades silently instead of failing.
    The client must store these alongside the vectors and refuse to compare across them.
    """

    model: str
    dim: int
    vectors: list[list[float]]
    kinds: list[str] = Field(
        default_factory=list,
        description="Per-vector provenance: 'digest', 'detail' or 'body'.",
    )
    normalized: bool = True


class Entities(BaseModel):
    model_config = ConfigDict(extra="ignore")

    people: list[str] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    places: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)


class ExtractionInfo(BaseModel):
    """How the content was obtained, so the client can tell thin results from rich ones."""

    tier: str
    signal: str
    media_kind: str
    degraded: bool
    word_count: int = 0
    duration_s: float | None = None
    has_transcript: bool = False
    note: str | None = None


class CollectionSuggestion(BaseModel):
    """A user-specific recommendation, never stored in the shared content cache."""

    status: Literal["selected", "no_match", "no_collections", "unavailable"]
    collection_id: UUID | None = None
    collection_name: str | None = None
    reason: str | None = None
    provider: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0


class AnalyzeResponse(BaseModel):
    """Everything the app should persist for one bookmark.

    `summary` and `details` are the two fields that make hybrid search work: `summary` goes
    into the FTS `summary` column, and each entry in `details` becomes both FTS body text
    and its own embedding vector.
    """

    url: str
    url_hash: str
    title: str | None = None

    summary: str = ""
    description: str = ""
    details: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    category: str = "other"
    content_type: str = "other"
    entities: Entities = Field(default_factory=Entities)
    language: str | None = None

    # Provenance and cost, so the client can show what happened and the caller can audit
    # spend without a separate logging channel.
    mode: str = "heuristic"
    provider: str = "heuristic"
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    degraded: bool = False
    note: str | None = None

    extraction: ExtractionInfo | None = None
    embedding: EmbeddingBlock | None = None
    collection_suggestion: CollectionSuggestion | None = None


class CollectionCandidateInput(BaseModel):
    """Compact forming or suppressed cluster summary sent for bounded routing."""

    model_config = ConfigDict(extra="ignore")

    canonical_slug: str = Field(min_length=1, max_length=120)
    display_topic: str = Field(min_length=1, max_length=80)
    status: Literal["forming", "promoted", "suppressed"] = "forming"
    count: int = Field(default=0, ge=0)
    sample_titles: list[str] = Field(default_factory=list)


class ClassifyCollectionRequest(BaseModel):
    """Already-enriched metadata sent to `/v1/classify-collection` (no re-scrape)."""

    model_config = ConfigDict(extra="ignore")

    bookmark_id: UUID | None = None
    url: str = Field(min_length=4, max_length=2048)
    title: str | None = None
    summary: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    category: str = "other"
    routing_version: int = Field(default=2, ge=1)
    existing_candidates: list[CollectionCandidateInput] = Field(
        default_factory=list, max_length=200
    )


class ClassifyCollectionResponse(BaseModel):
    """Backward-compatible routing result with optional topic proposal metadata."""

    status: Literal["selected", "no_match", "no_collections", "unavailable"]
    action: Literal["assign", "propose_new", "none"] = "none"
    collection_id: UUID | None = None
    collection_name: str | None = None
    proposed_topic: str | None = None
    canonical_slug: str | None = None
    confidence: float | None = None
    reason: str | None = None
    suppressed: bool = False
    provider: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0


class ExistingCollectionInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: UUID
    name: str = Field(min_length=1, max_length=120)


class ClassifyCollectionServiceRequest(ClassifyCollectionRequest):
    """Service-authenticated request sent by Supabase enrich-bookmark for Share Sheet saves."""

    user_id: UUID
    issuer: str = Field(min_length=4, max_length=256)
    existing_collections: list[ExistingCollectionInput] = Field(
        default_factory=list, max_length=500
    )


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    texts: list[str] = Field(min_length=1, max_length=64)
    kind: Literal["passage", "query"] = "passage"

    @field_validator("texts")
    @classmethod
    def _cap_text_lengths(cls, values: list[str]) -> list[str]:
        return [v[:4000] if len(v) > 4000 else v for v in values]


class EmbedResponse(BaseModel):
    model: str
    dim: int
    vectors: list[list[float]]
    normalized: bool = True
    cached: int = Field(
        default=0, description="How many query vectors were served from cache."
    )


class BatchExistingCollectionProfile(BaseModel):
    """Compact owner-scoped collection profile sent to batch classification."""

    model_config = ConfigDict(extra="ignore")

    id: UUID
    name: str = Field(min_length=1, max_length=120)
    bookmark_count: int = Field(default=0, ge=0)
    is_generic_name: bool | None = None
    top_categories: list[str] = Field(default_factory=list)
    top_tags: list[str] = Field(default_factory=list)
    sample_titles: list[str] = Field(default_factory=list)


class BatchBookmarkInput(BaseModel):
    """Already-enriched bookmark summary sent to batch classification (no re-scrape)."""

    model_config = ConfigDict(extra="ignore")

    bookmark_id: UUID
    url: str = Field(min_length=4, max_length=2048)
    title: str | None = None
    category: str = "other"
    content_type: str = "other"
    tags: list[str] = Field(default_factory=list)
    summary: str = ""
    description: str = ""


class BatchAssignment(BaseModel):
    """Validated per-bookmark classification result returned for a single chunk."""

    bookmark_id: UUID
    action: Literal["assign_existing", "assign_proposed", "none", "skipped"]
    collection_id: UUID | None = None
    collection_name: str | None = None
    proposed_topic: str | None = None
    canonical_slug: str | None = None
    confidence: float = 0.0
    reason: str | None = None
    suppressed: bool = False


class BatchClassifyChunkRequest(BaseModel):
    """Service-authenticated chunk request for async batch library organization."""

    model_config = ConfigDict(extra="ignore")

    user_id: UUID
    issuer: str = Field(min_length=4, max_length=256)
    job_id: str = Field(min_length=1, max_length=128)
    chunk_index: int = Field(default=0, ge=0)
    existing_collections: list[BatchExistingCollectionProfile] = Field(
        default_factory=list, max_length=200
    )
    running_proposals: list[CollectionCandidateInput] = Field(
        default_factory=list, max_length=200
    )
    suppressed_topics: list[CollectionCandidateInput] = Field(
        default_factory=list, max_length=50
    )
    bookmarks: list[BatchBookmarkInput] = Field(min_length=1, max_length=50)
    model_override: str | None = None

    @field_validator("model_override")
    @classmethod
    def _validate_model_override(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        if cleaned not in ALLOWED_BATCH_MODELS:
            raise ValueError(f"Unsupported model_override: {cleaned}")
        return cleaned


class BatchClassifyChunkResponse(BaseModel):
    """Validated chunk assignments plus token/cost accounting for checkpointing."""

    status: Literal["ok", "unavailable"]
    job_id: str
    chunk_index: int
    assignments: list[BatchAssignment] = Field(default_factory=list)
    skipped_count: int = 0
    missing_count: int = 0
    duplicate_count: int = 0
    duplicate_input_count: int = 0
    reason: str | None = None
    provider: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0


class ProposedTopicSummary(BaseModel):
    """Aggregate summary of one proposed umbrella topic across completed chunks."""

    model_config = ConfigDict(extra="ignore")

    canonical_slug: str = Field(min_length=1, max_length=120)
    display_topic: str = Field(min_length=1, max_length=80)
    count: int = Field(default=0, ge=0)
    sample_titles: list[str] = Field(default_factory=list)


class ConsolidateTopicsRequest(BaseModel):
    """Service-authenticated topic deduplication pass after all chunks finish."""

    model_config = ConfigDict(extra="ignore")

    user_id: UUID
    issuer: str = Field(min_length=4, max_length=256)
    job_id: str = Field(min_length=1, max_length=128)
    existing_collections: list[BatchExistingCollectionProfile] = Field(
        default_factory=list, max_length=200
    )
    proposed_topics: list[ProposedTopicSummary] = Field(
        default_factory=list, max_length=100
    )
    suppressed_topics: list[CollectionCandidateInput] = Field(
        default_factory=list, max_length=50
    )
    model_override: str | None = None

    @field_validator("model_override")
    @classmethod
    def _validate_model_override(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        if cleaned not in ALLOWED_BATCH_MODELS:
            raise ValueError(f"Unsupported model_override: {cleaned}")
        return cleaned


class ConsolidateDecision(BaseModel):
    """Normalized mapping decision for one proposed topic slug."""

    source_slug: str
    action: Literal["map_existing", "merge_proposed", "keep", "drop"]
    target_collection_id: UUID | None = None
    target_slug: str | None = None
    target_topic: str | None = None
    reason: str | None = None


class ConsolidateTopicsResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    job_id: str
    decisions: list[ConsolidateDecision] = Field(default_factory=list)
    reason: str | None = None
    provider: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
