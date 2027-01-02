"""FastAPI app for the LinQ enrichment + embedding service.

Run it:

    python -m linq_server                      # loopback, no auth, for development
    LINQ_REQUIRE_AUTH=1 python -m linq_server --host 0.0.0.0

Endpoints:

    GET  /health        liveness + what models are configured. No auth, no user data.
    POST /v1/analyze    URL -> Gemini enrichment + Nemotron vectors. The save path.
    POST /v1/embed      text -> vectors. The search path.

Every route that spends money is authenticated and rate limited. Extraction, enrichment and
embedding are all synchronous blocking I/O, so they run in a worker thread — doing them
inline would block the event loop and make one slow video upload freeze every other request.
"""

from __future__ import annotations

import httpx
import jwt
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from quota import get_all_telemetry

from .auth import AccessPolicy, Caller
from .batch_collections import GeminiBatchCollectionRouter
from .collections import (
    CollectionLookupError,
    ExistingCollection,
    GeminiCollectionSelector,
    GeminiControlledCollectionRouter,
    SupabaseCollectionCatalog,
)
from .diagnostics import (
    analyze_request_payload,
    configure_logging,
    log_json,
    payload_logging_enabled,
)
from .models import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchClassifyChunkRequest,
    BatchClassifyChunkResponse,
    ClassifyCollectionRequest,
    ClassifyCollectionResponse,
    ClassifyCollectionServiceRequest,
    CollectionSuggestion,
    ConsolidateTopicsRequest,
    ConsolidateTopicsResponse,
    EmbedRequest,
    EmbedResponse,
)
from .service import AnalysisService, ServiceError

log = logging.getLogger("linq.main")

service: AnalysisService | None = None
policy = AccessPolicy.from_env()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    configure_logging()
    service = AnalysisService()
    caps = service.capabilities()
    log.info("linq service ready: %s", caps)
    if not policy.configured and policy.require_auth:
        log.error(
            "No credentials configured. Set SUPABASE_URLS or SUPABASE_URL, "
            "SUPABASE_JWT_SECRET, "
            "or LINQ_API_TOKEN; or set LINQ_REQUIRE_AUTH=0 for loopback development."
        )
    try:
        yield
    finally:
        if service is not None:
            service.close()
            service = None


app = FastAPI(title="LinQ Enrichment", version="1.0.0", lifespan=lifespan)

# The iOS app is not a browser and sends no Origin, so CORS is irrelevant to it. It is
# restricted here anyway so that a stray web page cannot drive this service from a user's
# browser using ambient credentials.
_origins = [o for o in (os.getenv("LINQ_CORS_ORIGINS") or "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or [],
    allow_methods=["POST", "GET"],
    allow_headers=["authorization", "content-type", "x-access-token"],
)


@app.middleware("http")
async def trace_requests(request: Request, call_next):
    """Give every API call one ID shared by all Render log lines."""
    trace_id = uuid4().hex[:12]
    request.state.trace_id = trace_id
    started = time.perf_counter()
    is_api = request.url.path.startswith("/v1/")
    if is_api:
        log.info(
            "[search-pipeline:%s] request started method=%s path=%s",
            trace_id,
            request.method,
            request.url.path,
        )
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        log.exception("[search-pipeline:%s] unhandled request failure", trace_id)
        raise
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    response.headers["X-LinQ-Trace-ID"] = trace_id
    if is_api:
        log.info(
            "[search-pipeline:%s] request finished status=%s duration_ms=%s",
            trace_id,
            response.status_code,
            elapsed_ms,
        )
    return response


def _service() -> AnalysisService:
    if service is None:  # pragma: no cover - only during startup/shutdown
        raise HTTPException(status_code=503, detail="service not ready")
    return service


@app.exception_handler(ServiceError)
async def _service_error(request: Request, exc: ServiceError) -> JSONResponse:
    # 502: we are a healthy gateway reporting that an upstream model failed. Distinguishing
    # this from a 4xx matters to the client, which should retry a 502 but not a 400.
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness probe. Carries configuration, never user data."""
    payload: dict[str, Any] = {
        "ok": True,
        "auth": policy.describe(),
        "diagnostics": {
            "payload_logging": payload_logging_enabled(),
            "logger_level": logging.getLevelName(logging.getLogger("linq").level),
        },
        "quota_telemetry": get_all_telemetry(),
    }
    if service is not None:
        payload["capabilities"] = service.capabilities()
    return payload


def _validate_service_issuer(raw_issuer: str) -> str:
    normalized = raw_issuer.strip().rstrip("/").lower()
    if policy.supabase.supabase_urls:
        allowed_issuers = {
            item.lower()
            for u in policy.supabase.supabase_urls
            for item in (u.rstrip("/"), f"{u.rstrip('/')}/auth/v1")
        }
        if normalized not in allowed_issuers:
            raise HTTPException(status_code=403, detail="Unrecognized issuer for service request.")
    return normalized


def _require_premium_for_caller(caller: Caller, http: Request) -> None:
    """Verify entitlement server-side before running paid media/classification routes.

    Users outside testers_only rollout (enforced=false) stay unrestricted so existing
    non-tester traffic is never disrupted.
    """
    if caller.kind != "supabase":
        return
    if not caller.user_id or not caller.issuer:
        raise HTTPException(status_code=403, detail="Verified account required.")
    token = policy._bearer(http) or http.headers.get("x-access-token") or ""
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")
    try:
        catalog = SupabaseCollectionCatalog.from_env(policy.supabase.supabase_urls)
        project = next(
            (url for url in catalog.project_keys if caller.issuer == f"{url}/auth/v1"),
            None,
        )
        if not project:
            raise HTTPException(status_code=503, detail="Entitlement verification unavailable.")
        key = catalog.project_keys[project].strip()
        if not key.startswith("sb_publishable_"):
            claims = jwt.decode(key, options={"verify_signature": False})
            if claims.get("role") != "anon":
                raise HTTPException(status_code=503, detail="Entitlement verification unavailable.")
        with httpx.Client(timeout=8.0, follow_redirects=False) as client:
            resp = client.post(
                f"{project}/rest/v1/rpc/get_my_subscription_status",
                headers={"apikey": key, "Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json={},
            )
            resp.raise_for_status()
            state = resp.json()
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="Entitlement verification unavailable.")
    enforced = bool(state.get("enforced", True)) if isinstance(state, dict) else True
    tier = str(state.get("tier", "free")) if isinstance(state, dict) else "free"
    if enforced and tier != "premium":
        raise HTTPException(status_code=403, detail="LinQ Premium required for this feature.")


@app.post("/v1/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest, http: Request) -> AnalyzeResponse:
    """Extract a link, understand it with Gemini, and return vectors for it.

    This is the expensive one — a video pass costs real money and can take a minute — so it
    is both authenticated and rate limited per caller.
    """
    trace_id = getattr(http.state, "trace_id", "unknown")
    caller = policy.identify(http)
    if request.suggest_collection and (
        caller.kind != "supabase" or not caller.user_id or not caller.issuer
    ):
        raise HTTPException(
            status_code=403,
            detail="Collection suggestions require a verified Supabase user and project.",
        )
    suggest_collection_allowed = request.suggest_collection
    if caller.kind == "supabase" and (request.force_media or request.suggest_collection):
        try:
            await run_in_threadpool(_require_premium_for_caller, caller, http)
        except HTTPException as exc:
            if exc.status_code == 503 and not request.force_media and request.suggest_collection:
                suggest_collection_allowed = False
            else:
                raise
    if caller.kind == "shared" and ((request.user_id is not None) != bool(request.issuer)):
        raise HTTPException(
            status_code=400,
            detail="Both user_id and issuer are required for per-user service metering.",
        )
    rate_target = caller
    if caller.kind == "shared" and request.user_id is not None and request.issuer:
        rate_target = Caller(
            user_id=str(request.user_id),
            kind="supabase",
            issuer=_validate_service_issuer(request.issuer),
        )
    policy.charge(rate_target, bucket="analyze", limit=policy.analyses_per_hour)
    svc = _service()
    log.info(
        "[search-pipeline:%s] authenticated caller=%s user_id=%s url=%s "
        "force_media=%s embed=%s",
        trace_id,
        caller.kind,
        rate_target.user_id or "shared-token",
        request.url,
        request.force_media,
        request.embed,
    )
    log_json(
        log,
        trace_id,
        "1. request JSON (authorization and HTML excluded)",
        analyze_request_payload(request),
    )

    def run_analysis() -> AnalyzeResponse:
        result = svc.analyze(request, trace_id=trace_id)
        if request.suggest_collection and not suggest_collection_allowed:
            result.collection_suggestion = CollectionSuggestion(
                status="unavailable", reason="entitlement_check_unavailable"
            )
        elif request.suggest_collection:
            try:
                catalog = SupabaseCollectionCatalog.from_env(policy.supabase.supabase_urls)
                token = policy._bearer(http) or http.headers.get("x-access-token") or ""
                choices = catalog.fetch(caller, token)
                selector = GeminiCollectionSelector(svc.enrichment_config)
                result.collection_suggestion = selector.select(result, choices)
            except CollectionLookupError:
                result.collection_suggestion = CollectionSuggestion(
                    status="unavailable", reason="lookup_unavailable"
                )
            log.info(
                "[search-pipeline:%s] collection suggestion status=%s",
                trace_id, result.collection_suggestion.status,
            )
        return result

    try:
        result = await run_in_threadpool(run_analysis)
    except Exception:  # noqa: BLE001
        log.exception("[search-pipeline:%s] analyze failed url=%s", trace_id, request.url)
        raise
    log_json(
        log,
        trace_id,
        "6. response JSON returned to LinQ",
        result.model_dump(mode="json"),
    )
    log.info(
        "[search-pipeline:%s] response ready degraded=%s details=%s tags=%s entities=%s",
        trace_id,
        result.degraded,
        len(result.details),
        len(result.tags),
        sum(len(values) for values in result.entities.model_dump().values()),
    )
    return result


def _allowlisted_clustering_users() -> frozenset[str]:
    raw = os.getenv("LINQ_CLUSTERING_ALLOWLIST_USERS") or ""
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def _is_user_allowlisted(caller: Caller) -> bool:
    user_id = (caller.user_id or "").lower()
    issuer = (caller.issuer or "").rstrip("/").lower()
    allow_plain = policy.supabase.issuer_count <= 1
    for entry in _allowlisted_clustering_users():
        if "|" in entry:
            scoped_issuer, scoped_user = entry.split("|", 1)
            scoped_issuer = scoped_issuer.strip().rstrip("/").lower()
            scoped_user = scoped_user.strip().lower()
            if scoped_user == user_id and issuer in {scoped_issuer, f"{scoped_issuer}/auth/v1"}:
                return True
        elif allow_plain and entry == user_id:
            return True
    return False


def is_controlled_routing_enabled(caller: Caller, routing_version: int) -> bool:
    """Three-layer gate: requires routing_version >= 2, Supabase caller, and mode/allowlist."""
    if routing_version < 2 or caller.kind != "supabase" or not caller.user_id:
        return False
    raw_mode = os.getenv("LINQ_COLLECTION_ROUTING_MODE")
    if raw_mode is None:
        mode = "legacy"
    else:
        mode = raw_mode.strip().lower()
        if not mode:
            return False
    if mode == "controlled":
        return True
    if mode == "legacy":
        return _is_user_allowlisted(caller)
    return False


def _legacy_classify_response(
    request: ClassifyCollectionRequest, suggestion: CollectionSuggestion
) -> ClassifyCollectionResponse:
    return ClassifyCollectionResponse(
        status=suggestion.status,
        action="assign" if suggestion.status == "selected" else "none",
        collection_id=suggestion.collection_id,
        collection_name=suggestion.collection_name,
        reason=suggestion.reason,
        provider=suggestion.provider,
        model=suggestion.model,
        input_tokens=suggestion.input_tokens,
        output_tokens=suggestion.output_tokens,
        cost_usd=suggestion.cost_usd,
        duration_ms=suggestion.duration_ms,
    )


@app.post("/v1/classify-collection", response_model=ClassifyCollectionResponse)
async def classify_collection(
    request: ClassifyCollectionRequest, http: Request
) -> ClassifyCollectionResponse:
    """Classify already-enriched bookmark metadata without re-scraping or touching shared cache."""
    trace_id = getattr(http.state, "trace_id", "unknown")
    caller = policy.identify(http)
    if caller.kind != "supabase" or not caller.user_id or not caller.issuer:
        raise HTTPException(
            status_code=403,
            detail="Collection classification requires a verified Supabase user and project.",
        )
    await run_in_threadpool(_require_premium_for_caller, caller, http)
    policy.charge(caller, bucket="classify", limit=policy.classify_per_hour)
    svc = _service()
    controlled = is_controlled_routing_enabled(caller, request.routing_version)

    def run_classify() -> ClassifyCollectionResponse:
        try:
            catalog = SupabaseCollectionCatalog.from_env(policy.supabase.supabase_urls)
            token = policy._bearer(http) or http.headers.get("x-access-token") or ""
            choices = catalog.fetch(caller, token)
        except CollectionLookupError:
            return ClassifyCollectionResponse(
                status="unavailable", action="none", reason="lookup_unavailable"
            )
        if controlled:
            router = GeminiControlledCollectionRouter(svc.enrichment_config)
            return router.classify(request, choices)
        stub = AnalyzeResponse(
            url=request.url,
            url_hash="classify-only",
            title=request.title,
            summary=request.summary,
            description=request.description,
            tags=list(request.tags),
            category=request.category,
        )
        suggestion = GeminiCollectionSelector(svc.enrichment_config).select(stub, choices)
        return _legacy_classify_response(request, suggestion)

    result = await run_in_threadpool(run_classify)
    log.info(
        "[search-pipeline:%s] classify-collection controlled=%s status=%s action=%s",
        trace_id,
        controlled,
        result.status,
        result.action,
    )
    return result


@app.post("/v1/classify-collection-service", response_model=ClassifyCollectionResponse)
async def classify_collection_service(
    request: ClassifyCollectionServiceRequest, http: Request
) -> ClassifyCollectionResponse:
    """Service-authenticated classifier used by Supabase enrich-bookmark for closed-app Share Sheet saves."""
    trace_id = getattr(http.state, "trace_id", "unknown")
    caller = policy.identify(http)
    if caller.kind != "shared":
        raise HTTPException(
            status_code=403,
            detail="Service classification requires the shared service token.",
        )
    target = Caller(
        user_id=str(request.user_id),
        kind="supabase",
        issuer=_validate_service_issuer(request.issuer),
    )
    policy.charge(target, bucket="classify", limit=policy.classify_per_hour)
    if not is_controlled_routing_enabled(target, request.routing_version):
        return ClassifyCollectionResponse(
            status="no_collections", action="none", reason="routing_disabled"
        )
    svc = _service()
    choices = [
        ExistingCollection(c.id, c.name)
        for c in request.existing_collections
        if c.name.strip()
    ]
    result = await run_in_threadpool(
        lambda: GeminiControlledCollectionRouter(svc.enrichment_config).classify(
            request, choices
        )
    )
    log.info(
        "[search-pipeline:%s] classify-collection-service user=%s status=%s action=%s",
        trace_id,
        target.user_id,
        result.status,
        result.action,
    )
    return result


@app.post("/v1/classify-collection-batch", response_model=BatchClassifyChunkResponse)
async def classify_collection_batch(
    request: BatchClassifyChunkRequest, http: Request
) -> BatchClassifyChunkResponse:
    """Service-authenticated chunk classifier for async batch library organization."""
    trace_id = getattr(http.state, "trace_id", "unknown")
    caller = policy.identify(http)
    if caller.kind != "shared":
        raise HTTPException(
            status_code=403,
            detail="Batch classification requires the shared service token.",
        )
    target = Caller(
        user_id=str(request.user_id),
        kind="supabase",
        issuer=_validate_service_issuer(request.issuer),
    )
    policy.charge(target, bucket="classify_batch", limit=max(20, policy.classify_per_hour // 2))
    svc = _service()
    result = await run_in_threadpool(
        lambda: GeminiBatchCollectionRouter(svc.enrichment_config).classify_chunk(request)
    )
    log.info(
        "[search-pipeline:%s] classify-collection-batch job=%s chunk=%s status=%s skipped=%s missing=%s cost=%.6f",
        trace_id,
        request.job_id,
        request.chunk_index,
        result.status,
        result.skipped_count,
        result.missing_count,
        result.cost_usd,
    )
    return result


@app.post("/v1/consolidate-collection-topics", response_model=ConsolidateTopicsResponse)
async def consolidate_collection_topics(
    request: ConsolidateTopicsRequest, http: Request
) -> ConsolidateTopicsResponse:
    """Service-authenticated topic deduplication pass after batch chunks complete."""
    trace_id = getattr(http.state, "trace_id", "unknown")
    caller = policy.identify(http)
    if caller.kind != "shared":
        raise HTTPException(
            status_code=403,
            detail="Topic consolidation requires the shared service token.",
        )
    target = Caller(
        user_id=str(request.user_id),
        kind="supabase",
        issuer=_validate_service_issuer(request.issuer),
    )
    policy.charge(target, bucket="classify_batch", limit=max(20, policy.classify_per_hour // 2))
    svc = _service()
    result = await run_in_threadpool(
        lambda: GeminiBatchCollectionRouter(svc.enrichment_config).consolidate_topics(request)
    )
    log.info(
        "[search-pipeline:%s] consolidate-collection-topics job=%s status=%s decisions=%s cost=%.6f",
        trace_id,
        request.job_id,
        result.status,
        len(result.decisions),
        result.cost_usd,
    )
    return result


@app.post("/v1/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest, http: Request) -> EmbedResponse:
    """Vectorise text. Used for search queries, and for re-embedding after an edit.

    Not charged against the analysis budget: this is cheap, free on the current model, and
    rate limiting the search path would make the app feel broken.
    """
    trace_id = getattr(http.state, "trace_id", "unknown")
    caller = policy.identify(http)
    policy.charge(caller, bucket="embed", limit=180)
    svc = _service()
    log.info(
        "[search-pipeline:%s] embed request caller=%s kind=%s texts=%s",
        trace_id,
        caller.kind,
        request.kind,
        len(request.texts),
    )
    result, cached = await run_in_threadpool(
        lambda: svc.embed(request.texts, kind=request.kind)
    )
    log.info(
        "[search-pipeline:%s] embed complete model=%s dimension=%s vectors=%s cached=%s",
        trace_id,
        result.model,
        result.dim,
        len(result.vectors),
        cached,
    )
    return EmbedResponse(
        model=result.model, dim=result.dim, vectors=result.vectors, cached=cached
    )


# The hardened MCP connector lives on the codex/linq-mcp-production branch (mcp.trylinq.tech).
# Keep this legacy in-process pilot disabled so stale mcp_api code can never be served accidentally.
if os.getenv("LINQ_MCP_ENABLED") == "1":
    log.error(
        "Legacy LINQ_MCP_ENABLED pilot is disabled; serve MCP via codex/linq-mcp-production."
    )
