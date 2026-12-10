import os
import time
import uuid
import logging
import requests
import json

from fastapi import Response, HTTPException, Header, Request, APIRouter, Depends

from gateway.models import ChatRequest
from gateway.config import (
    API_KEY, MODEL_REGISTRY_FILE, RATE_LIMIT, 
    RATE_LIMIT_WINDOW_SECONDS, CACHE_ENABLED, CACHE_TTL_SECONDS
)

from gateway.security import authenticate_api_key, is_prompt_safe
from gateway.ratelimit import check_rate_limit
from gateway.cache import make_cache_key, get_cached_response, store_cached_response
from gateway.registry import load_model_registry, get_model_config, list_models, refresh_health, is_model_healthy, model_headers, model_is_configured, MODEL_HEALTH
from gateway.metrics import (
    REQUEST_COUNTER,
    REQUEST_LATENCY,
    metrics_response,
    MODEL_REQUESTS,
    RAG_SEARCH_REQUESTS,
    RAG_SEARCH_LATENCY,
    RAG_RESULTS_RETURNED,
    RAG_CANDIDATES,
    RAG_OVERLAP_PERCENTAGE,
    RAG_RRF_SCORES,
    RAG_RERANK_LATENCY,
    RAG_FEEDBACK,
    GROUNDEDNESS_SCORE,
    QUOTA_REJECTIONS,
)

from gateway.health import health_response

from gateway.router import forward_request

from gateway.streaming import stream_backend_response

from gateway.failover import get_failover_model

from gateway.loadbalancer import get_backend

from gateway.auth import get_auth_context
from gateway.auth_context import AuthContext

from gateway.rbac import require_permission

from gateway.conversations import (
    list_conversations,
    get_conversation,
    delete_conversation,
    create_conversation_id,
    add_messages,
    add_assistant_message,
)

from gateway.metrics import FAILOVERS

from prometheus_client import REGISTRY
from prometheus_client.openmetrics.exposition import generate_latest

from gateway.rag.chunker import TextChunker
from gateway.rag.embeddings import create_embedding_provider
from gateway.rag.models import (
    Document,
    RAGIngestRequest,
    RAGIngestResponse,
    RAGSearchItem,
    RAGSearchRequest,
    RAGSearchResponse,
    RAGEvaluateRequest,
    RAGFeedbackRequest,
    GroundednessRequest,
    RetrievalStatsResponse,
)
from gateway.rag.service import RAGService
from gateway.rag.sqlite_vector_store import SQLiteVectorStore
from gateway.rag.retrievers import MetadataFilter, RetrievalStrategy
from gateway.rag.config import get_rag_config
from gateway.rag.strategy_selector import select_strategy

# RAG maturity
from gateway.rag.citations import build_citations
from gateway.rag.rerankers import create_reranker
from gateway.rag.evaluation import evaluate_retrieval, llm_judge
from gateway.rag.feedback import get_feedback_store
from gateway.rag.hallucination import groundedness_report
from gateway.rag.qa import has_recency_intent

# quotas, tools, agents, MCP
from gateway.config import (
    QUOTA_ENABLED,
    RAG_RERANK_ENABLED,
)
from gateway.keys import (
    QuotaExceededError,
    check_quota,
    list_keys,
    load_api_keys,
    quota_usage,
)
from gateway.model_selection import choose_model
from gateway.models import AgentRunRequest
from gateway.agents import Orchestrator
from gateway.mcp import mcp_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("goalway")

router = APIRouter()
rag_router = APIRouter()

rag_service = RAGService(
    chunker = TextChunker(
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "500")),
        overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "50")),
    ),
    embedding_provider=create_embedding_provider(),
    vector_store=SQLiteVectorStore(
        os.getenv("RAG_VECTOR_DB_PATH", "vectors.db")
    ),
)

def choose_model(prompt:str) -> str:
    # moved to gateway.model_selection (kept as an alias for
    # backward compatibility with older tests)
    from gateway.model_selection import choose_model as _choose
    return _choose(prompt)

@router.get("/")
def root():
    return {
        "message": "Goalway running",
        "ui": "/ui",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "mcp": "/mcp",
    }

@router.get("/health")
def health():
    return health_response()

@router.post("/admin/reload")
def reload_registry(
    request: Request,
    x_api_key: str | None = Header(default=None),
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(
        auth,
        "admin.reload",
    )
    load_model_registry(MODEL_REGISTRY_FILE)
    model_health = refresh_health()

    # API keys are hot-reloadable too (ConfigMap-backed store)
    keys_loaded = load_api_keys()

    return {"status": "reloaded", 
            "models": list_models(),
            "model_health": model_health,
            "api_keys_loaded": keys_loaded,
    }

@router.get("/admin/conversations")
def admin_list_conversations(
    request: Request,
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(auth, "admin.reload")

    return{
        "conversations": list_conversations()
    }

@router.get("/admin/conversations/{conversation_id}")
def admin_get_conversation(
    conversation_id: str,
    request: Request,
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(auth, "admin.reload")

    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "Conversation not found"},
        )
    
    return {
        "conversation_id": conversation_id,
        "messages": conversation,
    }

@router.delete("/admin/conversations/{conversation_id}")
def admin_delete_conversation(
    conversation_id: str,
    request: Request,
    auth: AuthContext = Depends(get_auth_context),
): 
    require_permission(auth, "admin.reload")

    deleted =delete_conversation(conversation_id)

    if deleted is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "Conversation not found"},
        )
    
    return {
        "status": "deleted",
        "conversation_id": conversation_id,
    }

@router.get("/metrics")
def metrics():
    return Response(
        content = generate_latest(REGISTRY),
        media_type="application/openmetrics-text; version=1.0.0; charset=utf-8",
    )

@rag_router.post(
    "/v1/rag/ingest",
    response_model=RAGIngestResponse,
)
def rag_ingest(
    payload: RAGIngestRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(
        auth,
        "rag.ingest",
    )

    document = Document(
        document_id = payload.document_id,
        text = payload.text,
        metadata = payload.metadata,
    )

    chunks_created =rag_service.ingest(document)

    return RAGIngestResponse(
        document_id = document.document_id,
        chunks_created=chunks_created,
    )

@rag_router.post(
    "/v1/rag/search",
    response_model=RAGSearchResponse,
)
def rag_search(
    payload: RAGSearchRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(
        auth,
        "rag.search",
    )

    rag_config = get_rag_config()

    # Determine strategy (explicit request, auto-selection, or default)
    requested_strategy = RetrievalStrategy(payload.strategy) if payload.strategy != "auto" else None

    strategy = select_strategy(
        query=payload.query,
        requested_strategy=requested_strategy,
        auto_select=rag_config.auto_strategy_enabled,
        rules=rag_config.auto_strategy_rules,
    )

    # second-stage reranking.
    #
    # Retrieve a larger candidate pool and let the reranker cut it
    # down to top_k -- a reranker that only reorders the already-
    # truncated top-k can never promote better documents from
    # further down the candidate list.
    rerank_candidate_multiplier = int(
        os.getenv("RAG_RERANK_CANDIDATES_MULTIPLIER", "4")
    )

    retrieve_k = payload.top_k

    if payload.rerank and RAG_RERANK_ENABLED:
        retrieve_k = payload.top_k * rerank_candidate_multiplier

    results, stats = rag_service.search(
        query=payload.query,
        top_k=retrieve_k,
        strategy=strategy,
        metadata_filter=MetadataFilter(
            values=payload.metadata_filter
        ) if payload.metadata_filter else None,
    )

    reranker_name = None

    if payload.rerank and RAG_RERANK_ENABLED and results:
        reranker = create_reranker()
        reranker_name = reranker.name()

        rerank_start = time.time()
        results = reranker.rerank(
            query=payload.query,
            results=results,
            top_k=payload.top_k,
        )
        rerank_ms = (time.time() - rerank_start) * 1000

        RAG_RERANK_LATENCY.labels(reranker=reranker_name).observe(
            rerank_ms / 1000
        )

    # Recency-intent queries ("who won the LAST final") are ordered
    # newest-first among close-scoring results: lexical rankers have
    # no notion of time, and the densest older article would
    # otherwise outrank the most recent one. The response carries
    # the KB's horizon so a stale "last" is visible as such.
    knowledge_horizon = None
    recency_warning_text = None

    if results and has_recency_intent(payload.query):
        from gateway.rag.qa import _recency_order, recency_warning

        results = _recency_order(results)

        years = [
            result.chunk.metadata.get("year")
            for result in results
            if result.chunk.metadata.get("year")
        ]

        if years:
            knowledge_horizon = max(years)
            recency_warning_text = recency_warning(knowledge_horizon)

    # Record Prometheus metrics
    if stats:
        strategy_name = stats.strategy.value

        RAG_SEARCH_REQUESTS.labels(strategy=strategy_name).inc()
        RAG_RESULTS_RETURNED.labels(strategy=strategy_name).observe(stats.returned_results)

        # Record latency metrics
        if stats.total_latency_ms > 0:
            RAG_SEARCH_LATENCY.labels(
                strategy=strategy_name,
                component="total"
            ).observe(stats.total_latency_ms / 1000)

        if stats.lexical_latency_ms > 0:
            RAG_SEARCH_LATENCY.labels(
                strategy=strategy_name,
                component="lexical"
            ).observe(stats.lexical_latency_ms / 1000)

        if stats.vector_latency_ms > 0:
            RAG_SEARCH_LATENCY.labels(
                strategy=strategy_name,
                component="vector"
            ).observe(stats.vector_latency_ms / 1000)

        if stats.fusion_latency_ms > 0:
            RAG_SEARCH_LATENCY.labels(
                strategy=strategy_name,
                component="fusion"
            ).observe(stats.fusion_latency_ms / 1000)

        # Record candidate counts
        if stats.lexical_candidates > 0:
            RAG_CANDIDATES.labels(retriever_type="lexical").observe(stats.lexical_candidates)

        if stats.vector_candidates > 0:
            RAG_CANDIDATES.labels(retriever_type="vector").observe(stats.vector_candidates)

        # Record overlap percentage
        if stats.overlap_percentage > 0:
            RAG_OVERLAP_PERCENTAGE.observe(stats.overlap_percentage)

        # Record RRF scores
        if stats.avg_rrf_score > 0:
            RAG_RRF_SCORES.labels(score_type="avg").observe(stats.avg_rrf_score)
            RAG_RRF_SCORES.labels(score_type="max").observe(stats.max_rrf_score)
            RAG_RRF_SCORES.labels(score_type="min").observe(stats.min_rrf_score)

    stats_response = None
    if payload.include_stats and stats:
        stats_response = RetrievalStatsResponse(
            strategy=stats.strategy.value,
            returned_results=stats.returned_results,
            lexical_candidates=stats.lexical_candidates,
            vector_candidates=stats.vector_candidates,
            lexical_latency_ms=stats.lexical_latency_ms,
            vector_latency_ms=stats.vector_latency_ms,
            fusion_latency_ms=stats.fusion_latency_ms,
            total_latency_ms=stats.total_latency_ms,
            lexical_vector_overlap=stats.lexical_vector_overlap,
            overlap_percentage=stats.overlap_percentage,
            avg_rrf_score=stats.avg_rrf_score,
            max_rrf_score=stats.max_rrf_score,
            min_rrf_score=stats.min_rrf_score,
        )

    # citations with source spans
    citations = None

    if payload.include_citations and results:
        citations = build_citations(results, payload.query)

    search_id = f"search-{uuid.uuid4().hex[:12]}"

    return RAGSearchResponse(
        query=payload.query,
        results=[
            RAGSearchItem(
                chunk_id=result.chunk.chunk_id,
                document_id=result.chunk.document_id,
                text=result.chunk.text,
                position=result.chunk.position,
                metadata=result.chunk.metadata,
                score=result.score,
                rerank_score=result.rerank_score,
                reranker=result.reranker,
            )
            for result in results
        ],
        stats=stats_response,
        citations=citations,
        search_id=search_id,
        knowledge_horizon=knowledge_horizon,
        recency_warning=recency_warning_text,
    )

# ---------------------------------------------------------------
# Long-term memory API
# ---------------------------------------------------------------

def _memory_store():
    from gateway.longterm.store import get_memory_store

    return get_memory_store()


def _note_dict(note) -> dict:
    return {
        "note_id": note.note_id,
        "text": note.text,
        "kind": note.kind,
        "topic": note.topic,
        "confidence": note.confidence,
        "created_at": note.created_at,
        "updated_at": note.updated_at,
        "access_count": note.access_count,
        "salience": note.salience(),
        "source_conversation": note.source_conversation,
    }


@rag_router.get("/v1/standings")
def standings(
    league: str = "eng.1",
    team: str = "",
    force: bool = False,
    auth: AuthContext = Depends(get_auth_context),
):
    """
    League table (ESPN, key-free) with an optional team focus.

    Standings are live data with a 30-minute cache — never embedded
    into the knowledge base, because they change every matchday.
    """
    require_permission(auth, "rag.search")

    from gateway.stats.standings import (
        find_team,
        format_team_stats,
        get_standings,
    )

    data = get_standings(league=league, force=force)

    response = dict(data)

    if team:
        row = find_team(data["table"], team)

        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Team not found in {league}: {team}"},
            )

        response["team"] = row
        response["summary"] = format_team_stats(row)

    return response


@rag_router.get("/v1/memory")
def memory_list(
    auth: AuthContext = Depends(get_auth_context),
):
    """The caller's memories (notes learned from their sessions)."""
    require_permission(auth, "rag.search")

    notes = _memory_store().list_notes(auth.username)

    return {
        "owner": auth.username,
        "notes": [_note_dict(note) for note in notes],
        "count": len(notes),
    }


@rag_router.post("/v1/memory")
def memory_remember(
    request: Request,
    payload: dict,
    auth: AuthContext = Depends(get_auth_context),
):
    """Write a memory explicitly: {text, kind?, topic?}."""
    require_permission(auth, "rag.search")

    text = str(payload.get("text", "")).strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail={"error": "text is required"},
        )

    from gateway.longterm.dream import consolidate_candidate

    outcome = consolidate_candidate(
        _memory_store(),
        auth.username,
        {
            "text": text,
            "kind": payload.get("kind", "fact"),
            "topic": payload.get("topic", ""),
            "confidence": float(payload.get("confidence", 0.9)),
        },
    )

    return {"status": outcome, "text": text}


@rag_router.get("/v1/memory/digest")
def memory_digest(
    auth: AuthContext = Depends(get_auth_context),
):
    """
    The injected layer: the highest-salience memories within the
    character budget — what would be preloaded into an answer.
    """
    require_permission(auth, "rag.search")

    from gateway.longterm.dream import build_digest

    return build_digest(_memory_store(), auth.username)


@rag_router.get("/v1/memory/index")
def memory_index(
    auth: AuthContext = Depends(get_auth_context),
):
    """The topic index: the small map layer above raw notes."""
    require_permission(auth, "rag.search")

    from gateway.longterm.dream import build_index

    return build_index(_memory_store(), auth.username)


@rag_router.post("/v1/memory/dream")
def memory_dream(
    auth: AuthContext = Depends(get_auth_context),
):
    """
    Run a dreaming pass: consolidate new transcript content into
    notes (dedupe, supersede contradictions, prune), rebuild the
    index and digest.
    """
    require_permission(auth, "rag.ingest")

    from gateway.longterm.dream import dream

    return dream()


@rag_router.delete("/v1/memory")
def memory_forget_all(
    auth: AuthContext = Depends(get_auth_context),
):
    """Forget everything about the caller."""
    require_permission(auth, "rag.search")

    deleted = _memory_store().forget_all(auth.username)

    return {"status": "forgotten", "deleted": deleted}


@rag_router.delete("/v1/memory/{note_id}")
def memory_forget(
    note_id: str,
    auth: AuthContext = Depends(get_auth_context),
):
    """Forget one memory."""
    require_permission(auth, "rag.search")

    deleted = _memory_store().delete(note_id, auth.username)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={"error": "Memory not found"},
        )

    return {"status": "forgotten", "note_id": note_id}


@rag_router.get("/v1/matches")
def matches_week(
    days: int = 7,
    force: bool = False,
    auth: AuthContext = Depends(get_auth_context),
):
    """
    This week's football fixtures grouped by London date
    (today / tomorrow / rest of the week), across the configured
    leagues. Served from a 30-minute cache unless force=true.
    """
    require_permission(auth, "rag.search")

    from gateway.matches import get_week_matches

    return get_week_matches(days=days, force=force)


@rag_router.get("/v1/news/latest")
def news_latest(
    limit: int = 10,
    auth: AuthContext = Depends(get_auth_context),
):
    """
    The newest items from the live news sources (BBC Sport, Sky
    Sports, CNN Sport, TRT Spor) — what the chat's rag model can
    currently answer about.
    """
    require_permission(auth, "rag.search")

    from gateway.news.sources import get_sources

    source_names = {source["name"] for source in get_sources()}

    chunks = rag_service.latest_documents(
        sources=source_names,
        limit=max(1, min(limit, 20)),
    )

    return {
        "news": [
            {
                "document_id": chunk.document_id,
                "text": chunk.text,
                "source": chunk.metadata.get("source"),
                "published": chunk.metadata.get("published"),
                "link": chunk.metadata.get("link"),
            }
            for chunk in chunks
        ]
    }


@rag_router.post("/v1/news/refresh")
def news_refresh(
    auth: AuthContext = Depends(get_auth_context),
):
    """
    Fetch the latest news from the trusted sources (BBC Sport, Sky
    Sports, CNN Sport) and ingest new items into the knowledge
    base. Same operation as the MCP `news_fetch` tool.
    """
    require_permission(auth, "rag.ingest")

    from gateway.news.ingest import refresh_news

    return {"sources": refresh_news()}


@rag_router.post("/v1/rag/evaluate")
def rag_evaluate(
    payload: RAGEvaluateRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    """evaluation harness -- retrieval metrics + LLM-as-judge."""
    require_permission(auth, "rag.evaluate")

    # Measure the same pipeline /v1/rag/search serves: retrieve a
    # candidate pool, rerank, cut to top_k.
    retrieve_k = payload.top_k

    if RAG_RERANK_ENABLED:
        retrieve_k = payload.top_k * int(
            os.getenv("RAG_RERANK_CANDIDATES_MULTIPLIER", "4")
        )

    results, _ = rag_service.search(
        query=payload.query,
        top_k=retrieve_k,
    )

    if RAG_RERANK_ENABLED and results:
        results = create_reranker().rerank(
            query=payload.query,
            results=results,
            top_k=payload.top_k,
        )

    evaluation = {
        "query": payload.query,
        "retrieval": evaluate_retrieval(
            payload.query,
            results,
            payload.relevant_document_ids,
            k=payload.k,
        ),
    }

    if payload.answer:
        evaluation["answer"] = llm_judge(
            payload.query,
            payload.answer,
            results,
            model=payload.model,
        )

    return evaluation


@rag_router.post("/v1/rag/feedback")
def rag_feedback(
    payload: RAGFeedbackRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    """feedback loop -- record a rating for search results."""
    require_permission(auth, "rag.feedback")

    if payload.rating == 0:
        raise HTTPException(
            status_code=400,
            detail={"error": "rating must be 1 (positive) or -1 (negative)"},
        )

    entry = get_feedback_store().record(
        rating=payload.rating,
        query=payload.query,
        document_id=payload.document_id,
        comment=payload.comment,
        username=auth.username,
        search_id=payload.search_id,
    )

    RAG_FEEDBACK.labels(
        rating="positive" if payload.rating == 1 else "negative"
    ).inc()

    return {
        "status": "recorded",
        "feedback_id": entry["feedback_id"],
    }


@rag_router.get("/v1/rag/feedback/stats")
def rag_feedback_stats(
    auth: AuthContext = Depends(get_auth_context),
):
    """feedback loop -- aggregated satisfaction stats."""
    require_permission(auth, "rag.search")

    return get_feedback_store().stats()


@rag_router.post("/v1/rag/groundedness")
def rag_groundedness(
    payload: GroundednessRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    """
    hallucination detection.

    Each claim in the answer is verified against evidence retrieved
    FOR THAT CLAIM (a claim is its own best search query) through
    the same retrieve + rerank pipeline search uses; the query's own
    retrieval serves as fallback.
    """
    require_permission(auth, "rag.search")

    results = []
    checked_documents: set[str] = set()

    if payload.query:
        # The query's evidence goes through the same pipeline as
        # /v1/rag/search: candidate pool -> rerank -> (for recency
        # queries) newest-first ordering.
        retrieve_k = payload.top_k * int(
            os.getenv("RAG_RERANK_CANDIDATES_MULTIPLIER", "4")
        )

        results, _ = rag_service.search(
            query=payload.query,
            top_k=retrieve_k,
        )

        if RAG_RERANK_ENABLED and results:
            results = create_reranker().rerank(
                query=payload.query,
                results=results,
                top_k=payload.top_k,
            )

        from gateway.rag.qa import has_recency_intent as _has_recency
        from gateway.rag.qa import _recency_order

        if results and _has_recency(payload.query):
            results = _recency_order(results)

        checked_documents.update(
            result.chunk.document_id for result in results
        )

    def retrieve_for_claim(claim: str) -> list:
        retrieve_k = payload.top_k * int(
            os.getenv("RAG_RERANK_CANDIDATES_MULTIPLIER", "4")
        )

        claim_results, _ = rag_service.search(
            query=claim,
            top_k=retrieve_k,
        )

        if RAG_RERANK_ENABLED and claim_results:
            claim_results = create_reranker().rerank(
                query=claim,
                results=claim_results,
                top_k=payload.top_k,
            )

        checked_documents.update(
            result.chunk.document_id for result in claim_results
        )

        return claim_results

    report = groundedness_report(
        payload.answer,
        results,
        retrieve=retrieve_for_claim if payload.query else None,
    )

    report["documents_checked"] = sorted(checked_documents)

    # Knowledge horizon: what the evidence actually covers, and a
    # warning when a recency-intent question's answer may be stale.
    if payload.query:
        from gateway.rag.qa import (
            has_recency_intent,
            recency_warning,
        )

        years = [
            result.chunk.metadata.get("year")
            for result in results
            if result.chunk.metadata.get("year")
        ]

        if years:
            report["knowledge_horizon"] = max(years)

            if has_recency_intent(payload.query):
                report["recency_warning"] = recency_warning(max(years))

                # Freshness verdict — the user-facing point: for a
                # "last/latest" question, an answer that stops short
                # of the newest evidence is OUT OF DATE, however
                # true its individual claims are. An answer about
                # the 2023 and 2024 finals to "who won the last
                # final" is wrong when the last final was 2025.
                import re as _re

                answer_years = [
                    int(year)
                    for year in _re.findall(
                        r"\b(?:19|20)\d{2}\b", payload.answer
                    )
                ]

                # results are recency-ordered; the freshness
                # baseline is the NEWEST of the BEST-COVERING
                # results — not merely the newest retrieved
                # document. A 2026 headline that mentions "Europa
                # League final" covers 3/5 query terms but is not
                # evidence about the Champions League final; the
                # UCL final articles cover 4/5 and are.
                from gateway.rag.qa import content_coverage

                scored = [
                    (
                        content_coverage(
                            payload.query, result.chunk.text
                        ),
                        result,
                    )
                    for result in results
                    if result.chunk.metadata.get("year")
                ]

                latest = None

                if scored:
                    best_coverage = max(
                        coverage for coverage, _ in scored
                    )

                    latest = max(
                        (
                            result
                            for coverage, result in scored
                            if coverage >= best_coverage * 0.8
                        ),
                        key=lambda result: result.chunk.metadata[
                            "year"
                        ],
                    )

                latest_year = (
                    latest.chunk.metadata.get("year") if latest else None
                )

                if (
                    latest_year
                    and answer_years
                    and max(answer_years) < latest_year
                ):
                    latest_fact = latest.chunk.text.split(". ")[0]

                    report["freshness"] = {
                        "status": "stale",
                        "answer_through": max(answer_years),
                        "evidence_through": latest_year,
                        "latest_document": latest.chunk.document_id,
                        "expected_answer": latest_fact,
                        "message": (
                            f"This answer does not answer the "
                            f"question. The last final was in "
                            f"{latest_year} and this answer stops "
                            f"at {max(answer_years)} — it never "
                            f"states who won the latest final. "
                            f"Per the knowledge base: "
                            f"\"{latest_fact}\""
                        ),
                    }

                    report["verdict"] = "stale_answer"

                    # Question-level claim taxonomy: for a
                    # 'last/latest' question, a claim only SUPPORTS
                    # the answer if it is about the latest event.
                    # True claims about earlier events are 'outdated'
                    # — evidenced, but not an answer to this
                    # question.
                    outdated = 0

                    for claim_result in report["claims"]:
                        if claim_result["status"] != "supported":
                            continue

                        claim_years = [
                            int(year)
                            for year in _re.findall(
                                r"\b(?:19|20)\d{2}\b",
                                claim_result["claim"],
                            )
                        ]

                        if claim_years and max(claim_years) < latest_year:
                            claim_result["status"] = "outdated"
                            claim_result["outdated_note"] = (
                                f"true, but about "
                                f"{max(claim_years)} — the question "
                                f"asks about the latest "
                                f"({latest_year})"
                            )
                            outdated += 1

                    supported_now = sum(
                        1
                        for c in report["claims"]
                        if c["status"] == "supported"
                    )

                    report["supported_claims"] = supported_now
                    report["outdated_claims"] = outdated

                    if report["claims"]:
                        report["groundedness_score"] = round(
                            supported_now / len(report["claims"]), 4
                        )

                    report["summary"] = (
                        f"wrong answer: the last final was in "
                        f"{latest_year}, the answer stops at "
                        f"{max(answer_years)} "
                        f"({outdated} claims true but outdated, "
                        f"{report['total_claims'] - supported_now - outdated} unsupported)"
                    )

    GROUNDEDNESS_SCORE.observe(report["groundedness_score"])

    return report


@router.post("/v1/agents/run")
def agents_run(
    payload: AgentRunRequest,
    auth: AuthContext = Depends(get_auth_context),
):
    """multi-agent orchestration (planner/researcher/executor/reviewer)."""
    require_permission(auth, "agents.run")

    orchestrator = Orchestrator(
        planner_model=payload.planner_model or "",
        executor_model=payload.executor_model or "",
        reviewer_model=payload.reviewer_model or "",
        use_rag=payload.use_rag,
    )

    try:
        result = orchestrator.run(
            objective=payload.objective,
            max_steps=payload.max_steps,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "Agent run failed",
                "details": str(exc),
            },
        )

    return result.to_dict()


@router.get("/admin/keys")
def admin_list_keys(
    auth: AuthContext = Depends(get_auth_context),
):
    """list API keys (metadata only, no secrets)."""
    require_permission(auth, "admin.reload")

    return {"keys": list_keys()}


@router.get("/admin/quota")
def admin_quota(
    auth: AuthContext = Depends(get_auth_context),
):
    """per-key quota usage."""
    require_permission(auth, "admin.reload")

    return {"usage": quota_usage()}


def rag_chat_completion(
    req,
    prompt: str,
    model: str,
    request: Request,
    failover_from: str | None = None,
    owner: str = "shared",
):
    """
    chat completion answered from the RAG knowledge base.

    Retrieval + rerank + extractive answering with citations — the
    same pipeline /v1/rag/search serves, surfaced through the
    OpenAI-compatible chat shape. Degrades to an honest "not in the
    knowledge base" reply when nothing relevant is found.

    Before touching the knowledge base, the long-term memory is
    consulted: explicit remember/forget instructions and questions
    about the user are answered from memory (it knows the person,
    the KB knows the world).
    """
    from gateway.rag.qa import build_extractive_answer
    from gateway.rag.qa import extract_requested_count, gate_coverage
    from gateway.rag.qa import ENUMERATION_TERMS as _ENUM_TERMS
    from gateway.rag.rerankers import create_reranker

    request_id = str(uuid.uuid4())
    conversation_id = req.conversation_id or create_conversation_id()

    # Live team statistics (standings change every matchday —
    # fetched live with a short cache, never embedded).
    from gateway.stats.answer import stats_interaction

    stats_reply = stats_interaction(prompt)

    if stats_reply is not None:
        stats_reply["gateway"]["request_id"] = request_id
        stats_reply["gateway"]["conversation_id"] = conversation_id
        stats_reply["gateway"]["owner"] = owner

        add_messages(conversation_id, req.messages)
        add_assistant_message(
            conversation_id,
            stats_reply["choices"][0]["message"]["content"],
        )

        MODEL_REQUESTS.labels(model=model).inc()
        REQUEST_COUNTER.labels(model=model).inc()

        return stats_reply

    # Long-term memory: the injected-context layer.
    from gateway.config import MEMORY_ENABLED

    if MEMORY_ENABLED:
        from gateway.longterm.answer import memory_interaction

        memory_reply = memory_interaction(
            prompt, owner, conversation_id
        )

        if memory_reply is not None:
            memory_reply["gateway"]["request_id"] = request_id
            memory_reply["gateway"]["conversation_id"] = conversation_id
            memory_reply["gateway"]["owner"] = owner

            add_messages(conversation_id, req.messages)
            add_assistant_message(
                conversation_id,
                memory_reply["choices"][0]["message"]["content"],
            )

            MODEL_REQUESTS.labels(model=model).inc()
            REQUEST_COUNTER.labels(model=model).inc()

            return memory_reply

    start = time.time()

    # Enumeration questions ("top 5 news") ask for N items.
    requested_count = extract_requested_count(prompt)
    answer_top_k = requested_count or 3

    retrieve_k = 4 * int(
        os.getenv("RAG_RERANK_CANDIDATES_MULTIPLIER", "4")
    )

    # Source references ("turkish news", "bbc news") filter retrieval
    # BY METADATA — Turkish headlines never contain the English word
    # "turkish", so text-based ranking cannot find them without it.
    from gateway.rag.qa import extract_source_filter
    from gateway.rag.retrievers import MetadataFilter

    _source_filter, source_aliases = extract_source_filter(prompt)

    retrieval_filter = None

    if _source_filter:
        retrieval_filter = MetadataFilter(
            values={"source": {"$in": sorted(_source_filter)}}
        )

    results, _ = rag_service.search(
        query=prompt,
        top_k=retrieve_k,
        metadata_filter=retrieval_filter,
    )

    if RAG_RERANK_ENABLED and results:
        results = create_reranker().rerank(
            query=prompt,
            results=results,
            top_k=answer_top_k,
        )

    # Relevance gate: when the top result doesn't actually cover the
    # question's content terms, say so instead of quoting
    # marginally-related text. Rerank scores alone can't separate
    # these — stop-word overlap inflates them. Enumeration questions
    # strip their shape words ("top", "news", "sport"...): a pure
    # "top 5 news" has nothing topical to gate on (None -> accept),
    # while "top 5 messi news" still gates on "messi". Source
    # references ("turkish", "bbc") are satisfied by metadata
    # filtering, never by text coverage.
    gate_stop: frozenset | set = source_aliases

    if requested_count:
        gate_stop = gate_stop | _ENUM_TERMS

    min_coverage = float(os.getenv("RAG_MIN_ANSWER_COVERAGE", "0.25"))

    top_score = 0.0
    top_coverage = 0.0
    answer_coverage = 0.0

    if results:
        top_score = (
            results[0].rerank_score
            if results[0].rerank_score is not None
            else results[0].score
        )
        top_coverage = gate_coverage(
            prompt,
            results[0].chunk.text,
            extra_stop=gate_stop,
        )

    # None means "no topical terms to gate on" — accept.
    chunk_gate_failed = top_coverage is not None and (
        top_coverage < min_coverage
    )

    # News questions that find nothing get one live fetch before
    # declining — "is there any news about X?" deserves checking the
    # feeds, not just the last batch. Rate-limited to one auto-fetch
    # per few minutes so repeated questions don't hammer the feeds.
    if (not results or chunk_gate_failed) and _is_news_query(prompt):
        if _auto_news_refresh_allowed():
            try:
                from gateway.news.ingest import refresh_news

                refresh_news()

                results, _ = rag_service.search(
                    query=prompt,
                    top_k=retrieve_k,
                    metadata_filter=retrieval_filter,
                )

                if RAG_RERANK_ENABLED and results:
                    results = create_reranker().rerank(
                        query=prompt,
                        results=results,
                        top_k=answer_top_k,
                    )

                if results:
                    top_score = (
                        results[0].rerank_score
                        if results[0].rerank_score is not None
                        else results[0].score
                    )
                    top_coverage = gate_coverage(
                        prompt,
                        results[0].chunk.text,
                        extra_stop=gate_stop,
                    )

                chunk_gate_failed = top_coverage is not None and (
                    top_coverage < min_coverage
                )
            except Exception as exc:
                logger.info("auto news refresh failed: %s", exc)

    if not results or chunk_gate_failed:
        horizon = _knowledge_horizon(results)

        answer = _decline_message(prompt, horizon)

        results = []
        citations = []
    else:
        answer, citations = build_extractive_answer(
            prompt,
            results,
            fetch_document=rag_service.get_document,
            requested_count=requested_count,
        )

        # Second gate, on the answer itself: the chunk may mention
        # the question's terms somewhere without any sentence
        # actually answering it ("names of all squad members" vs a
        # transfer article that merely names the club). Term overlap
        # is not answerability — decline instead of misquoting.
        # Enumeration questions gate on shape-stripped terms; a
        # pure "top 5 news" (None) passes by design.
        min_answer_coverage = float(
            os.getenv("RAG_MIN_ANSWER_COVERAGE", "0.5")
        )

        answer_body = answer.split("\n\nSources:")[0]
        answer_coverage = gate_coverage(
            prompt,
            answer_body,
            extra_stop=gate_stop,
        )

        if (
            answer_coverage is not None
            and answer_coverage < min_answer_coverage
        ):
            horizon = _knowledge_horizon(results)

            answer = _decline_message(prompt, horizon)

            logger.info(
                "request_id=%s rag answer declined: chunk coverage %.2f "
                "but answer coverage %.2f",
                request_id,
                top_coverage,
                answer_coverage,
            )

            results = []
            citations = []
        else:
            horizon = _knowledge_horizon(results)

            # "No info found for <year>" when the KB is missing
            # years up to the present — for an annual competition
            # that gap is information, not silence.
            from gateway.rag.qa import (
                has_recency_intent as _has_recency,
                recency_warning as _recency_warning,
            )

            warning = None

            if _has_recency(prompt):
                warning = _recency_warning(horizon)

            if warning:
                answer = f"⚠ {warning}.\n\n{answer}"

            if horizon:
                answer += f"\n\n(Knowledge base current through {horizon}.)"

    add_messages(conversation_id, req.messages)
    add_assistant_message(conversation_id, answer)

    MODEL_REQUESTS.labels(model=model).inc()
    REQUEST_COUNTER.labels(model=model).inc()

    latency_ms = round((time.time() - start) * 1000, 2)

    logger.info(
        "request_id=%s model=rag conversation_id=%s documents=%s top_score=%.2f",
        request_id,
        conversation_id,
        [result.chunk.document_id for result in results],
        top_score,
    )

    return {
        "model": model,
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": answer,
                },
                "finish_reason": "stop",
            }
        ],
        "gateway": {
            "request_id": request_id,
            "conversation_id": conversation_id,
            "model": model,
            "failover_from": failover_from,
            "latency_ms": latency_ms,
            "documents": [
                result.chunk.document_id for result in results[:3]
            ],
            "citations": citations,
            "top_score": round(top_score, 4),
            "top_coverage": round(top_coverage or 0.0, 4),
            "answer_coverage": round(
                (answer_coverage or 0.0) if results else 0.0, 4
            ),
            "cache": "miss",
        },
    }


def _knowledge_horizon(results: list) -> int | None:
    """Latest year across result metadata — the KB's freshness."""
    years = [
        result.chunk.metadata.get("year")
        for result in results
        if result.chunk.metadata.get("year")
    ]

    return max(years) if years else None


_AUTO_REFRESH_GUARD = {"last": 0.0}
_AUTO_REFRESH_COOLDOWN_SECONDS = 180.0


def _is_news_query(prompt: str) -> bool:
    prompt_lower = prompt.lower()

    return "news" in prompt_lower or "headline" in prompt_lower


def _auto_news_refresh_allowed() -> bool:
    now = time.time()

    if now - _AUTO_REFRESH_GUARD["last"] < _AUTO_REFRESH_COOLDOWN_SECONDS:
        return False

    _AUTO_REFRESH_GUARD["last"] = now

    return True


def _decline_message(prompt: str, horizon: int | None) -> str:
    """Topic-aware decline: name what couldn't be found."""
    from gateway.rag.qa import extract_source_filter, extract_topic

    source_filter, _aliases = extract_source_filter(prompt)
    topic = extract_topic(prompt)

    if source_filter and topic:
        return (
            f"I don't have any news about {topic} from "
            + " or ".join(sorted(source_filter))
            + " in my knowledge base"
            + (f" (news through {horizon})" if horizon else "")
            + ". Try fetching live news, or ask 'top 5 news' to see "
            "what is currently covered."
        )

    if source_filter:
        return (
            "I don't have any news from "
            + " or ".join(sorted(source_filter))
            + " in my knowledge base. Try fetching live news first."
        )

    if topic:
        return (
            f"I don't have any news about {topic} in my knowledge base"
            + (f" (news through {horizon})" if horizon else "")
            + ". My sources are BBC Sport, Sky Sports, CNN Sport, "
            "TRT Spor and UEFA.com — they may not cover it. Try "
            "fetching live news, or ask 'top 5 news' to see what they "
            "do cover. "
            "For open-ended chat, pick a general model "
            "(tinyllama · granite · llama3.2)."
        )

    return (
        "I don't have anything about that in my knowledge base"
        + (f" (news through {horizon})" if horizon else "")
        + ". I can answer questions about the ingested football "
        "news — or ingest more documents in the RAG tab. For "
        "open-ended chat, pick a general model "
        "(tinyllama · granite · llama3.2)."
    )


@router.post("/v1/chat/completions")
def chat(
    req: ChatRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(
        auth,
        "chat.complete",
    )
    client_key = f"{x_api_key}:{request.client.host}"
    check_rate_limit(client_key, RATE_LIMIT, RATE_LIMIT_WINDOW_SECONDS)

    # per-API-key quotas (distinct from per-minute rate limits)
    if QUOTA_ENABLED and auth.auth_type == "api_key" and auth.api_key:
        try:
            check_quota(auth.api_key)
        except QuotaExceededError as exc:
            QUOTA_REJECTIONS.inc()

            raise HTTPException(
                status_code=429,
                detail={
                    "error": "Quota exceeded",
                    "key": exc.key_name,
                    "limit": exc.limit,
                    "retry_after_seconds": exc.reset_in_seconds,
                },
            )
    
    prompt = req.messages[-1].get("content", "")

    if not is_prompt_safe(prompt):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Prompt blocked by AI Gateway policy",
                "reason": "Potential prompt injection detected"
            },
        )

    requested_model = req.model.lower()

    if requested_model == "auto":
        model = choose_model(prompt)
    else:
        model = requested_model

    # agentic tool-calling loop. When the client sends tools,
    # run the completion loop through the gateway tool registry.
    if req.tools:
        from gateway.config import TOOLS_ENABLED
        from gateway.llm import LLMError, complete_with_tools

        if not TOOLS_ENABLED:
            raise HTTPException(
                status_code=400,
                detail={"error": "Tool calling is disabled on this gateway"},
            )

        try:
            tool_result = complete_with_tools(
                model=model,
                messages=req.messages,
                tools=req.tools,
            )
        except LLMError as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "Tool-calling completion failed",
                    "details": str(exc),
                },
            )

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": tool_result["answer"],
                    },
                    "finish_reason": "stop",
                }
            ],
            "gateway": {
                "model": model,
                "tool_calls": tool_result["tool_calls"],
                "iterations": tool_result["iterations"],
                "stopped_early": tool_result.get("stopped_early", False),
            },
        }

    model_config = get_model_config(model)

    if not model_config or not model_config.get("enabled", False):
        raise HTTPException(
            status_code=400,
            detail={"error": f"Unknown or disabled model: {req.model}"}
        )

    # Hosted opt-in model without its API key: not "broken" — not
    # configured. Say so instead of silently failing over.
    if not model_is_configured(model_config):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Model '{model}' is not configured",
                "hint": (
                    f"set {model_config.get('api_key_env')} to enable it "
                    "(see models.json)"
                ),
            },
        )

    failover_from = None

    if not is_model_healthy(model):
        failover_model = get_failover_model(model)

        if not failover_model:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": f"Backend model service is unhealthy: {req.model}",
                    "failover": "no healthy fallback available",
                },
            )
        failover_from = model
        FAILOVERS.inc()
        model = failover_model
        model_config = get_model_config(model)

    # built-in RAG model — answers from the knowledge base via
    # retrieval + extraction, no backend service needed. Checked
    # AFTER failover so an unhealthy backend degrades to knowledge-
    # base answers instead of erroring.
    if model_config.get("provider") == "rag":
        return rag_chat_completion(
            req,
            prompt,
            model,
            request,
            failover_from=failover_from,
            owner=auth.username,
        )

    cache_key = make_cache_key(model, req.messages)

    if CACHE_ENABLED:
        cached_data = get_cached_response(cache_key, CACHE_TTL_SECONDS)
        if cached_data:
            return cached_data

    backends = model_config.get("backends") or [model_config.get("url")]
    backend_url = get_backend(model, backends)

    if not backend_url:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Model: '{model}' has no backend URL configured."}
        )

    request_id = str(uuid.uuid4())
    
    logger.info({
                "event": "request_received",
                "request_id": request_id,
                "model": model,
                "backend_url": backend_url,
                "client_ip": request.client.host,
        })

    return forward_request(
        provider_name=model_config.get("provider", "openai_compatible"),
        req=req,
        request=request,
        model=model,
        backend_url=backend_url,
        failover_from=failover_from,
        payload_model=model_config.get("model_id"),
        backend_headers=model_headers(model_config),
    )

@router.post("/v1/chat/completions/stream")
def stream_chat(
    req: ChatRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    auth: AuthContext = Depends(get_auth_context),
):
    require_permission(
        auth,
        "chat.complete"
    )
    prompt = req.messages[-1].get("content", "")

    if not is_prompt_safe(prompt):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Prompt blocked by AI Gateway policy",
                "reason": "Potential prompt injection detected"
            },
        )

    requested_model = req.model.lower()

    if requested_model == "auto":
        model = choose_model(prompt)
    else:
        model = requested_model

    model_config = get_model_config(model)

    if not model_config or not model_config.get("enabled", False):
        raise HTTPException(
            status_code=400,
            detail={"error": f"Unknown or disabled model: {req.model}"}
        )

    if not model_is_configured(model_config):
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Model '{model}' is not configured",
                "hint": (
                    f"set {model_config.get('api_key_env')} to enable it "
                    "(see models.json)"
                ),
            },
        )

    if not is_model_healthy(model):
        raise HTTPException(
            status_code=503,
            detail={
                "error": f"Backend model service is unhealthy",
                "model": model,
            },
        )

    streaming_payload = req.model_dump()

    # Registry name -> backend model id (e.g. "granite" ->
    # "granite3.1-dense:2b" on Ollama).
    streaming_payload["model"] = model_config.get("model_id", model)

    return stream_backend_response(
        backend_url = model_config["url"],
        payload = streaming_payload,
        backend_headers = model_headers(model_config),
    )