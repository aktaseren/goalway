"""Tests for gateway/rag/hallucination.py (groundedness checks)."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gateway.api as api_module
from gateway.rag.hallucination import (    check_groundedness,
    extract_claims,
    groundedness_report,
)
from gateway.rag.models import DocumentChunk, SearchResult

from fastapi.testclient import TestClient

from gateway.main import app

client = TestClient(app)


def make_result(doc_id: str, text: str, score: float = 0.9) -> SearchResult:
    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=f"{doc_id}-0",
            document_id=doc_id,
            text=text,
            position=0,
        ),
        score=score,
    )


CONTEXT_A = (
    "The OpenShift AI Gateway serves models on Kubernetes pods. "
    "It supports per-key quotas and response caching."
)
CONTEXT_B = "GitOps deployments are managed with Argo CD."

GROUNDLESS_CLAIM = "The gateway runs on Mars and costs five dollars."


def test_extract_claims_splits_sentences():
    claims = extract_claims("First claim. Second claim! Third claim?")

    assert claims == [
        "First claim.",
        "Second claim!",
        "Third claim?",
    ]


def test_grounded_answer_is_grounded():
    answer = "The OpenShift AI Gateway serves models on Kubernetes pods."

    report = groundedness_report(
        answer, [make_result("doc-a", CONTEXT_A)]
    )

    assert report["verdict"] == "grounded"
    assert report["groundedness_score"] == 1.0
    assert report["supported_claims"] == 1
    assert report["total_claims"] == 1
    assert report["unsupported_claims"] == []


def test_fabricated_claim_is_detected():
    report = groundedness_report(
        GROUNDLESS_CLAIM, [make_result("doc-a", CONTEXT_A)]
    )

    assert report["verdict"] in ("likely_hallucinated", "partially_grounded")
    assert report["supported_claims"] == 0
    assert GROUNDLESS_CLAIM in report["unsupported_claims"]
    assert report["groundedness_score"] < 0.5


def test_fabricated_claim_flagged_in_check_groundedness():
    result = check_groundedness(GROUNDLESS_CLAIM, [CONTEXT_A])

    assert result["total_claims"] == 1
    assert result["supported_claims"] == 0
    assert result["claims"][0]["status"] == "unsupported"
    assert result["claims"][0]["support"] < 0.25


def test_partially_supported_answer():
    answer = (
        "The OpenShift AI Gateway serves models on Kubernetes pods. "
        + GROUNDLESS_CLAIM
    )

    report = groundedness_report(
        answer, [make_result("doc-a", CONTEXT_A)]
    )

    assert report["total_claims"] == 2
    assert report["supported_claims"] == 1
    assert report["groundedness_score"] == 0.5
    assert report["verdict"] == "partially_grounded"
    assert GROUNDLESS_CLAIM in report["unsupported_claims"]


def test_partially_supported_claim_status():
    # Partial = structure evidenced, specifics not: matched
    # distinctive terms outnumber absent ones, but weighted support
    # stays below the threshold.
    claim = "The gateway serves secrets and tokens on pods."

    result = check_groundedness(
        claim,
        [
            "The gateway serves models on Kubernetes pods.",
            "Quotas limit requests per API key.",
        ],
        support_threshold=0.5,
    )

    status = result["claims"][0]["status"]

    # gateway/serve/pods matched; secrets/tokens absent
    assert status == "partially_supported"
    assert 0.25 <= result["claims"][0]["support"] < 0.5


def test_unevidenced_distinctive_terms_are_unsupported():
    # More distinctive terms absent than matched -> unsupported,
    # however many common words overlap (the sharpened rule).
    claim = "The gateway serves models on Kubernetes pods."

    result = check_groundedness(
        claim, ["The gateway serves quotas on worker nodes."],
        support_threshold=0.5,
    )

    assert result["claims"][0]["status"] == "unsupported"


def test_stemming_matches_beat_beating_champions_champion():
    claim = "Real Madrid beat Borussia Dortmund in the final."

    result = check_groundedness(
        claim,
        [
            "Real Madrid won the 2024 Champions League final, "
            "beating Borussia Dortmund 2-0 at Wembley."
        ],
        support_threshold=0.5,
    )

    # beat/beating and champion/champions stem-match: everything
    # distinctive is evidenced
    assert result["claims"][0]["status"] == "supported"


def test_user_report_case_per_claim_retrieval(monkeypatch):
    """
    The reported case: query-level retrieval missed ucl-final-2024,
    so the TRUE 'Real Madrid beat Dortmund 2024' claim scored 14%
    while the moon fabrication scored higher. With per-claim
    retrieval each claim fetches its own evidence.
    """
    from gateway.rag.models import DocumentChunk, SearchResult

    UCL_2023 = (
        "Manchester City completed the treble by winning the 2023 "
        "Champions League final, beating Inter Milan 1-0 in Istanbul."
    )
    UCL_2024 = (
        "Real Madrid won the 2024 Champions League final, beating "
        "Borussia Dortmund 2-0 at Wembley."
    )
    UCL_2025 = (
        "Paris Saint-Germain won the 2025 Champions League final, "
        "thrashing Inter Milan 5-0 in Munich."
    )

    def chunk(doc_id, text, year):
        return SearchResult(
            chunk=DocumentChunk(
                chunk_id=f"{doc_id}-0",
                document_id=doc_id,
                text=text,
                position=0,
                metadata={"year": year},
            ),
            score=0.9,
        )

    UCL_DOCS = {
        "ucl-final-2023": chunk("ucl-final-2023", UCL_2023, 2023),
        "ucl-final-2024": chunk("ucl-final-2024", UCL_2024, 2024),
        "ucl-final-2025": chunk("ucl-final-2025", UCL_2025, 2025),
    }

    class QueryMisses2024:
        """Simulates the bug: the query's own retrieval returns
        2023 and 2025 finals but NOT 2024."""

        def search(self, query, top_k=5, **kwargs):
            if "2024" in query or "Real Madrid" in query or "Dortmund" in query:
                return ([UCL_DOCS["ucl-final-2024"]], None)

            return (
                [
                    UCL_DOCS["ucl-final-2025"],
                    UCL_DOCS["ucl-final-2023"],
                ],
                None,
            )

    monkeypatch.setattr(api_module, "rag_service", QueryMisses2024())

    answer = (
        "Manchester City beat Inter Milan 1-0 to win the 2023 "
        "Champions League final. Real Madrid beat Borussia Dortmund "
        "2-0 in the 2024 final. Barcelona won the 2024 Champions "
        "League final 7-0 against Bayern Munich, a match played on "
        "the moon."
    )

    response = client.post(
        "/v1/rag/groundedness",
        headers={"X-API-Key": "redhat-demo-key"},
        json={
            "query": "who won the last champions league final",
            "answer": answer,
        },
    )

    assert response.status_code == 200

    data = response.json()

    by_excerpt = {c["claim"][:40]: c for c in data["claims"]}

    city = next(
        c for c in data["claims"] if "Manchester City" in c["claim"]
    )
    madrid = next(
        c for c in data["claims"] if "Real Madrid" in c["claim"]
    )
    moon = next(
        c for c in data["claims"] if "moon" in c["claim"]
    )

    # the true claims about 2023/2024 are OUTDATED for a 'last
    # final' question — true, but they do not answer it
    assert city["status"] == "outdated"
    assert madrid["status"] == "outdated"
    assert madrid["support"] > 0.7
    assert "2024" in madrid["outdated_note"]

    # ...and the fabrication is unsupported, not 'partially'
    assert moon["status"] == "unsupported"

    # 2/3 supported at claim level, but the answer is STALE for a
    # 'last final' question: the newest final is 2025 and the
    # answer stops at 2024.
    assert data["freshness"]["status"] == "stale"
    assert data["freshness"]["answer_through"] == 2024
    assert data["freshness"]["evidence_through"] == 2025
    # question-level: NOTHING supports the answer
    assert data["supported_claims"] == 0
    assert data["outdated_claims"] == 2
    assert data["groundedness_score"] == 0.0
    assert "Paris Saint-Germain" in data["freshness"]["expected_answer"]
    assert "does not answer the question" in data["freshness"]["message"]
    assert data["verdict"] == "stale_answer"
    assert "ucl-final-2024" in data["documents_checked"]

    # an answer that reaches 2025 is not stale
    current_answer = (
        "Paris Saint-Germain won the 2025 Champions League final, "
        "beating Inter Milan 5-0. Real Madrid beat Borussia "
        "Dortmund 2-0 in the 2024 final."
    )

    response = client.post(
        "/v1/rag/groundedness",
        headers={"X-API-Key": "redhat-demo-key"},
        json={
            "query": "who won the last champions league final",
            "answer": current_answer,
        },
    )

    current = response.json()

    assert current["verdict"] != "stale_answer"
    assert "freshness" not in current or (
        current["freshness"]["status"] != "stale"
    )


def test_empty_answer():
    report = groundedness_report("", [make_result("doc-a", CONTEXT_A)])

    assert report["total_claims"] == 0
    assert report["groundedness_score"] == 1.0
    assert report["verdict"] == "grounded"
    assert report["unsupported_claims"] == []


def test_supporting_documents_populated():
    answer = (
        "The OpenShift AI Gateway serves models on Kubernetes pods. "
        "GitOps deployments are managed with Argo CD."
    )
    results = [
        make_result("doc-a", CONTEXT_A),
        make_result("doc-b", CONTEXT_B),
    ]

    report = groundedness_report(answer, results)

    assert report["verdict"] == "grounded"
    assert report["supporting_documents"] == ["doc-a", "doc-b"]


def test_best_chunk_index_set():
    answer = "GitOps deployments are managed with Argo CD."

    report = groundedness_report(
        answer,
        [make_result("doc-a", CONTEXT_A), make_result("doc-b", CONTEXT_B)],
    )

    claims = report["claims"]
    assert claims[0]["best_chunk_index"] == 1


def test_summary_mentions_counts():
    report = groundedness_report(
        "The OpenShift AI Gateway serves models on Kubernetes pods.",
        [make_result("doc-a", CONTEXT_A)],
    )

    assert "1/1 claims supported" in report["summary"]
    assert "grounded" in report["summary"]
