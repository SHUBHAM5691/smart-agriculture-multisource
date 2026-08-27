"""Repeatable retrieval and answer metrics for the repository RAG benchmark."""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Mapping

from langchain_core.messages import HumanMessage

from src.rag.config import RAGSettings
from src.rag.graph import build_rag_graph, retrieve_ranked_chunks
from src.rag.models import build_chat_model
from src.rag.scope import out_of_scope_reason
from src.rag.vector_store import ChromaRetriever, RetrievedChunk


WORD_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
ABSTENTION_PATTERN = re.compile(
    r"\b(cannot|could not|can't|unavailable|requires?|not supplied|not present)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    id: str
    split: str
    category: str
    question: str
    reference_answer: str
    expected_source: str | None = None
    expected_page: int | None = None
    expected_terms: tuple[str, ...] = ()
    filters: Mapping[str, str] | None = None
    answerable: bool = True


def load_cases(path: Path) -> list[EvaluationCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvaluationCase(
            **{
                **item,
                "expected_terms": tuple(item.get("expected_terms", [])),
            }
        )
        for item in payload
    ]


def _normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[‐‑‒–—]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tokens(text: str) -> list[str]:
    return WORD_PATTERN.findall(_normalized(text))


def token_f1(answer: str, reference: str) -> float:
    """Bag-of-words F1; 1 is an exact token match and 0 is no overlap."""

    answer_tokens = _tokens(answer)
    reference_tokens = _tokens(reference)
    if not answer_tokens or not reference_tokens:
        return float(answer_tokens == reference_tokens)
    overlap = sum((Counter(answer_tokens) & Counter(reference_tokens)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(answer_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_f1(answer: str, reference: str) -> float:
    """Longest-common-subsequence F1; higher means closer wording and order."""

    answer_tokens = _tokens(answer)
    reference_tokens = _tokens(reference)
    if not answer_tokens or not reference_tokens:
        return float(answer_tokens == reference_tokens)
    previous = [0] * (len(reference_tokens) + 1)
    for answer_token in answer_tokens:
        current = [0]
        for index, reference_token in enumerate(reference_tokens, start=1):
            if answer_token == reference_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    lcs = previous[-1]
    if not lcs:
        return 0.0
    precision = lcs / len(answer_tokens)
    recall = lcs / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _matches_page(case: EvaluationCase, chunk: RetrievedChunk) -> bool:
    return (
        case.answerable
        and chunk.source == case.expected_source
        and chunk.page == case.expected_page
    )


def matches_answer_evidence(case: EvaluationCase, chunk: RetrievedChunk) -> bool:
    """Require the labelled source-page and the answer-bearing terms."""

    if not _matches_page(case, chunk):
        return False
    content = _normalized(chunk.content)
    return all(_normalized(term) in content for term in case.expected_terms)


def reciprocal_rank(relevant_ranks: Iterable[int]) -> float:
    ranks = list(relevant_ranks)
    return 1.0 / min(ranks) if ranks else 0.0


def ndcg_at_k(relevant_ranks: Iterable[int], k: int) -> float:
    ranks = [rank for rank in relevant_ranks if rank <= k]
    if not ranks:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, len(ranks) + 1))
    return dcg / ideal


def _retrieval_result(
    case: EvaluationCase,
    chunks: list[RetrievedChunk],
    *,
    k: int,
    scope_reason: str | None,
) -> dict[str, Any]:
    evidence_ranks = [
        rank
        for rank, chunk in enumerate(chunks, start=1)
        if matches_answer_evidence(case, chunk)
    ]
    page_ranks = [
        rank
        for rank, chunk in enumerate(chunks, start=1)
        if _matches_page(case, chunk)
    ]
    if case.answerable:
        abstention_correct = None
    else:
        abstention_correct = bool(scope_reason or not chunks)
    return {
        "claim_hit_at_k": float(bool(evidence_ranks)),
        "source_page_hit_at_k": float(bool(page_ranks)),
        "reciprocal_rank": reciprocal_rank(evidence_ranks),
        "ndcg_at_k": ndcg_at_k(evidence_ranks, k),
        "abstention_correct": abstention_correct,
        "scope_reason": scope_reason,
        "retrieved": [
            {
                "rank": rank,
                "source": chunk.source,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "relevance": round(chunk.relevance, 6),
                "rerank_score": (
                    round(chunk.rerank_score, 6)
                    if chunk.rerank_score is not None
                    else None
                ),
                "answer_evidence": matches_answer_evidence(case, chunk),
                "excerpt": chunk.content,
            }
            for rank, chunk in enumerate(chunks, start=1)
        ],
    }


def _answer_result(
    case: EvaluationCase,
    answer: str,
    source_count: int,
) -> dict[str, Any]:
    citations = [int(value) for value in CITATION_PATTERN.findall(answer)]
    valid_citations = bool(citations) and all(
        1 <= citation <= source_count for citation in citations
    )
    return {
        "answer": answer,
        "reference_answer": case.reference_answer,
        "token_f1": token_f1(answer, case.reference_answer) if case.answerable else None,
        "rouge_l_f1": (
            rouge_l_f1(answer, case.reference_answer) if case.answerable else None
        ),
        "citation_present": float(bool(citations)) if case.answerable else None,
        "citation_valid": float(valid_citations) if case.answerable else None,
        "generation_abstention_correct": (
            None
            if case.answerable
            else float(not source_count and bool(ABSTENTION_PATTERN.search(answer)))
        ),
    }


def _average(results: list[dict[str, Any]], field: str) -> float | None:
    values = [result[field] for result in results if result.get(field) is not None]
    return round(mean(values), 6) if values else None


def summarize(results: list[dict[str, Any]], *, k: int) -> dict[str, Any]:
    answerable = [result for result in results if result["answerable"]]
    negatives = [result for result in results if not result["answerable"]]
    summary: dict[str, Any] = {
        "questions": len(results),
        "answerable_questions": len(answerable),
        "abstention_questions": len(negatives),
        "generated_answer_questions": sum(
            1 for result in answerable if result.get("answer") is not None
        ),
        f"claim_hit_at_{k}": _average(answerable, "claim_hit_at_k"),
        f"source_page_hit_at_{k}": _average(answerable, "source_page_hit_at_k"),
        "mean_reciprocal_rank": _average(answerable, "reciprocal_rank"),
        f"ndcg_at_{k}": _average(answerable, "ndcg_at_k"),
        "retrieval_abstention_accuracy": _average(negatives, "abstention_correct"),
    }
    if any("token_f1" in result for result in results):
        summary.update(
            token_f1=_average(answerable, "token_f1"),
            rouge_l_f1=_average(answerable, "rouge_l_f1"),
            citation_presence_rate=_average(answerable, "citation_present"),
            citation_validity_rate=_average(answerable, "citation_valid"),
            generation_context_claim_hit_rate=_average(
                answerable, "generation_context_claim_hit"
            ),
            generation_abstention_accuracy=_average(
                negatives, "generation_abstention_correct"
            ),
        )
    return summary


def evaluate(
    *,
    cases: list[EvaluationCase],
    settings: RAGSettings,
    retriever: ChromaRetriever,
    generate: bool,
    generation_limit: int | None = None,
    completed_results: Mapping[str, Mapping[str, Any]] | None = None,
    request_interval_seconds: float = 0.0,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    graph = None
    if generate:
        graph = build_rag_graph(
            llm=build_chat_model(settings),
            retriever=retriever,
            settings=settings,
        )

    results: list[dict[str, Any]] = []
    completed_results = completed_results or {}
    last_generation_request = 0.0
    generated_answers = sum(
        1
        for result in completed_results.values()
        if result.get("answerable") and result.get("answer") is not None
    )
    for case in cases:
        cached_result = completed_results.get(case.id)
        scope_reason = out_of_scope_reason(case.question)
        answer = (
            str(cached_result["answer"])
            if cached_result and cached_result.get("answer") is not None
            else None
        )
        generation_source_count = (
            len(cached_result.get("retrieved", [])) if answer is not None else 0
        )
        generation_context_hit = (
            cached_result.get(
                "generation_context_claim_hit",
                cached_result.get("claim_hit_at_k"),
            )
            if answer is not None and cached_result
            else None
        )
        should_generate = graph is not None and (
            answer is None
            and (
                not case.answerable
                or generation_limit is None
                or generated_answers < generation_limit
            )
        )
        if should_generate:
            if case.answerable and request_interval_seconds:
                elapsed = time.monotonic() - last_generation_request
                if elapsed < request_interval_seconds:
                    time.sleep(request_interval_seconds - elapsed)
            graph_payload = {
                "messages": [HumanMessage(content=case.question)],
                "retrieval_filters": dict(case.filters or {}),
            }
            graph_config = {
                "configurable": {"thread_id": f"evaluation-{case.id}"}
            }
            for attempt in range(5):
                try:
                    graph_result = graph.invoke(graph_payload, config=graph_config)
                    break
                except Exception as error:
                    if "rate limit" not in str(error).casefold() or attempt == 4:
                        raise
                    time.sleep(max(request_interval_seconds, 15.0) * (attempt + 1))
            if case.answerable:
                last_generation_request = time.monotonic()
                generated_answers += 1
            generation_chunks = list(graph_result.get("retrieved_chunks", []))
            chunks = list(graph_result.get("ranked_chunks", generation_chunks))
            answer = str(graph_result["messages"][-1].content)
            generation_source_count = len(generation_chunks)
            generation_context_hit = (
                float(
                    any(
                        matches_answer_evidence(case, chunk)
                        for chunk in generation_chunks
                    )
                )
                if case.answerable
                else None
            )
        elif scope_reason:
            chunks = []
        else:
            chunks = retrieve_ranked_chunks(
                case.question,
                retriever=retriever,
                settings=settings,
                filters=case.filters,
            )

        retrieval = _retrieval_result(
            case,
            chunks,
            k=settings.top_k,
            scope_reason=scope_reason,
        )
        result = {
            "id": case.id,
            "split": case.split,
            "category": case.category,
            "question": case.question,
            "answerable": case.answerable,
            "expected_source": case.expected_source,
            "expected_page": case.expected_page,
            "expected_terms": list(case.expected_terms),
            **retrieval,
        }
        if answer is not None:
            result.update(_answer_result(case, answer, generation_source_count))
            result["generation_context_claim_hit"] = generation_context_hit
        results.append(result)
        if progress_callback is not None:
            progress_callback(result)

    split_summaries = {
        split: summarize(
            [result for result in results if result["split"] == split],
            k=settings.top_k,
        )
        for split in sorted({case.split for case in cases})
    }
    return {
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "generator": "Groq" if generate else None,
            "generation_limit": generation_limit if generate else None,
            "model": settings.groq_model if generate else None,
            "embedding_model": settings.embedding_model,
            "collection": settings.collection_name,
            "collection_count": retriever.count(),
            "top_k": settings.top_k,
            "min_relevance": settings.min_relevance,
            "rerank_enabled": settings.rerank_enabled,
            "rerank_candidate_pool": settings.rerank_candidate_pool,
            "rerank_lexical_weight": settings.rerank_lexical_weight,
            "rerank_page_weight": settings.rerank_page_weight,
            "hybrid_enabled": settings.hybrid_enabled,
            "hybrid_candidate_pool": settings.hybrid_candidate_pool,
            "region_match_boost": settings.region_match_boost,
        },
        "summary": summarize(results, k=settings.top_k),
        "split_summary": split_summaries,
        "results": results,
    }


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
