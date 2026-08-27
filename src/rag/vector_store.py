"""Persistent ChromaDB access with source-aware retrieval results."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.rag.metadata import build_chroma_filter


WORD_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)
LEXICAL_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "be",
    "before",
    "for",
    "from",
    "given",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "per",
    "recommendation",
    "recommended",
    "should",
    "the",
    "to",
    "use",
    "used",
    "uses",
    "what",
    "when",
    "which",
    "with",
}


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A retrieved knowledge-base passage and its source metadata."""

    content: str
    source: str
    page: int
    chunk_index: int
    relevance: float
    crop: str = "general"
    region: str = "india"
    season: str = "all"
    organization: str = ""
    document_version: str = ""
    crops: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    seasons: tuple[str, ...] = ()
    rerank_score: float | None = None
    source_url: str = ""
    live: bool = False


def _lexical_terms(text: str) -> set[str]:
    return {
        token.casefold()
        for token in WORD_PATTERN.findall(text)
        if len(token) > 1 and token.casefold() not in LEXICAL_STOPWORDS
    }


def rerank_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    lexical_weight: float,
    page_weight: float,
) -> list[RetrievedChunk]:
    """Blend dense relevance with query-term coverage and page-level context."""

    if not chunks:
        return []
    query_terms = _lexical_terms(query)
    chunk_terms = [_lexical_terms(chunk.content) for chunk in chunks]
    document_frequency = Counter(
        term for terms in chunk_terms for term in query_terms.intersection(terms)
    )
    candidate_count = len(chunks)
    term_weights = {
        term: math.log((candidate_count + 1) / (document_frequency[term] + 1)) + 1
        for term in query_terms
    }
    total_term_weight = sum(term_weights.values()) or 1.0

    base_scores: list[float] = []
    for chunk, terms in zip(chunks, chunk_terms):
        lexical_score = (
            sum(weight for term, weight in term_weights.items() if term in terms)
            / total_term_weight
        )
        base_scores.append(chunk.relevance + lexical_weight * lexical_score)

    best_page_scores: dict[tuple[str, int], float] = {}
    for chunk, score in zip(chunks, base_scores):
        page_key = (chunk.source, chunk.page)
        best_page_scores[page_key] = max(best_page_scores.get(page_key, 0.0), score)

    rescored = []
    for dense_rank, (chunk, base_score) in enumerate(
        zip(chunks, base_scores), start=1
    ):
        page_score = best_page_scores[(chunk.source, chunk.page)]
        final_score = (1.0 - page_weight) * base_score + page_weight * page_score
        rescored.append((final_score, dense_rank, chunk))

    rescored.sort(key=lambda item: (-item[0], item[1]))
    return [
        RetrievedChunk(
            content=chunk.content,
            source=chunk.source,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            relevance=chunk.relevance,
            crop=chunk.crop,
            region=chunk.region,
            season=chunk.season,
            organization=chunk.organization,
            document_version=chunk.document_version,
            crops=chunk.crops,
            regions=chunk.regions,
            seasons=chunk.seasons,
            rerank_score=score,
            source_url=chunk.source_url,
            live=chunk.live,
        )
        for score, _, chunk in rescored
    ]


class Retriever(Protocol):
    """Small interface consumed by the LangGraph workflow."""

    def search(
        self,
        query: str,
        *,
        k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]: ...


class ChromaRetriever:
    """LangChain wrapper around a locally persisted Chroma collection."""

    def __init__(
        self,
        *,
        persist_directory: Path,
        collection_name: str,
        embeddings: Embeddings,
        min_relevance: float = 0.0,
        rerank_enabled: bool = False,
        rerank_candidate_pool: int = 50,
        rerank_lexical_weight: float = 0.4,
        rerank_page_weight: float = 0.5,
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.min_relevance = min_relevance
        self.rerank_enabled = rerank_enabled
        self.rerank_candidate_pool = rerank_candidate_pool
        self.rerank_lexical_weight = rerank_lexical_weight
        self.rerank_page_weight = rerank_page_weight
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._store = self._create_store()

    def _create_store(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        client = chromadb.PersistentClient(path=str(self.persist_directory))
        try:
            return client.get_collection(self.collection_name).count()
        except Exception as error:
            if error.__class__.__name__ in {"NotFoundError", "InvalidCollectionException"}:
                return 0
            raise

    def reset(self) -> None:
        """Delete only this application's collection and create it again."""

        client = chromadb.PersistentClient(path=str(self.persist_directory))
        try:
            client.delete_collection(self.collection_name)
        except Exception as error:
            if error.__class__.__name__ not in {
                "NotFoundError",
                "InvalidCollectionException",
            }:
                raise
        self._store = self._create_store()

    def add_documents(
        self, documents: Sequence[Document], ids: Sequence[str]
    ) -> None:
        if len(documents) != len(ids):
            raise ValueError("Every document must have one deterministic ID.")
        if not documents:
            return
        self._store.add_documents(documents=list(documents), ids=list(ids))

    def search(
        self,
        query: str,
        *,
        k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        if self.count() == 0:
            return []

        where = build_chroma_filter(filters)
        candidate_count = max(k, self.rerank_candidate_pool) if self.rerank_enabled else k
        search_arguments: dict[str, Any] = {"k": candidate_count}
        if where:
            search_arguments["filter"] = where
        matches = self._store.similarity_search_with_score(
            query, **search_arguments
        )
        chunks: list[RetrievedChunk] = []
        for document, distance in matches:
            metadata = document.metadata
            chunks.append(
                RetrievedChunk(
                    content=document.page_content,
                    source=str(metadata.get("source", "unknown")),
                    page=int(metadata.get("page", 0)),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    relevance=max(0.0, min(1.0, 1.0 - float(distance))),
                    crop=str(metadata.get("crop", "general")),
                    region=str(metadata.get("region", "india")),
                    season=str(metadata.get("season", "all")),
                    organization=str(metadata.get("organization", "")),
                    document_version=str(metadata.get("document_version", "")),
                    crops=tuple(metadata.get("crops", [])),
                    regions=tuple(metadata.get("regions", [])),
                    seasons=tuple(metadata.get("seasons", [])),
                    source_url=str(metadata.get("source_url", "")),
                    live=bool(metadata.get("live", False)),
                )
            )
        if chunks and chunks[0].relevance < self.min_relevance:
            return []
        if self.rerank_enabled:
            chunks = rerank_chunks(
                query,
                chunks,
                lexical_weight=self.rerank_lexical_weight,
                page_weight=self.rerank_page_weight,
            )
        return chunks[:k]
