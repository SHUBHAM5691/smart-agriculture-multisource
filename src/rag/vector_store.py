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

from src.rag.metadata import (
    CROP_ALIASES,
    FILTER_FIELDS,
    build_chroma_filter,
    normalize_retrieval_filters,
)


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

RICE_INCIDENTAL_PATTERNS = (
    r"\brice[\s-]+fallows?\b",
    r"\brice\s+(?:kanji|gruel|husk|straw)\b",
    r"\bstanding\s+paddy\s+crop\b",
    r"\bharvest\s+of\s+(?:the\s+)?paddy\s+crop\b",
    r"\bharvesting\s+(?:the\s+)?paddy(?:\s+crop)?\b",
    r"\brice[\s-]+weevils?\b",
)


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


def explicitly_supports_crop(content: str, crop: str) -> bool:
    """Reject chunks where the requested crop occurs only as incidental context."""

    normalized_crop = crop.strip().casefold()
    searchable = content.casefold()
    if normalized_crop == "rice":
        for pattern in RICE_INCIDENTAL_PATTERNS:
            searchable = re.sub(pattern, " ", searchable)
    aliases = CROP_ALIASES.get(normalized_crop, (normalized_crop,))
    return any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", searchable)
        for alias in aliases
    )


def _metadata_matches(metadata: Mapping[str, Any], filters: Mapping[str, str]) -> bool:
    for key, value in filters.items():
        field, operator = FILTER_FIELDS[key]
        actual = metadata.get(field)
        if operator == "$contains":
            values = actual if isinstance(actual, list) else [actual]
            normalized_values = {
                str(item).casefold() for item in values if item is not None
            }
            if value not in normalized_values:
                return False
        elif str(actual).casefold() != value:
            return False
    return True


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
        hybrid_enabled: bool = False,
        hybrid_candidate_pool: int = 20,
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.min_relevance = min_relevance
        self.rerank_enabled = rerank_enabled
        self.rerank_candidate_pool = rerank_candidate_pool
        self.rerank_lexical_weight = rerank_lexical_weight
        self.rerank_page_weight = rerank_page_weight
        self.hybrid_enabled = hybrid_enabled
        self.hybrid_candidate_pool = hybrid_candidate_pool
        self._lexical_rows: list[
            tuple[str, str, Mapping[str, Any], set[str]]
        ] | None = None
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
        self._lexical_rows = None

    def add_documents(
        self, documents: Sequence[Document], ids: Sequence[str]
    ) -> None:
        if len(documents) != len(ids):
            raise ValueError("Every document must have one deterministic ID.")
        if not documents:
            return
        self._store.add_documents(documents=list(documents), ids=list(ids))
        self._lexical_rows = None

    def _all_lexical_rows(self) -> list[tuple[str, str, Mapping[str, Any], set[str]]]:
        if self._lexical_rows is None:
            collection = chromadb.PersistentClient(
                path=str(self.persist_directory)
            ).get_collection(self.collection_name)
            payload = collection.get(include=["documents", "metadatas"])
            documents = payload.get("documents") or []
            metadatas = payload.get("metadatas") or []
            self._lexical_rows = [
                (str(identifier), str(content), metadata or {}, _lexical_terms(str(content)))
                for identifier, content, metadata in zip(
                    payload.get("ids") or [], documents, metadatas
                )
            ]
        return self._lexical_rows

    def _hybrid_chunks(
        self,
        query: str,
        *,
        filters: Mapping[str, str],
        requested_crop: str | None,
    ) -> list[RetrievedChunk]:
        query_terms = _lexical_terms(query)
        if not query_terms:
            return []
        candidates = []
        for identifier, content, metadata, terms in self._all_lexical_rows():
            if filters and not _metadata_matches(metadata, filters):
                continue
            if requested_crop and not explicitly_supports_crop(content, requested_crop):
                continue
            coverage = len(query_terms.intersection(terms)) / len(query_terms)
            if coverage:
                candidates.append((coverage, identifier, content, metadata))
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[: self.hybrid_candidate_pool]
        if not selected:
            return []

        collection = chromadb.PersistentClient(
            path=str(self.persist_directory)
        ).get_collection(self.collection_name)
        embedding_payload = collection.get(
            ids=[identifier for _, identifier, _, _ in selected],
            include=["embeddings"],
        )
        embedding_ids = embedding_payload.get("ids") or []
        stored_embeddings = embedding_payload.get("embeddings")
        embeddings_by_id = dict(
            zip(embedding_ids, [] if stored_embeddings is None else stored_embeddings)
        )
        query_embedding = self.embeddings.embed_query(query)
        query_norm = math.sqrt(sum(value * value for value in query_embedding)) or 1.0
        chunks = []
        for _, identifier, content, metadata in selected:
            embedding = embeddings_by_id.get(identifier)
            if embedding is None:
                continue
            embedding_norm = math.sqrt(sum(float(value) ** 2 for value in embedding)) or 1.0
            cosine = sum(
                float(left) * float(right)
                for left, right in zip(query_embedding, embedding)
            ) / (query_norm * embedding_norm)
            chunks.append(
                RetrievedChunk(
                    content=content,
                    source=str(metadata.get("source", "unknown")),
                    page=int(metadata.get("page", 0)),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    relevance=max(0.0, min(1.0, cosine)),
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
        return chunks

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

        normalized_filters = normalize_retrieval_filters(filters)
        where = build_chroma_filter(normalized_filters)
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
        requested_crop = normalized_filters.get("crop")
        if requested_crop:
            chunks = [
                chunk
                for chunk in chunks
                if explicitly_supports_crop(chunk.content, requested_crop)
            ]
        if self.hybrid_enabled:
            hybrid_chunks = self._hybrid_chunks(
                query,
                filters=normalized_filters,
                requested_crop=requested_crop,
            )
            seen = {(chunk.source, chunk.page, chunk.chunk_index) for chunk in chunks}
            chunks.extend(
                chunk
                for chunk in hybrid_chunks
                if (chunk.source, chunk.page, chunk.chunk_index) not in seen
            )
        if self.rerank_enabled:
            chunks = rerank_chunks(
                query,
                chunks,
                lexical_weight=self.rerank_lexical_weight,
                page_weight=self.rerank_page_weight,
            )
        if chunks:
            top = chunks[0]
            lexical_coverage = len(
                _lexical_terms(query).intersection(_lexical_terms(top.content))
            ) / (len(_lexical_terms(query)) or 1)
            if top.relevance < self.min_relevance and lexical_coverage < 0.25:
                return []
        return chunks[:k]
