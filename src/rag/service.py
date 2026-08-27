"""High-level constructors shared by CLI and UI entry points."""

from __future__ import annotations

from src.rag.config import RAGSettings
from src.rag.embeddings import build_embeddings
from src.rag.graph import build_memory_saver, build_rag_graph
from src.rag.models import build_chat_model
from src.rag.vector_store import ChromaRetriever


def build_retriever(settings: RAGSettings) -> ChromaRetriever:
    return ChromaRetriever(
        persist_directory=settings.persist_directory,
        collection_name=settings.collection_name,
        embeddings=build_embeddings(settings),
        min_relevance=settings.min_relevance,
        rerank_enabled=settings.rerank_enabled,
        rerank_candidate_pool=settings.rerank_candidate_pool,
        rerank_lexical_weight=settings.rerank_lexical_weight,
        rerank_page_weight=settings.rerank_page_weight,
        hybrid_enabled=settings.hybrid_enabled,
        hybrid_candidate_pool=settings.hybrid_candidate_pool,
    )


def build_service_graph(
    settings: RAGSettings,
    retriever: ChromaRetriever,
    *,
    model: str | None = None,
    api_key: str | None = None,
):
    llm = build_chat_model(settings, model=model, api_key=api_key)
    return build_rag_graph(
        llm=llm,
        retriever=retriever,
        settings=settings,
        checkpointer=build_memory_saver(),
    )
