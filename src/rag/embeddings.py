"""Local embeddings used by the Chroma index."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from src.rag.config import RAGSettings


BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


def build_embeddings(settings: RAGSettings) -> Embeddings:
    """Load normalized BGE embeddings for documents and retrieval queries."""

    from langchain_huggingface import HuggingFaceEmbeddings

    query_kwargs: dict[str, object] = {"normalize_embeddings": True}
    if settings.embedding_model.endswith("-en-v1.5"):
        query_kwargs["prompt"] = BGE_QUERY_PROMPT

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs=query_kwargs,
        show_progress=False,
    )
