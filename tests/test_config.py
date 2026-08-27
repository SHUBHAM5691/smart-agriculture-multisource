from __future__ import annotations

import pytest

from src.rag.config import RAGSettings


def test_default_settings_point_to_repo_corpus() -> None:
    settings = RAGSettings.from_env()

    assert settings.data_dir.name == "knowledge"
    assert settings.data_dir.is_dir()
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 80
    assert settings.max_context_tokens == 4000
    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.min_relevance == 0.62
    assert settings.rerank_enabled is True
    assert settings.rerank_candidate_pool == 50
    assert settings.hybrid_enabled is True
    assert settings.hybrid_candidate_pool == 20
    assert settings.region_match_boost == 0.25
    assert settings.scope_guard_enabled is True


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="between 500 and 800"):
        RAGSettings.from_env(chunk_size=900)

    with pytest.raises(ValueError, match="between 50 and 100"):
        RAGSettings.from_env(chunk_overlap=40)


def test_rerank_pool_must_cover_top_k() -> None:
    with pytest.raises(ValueError, match="must be at least RAG_TOP_K"):
        RAGSettings.from_env(top_k=10, rerank_candidate_pool=5)
