"""Settings used by the RAG application."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path_from_env(name: str, default: str) -> Path:
    raw_path = Path(os.getenv(name, default)).expanduser()
    if not raw_path.is_absolute():
        raw_path = PROJECT_ROOT / raw_path
    return raw_path.resolve()


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, received {raw_value!r}.") from error
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return value


def _bounded_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, received {raw_value!r}.") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _boolean(name: str, default: bool) -> bool:
    raw_value = os.getenv(name, str(default)).strip().casefold()
    if raw_value in {"1", "true", "yes", "on"}:
        return True
    if raw_value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, received {raw_value!r}.")


@dataclass(frozen=True, slots=True)
class RAGSettings:
    """Settings shared by the indexer, graph, CLI, and Streamlit app."""

    project_root: Path
    data_dir: Path
    persist_directory: Path
    collection_name: str
    groq_api_key: str | None
    groq_model: str
    embedding_model: str
    embedding_device: str
    top_k: int
    chunk_size: int
    chunk_overlap: int
    max_context_tokens: int
    max_prediction_context_chars: int
    max_history_messages: int = 8
    min_relevance: float = 0.62
    rerank_enabled: bool = True
    rerank_candidate_pool: int = 50
    rerank_lexical_weight: float = 0.4
    rerank_page_weight: float = 0.5
    hybrid_enabled: bool = True
    hybrid_candidate_pool: int = 20
    region_match_boost: float = 0.25
    scope_guard_enabled: bool = True

    @classmethod
    def from_env(cls, **overrides: object) -> "RAGSettings":
        """Read settings from `.env` and apply any supplied overrides."""

        load_dotenv(PROJECT_ROOT / ".env", override=False)
        settings = cls(
            project_root=PROJECT_ROOT,
            data_dir=_path_from_env("RAG_DATA_DIR", "data/knowledge"),
            persist_directory=_path_from_env("CHROMA_PERSIST_DIR", ".chroma"),
            collection_name=os.getenv(
                "CHROMA_COLLECTION", "multisource-agri-bge-base-en-v1-5-c500-v1"
            ).strip(),
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"
            ).strip(),
            embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu").strip(),
            top_k=_positive_int("RAG_TOP_K", 5),
            chunk_size=_positive_int("RAG_CHUNK_SIZE", 500),
            chunk_overlap=_positive_int("RAG_CHUNK_OVERLAP", 80),
            max_context_tokens=_positive_int("RAG_CONTEXT_MAX_TOKENS", 4000),
            max_prediction_context_chars=_positive_int(
                "RAG_PREDICTION_CONTEXT_MAX_CHARS", 6000
            ),
            min_relevance=_bounded_float(
                "RAG_MIN_RELEVANCE", 0.62, minimum=0.0, maximum=1.0
            ),
            rerank_enabled=_boolean("RAG_RERANK_ENABLED", True),
            rerank_candidate_pool=_positive_int("RAG_RERANK_CANDIDATES", 50),
            rerank_lexical_weight=_bounded_float(
                "RAG_RERANK_LEXICAL_WEIGHT", 0.4, minimum=0.0, maximum=2.0
            ),
            rerank_page_weight=_bounded_float(
                "RAG_RERANK_PAGE_WEIGHT", 0.5, minimum=0.0, maximum=1.0
            ),
            hybrid_enabled=_boolean("RAG_HYBRID_ENABLED", True),
            hybrid_candidate_pool=_positive_int("RAG_HYBRID_CANDIDATES", 20),
            region_match_boost=_bounded_float(
                "RAG_REGION_MATCH_BOOST", 0.25, minimum=0.0, maximum=1.0
            ),
            scope_guard_enabled=_boolean("RAG_SCOPE_GUARD_ENABLED", True),
        )
        if overrides:
            settings = replace(settings, **overrides)
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.collection_name:
            raise ValueError("CHROMA_COLLECTION cannot be empty.")
        if not 500 <= self.chunk_size <= 800:
            raise ValueError("RAG_CHUNK_SIZE must be between 500 and 800 tokens.")
        if not 50 <= self.chunk_overlap <= 100:
            raise ValueError("RAG_CHUNK_OVERLAP must be between 50 and 100 tokens.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        if self.rerank_candidate_pool < self.top_k:
            raise ValueError("RAG_RERANK_CANDIDATES must be at least RAG_TOP_K.")
        if self.hybrid_candidate_pool < self.top_k:
            raise ValueError("RAG_HYBRID_CANDIDATES must be at least RAG_TOP_K.")
        if not self.groq_model:
            raise ValueError("GROQ_MODEL cannot be empty.")
