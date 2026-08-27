from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.config import RAGSettings
from src.rag.models import GroqConfigurationError, build_chat_model


def settings(tmp_path: Path) -> RAGSettings:
    return RAGSettings.from_env(
        persist_directory=tmp_path / "chroma",
        groq_api_key=None,
    )


def test_groq_key_is_required(tmp_path: Path) -> None:
    with pytest.raises(GroqConfigurationError, match="GROQ_API_KEY"):
        build_chat_model(settings(tmp_path))


def test_groq_model_can_use_a_runtime_key(tmp_path: Path) -> None:
    model = build_chat_model(
        settings(tmp_path),
        api_key="temporary-test-key",
        model="openai/gpt-oss-20b",
    )

    assert model.model_name == "openai/gpt-oss-20b"
