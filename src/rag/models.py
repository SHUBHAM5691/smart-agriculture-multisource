"""Groq chat model setup."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from src.rag.config import RAGSettings


class GroqConfigurationError(ValueError):
    """Raised when Groq is not configured."""


def build_chat_model(
    settings: RAGSettings,
    *,
    model: str | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Create the Groq model used to write answers."""

    from langchain_groq import ChatGroq

    selected_key = api_key or settings.groq_api_key
    if not selected_key:
        raise GroqConfigurationError(
            "GROQ_API_KEY is not configured. Set it in .env or enter it "
            "in the Streamlit sidebar."
        )
    return ChatGroq(
        api_key=selected_key,
        model=model or settings.groq_model,
        temperature=0,
        timeout=60,
        max_retries=2,
    )
