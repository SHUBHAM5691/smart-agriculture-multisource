from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from src.rag.config import RAGSettings
from src.rag.graph import (
    build_rag_graph,
    ensure_source_citation,
    fit_chunks_to_token_budget,
    normalize_answer_citations,
    select_generation_evidence,
)
from src.rag.vector_store import RetrievedChunk


class RecordingChatModel(BaseChatModel):
    responses: list[str]
    prompts: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-test-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.prompts.append(messages)
        response = self.responses.pop(0)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=response))]
        )


class StaticRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.filters: list[Mapping[str, str] | None] = []

    def search(
        self,
        query: str,
        *,
        k: int,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        self.filters.append(filters)
        return [
            RetrievedChunk(
                content="Rice requires water management according to crop stage.",
                source="TNAU/AGRICULTURE.pdf",
                page=25,
                chunk_index=0,
                relevance=0.91,
            )
        ][:k]


def settings(tmp_path: Path) -> RAGSettings:
    return RAGSettings.from_env(
        persist_directory=tmp_path / "chroma",
        top_k=3,
        max_history_messages=6,
    )


def test_first_turn_retrieves_and_returns_sources(tmp_path: Path) -> None:
    llm = RecordingChatModel(responses=["Use stage-specific water management [1]."])
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="How should rice be irrigated?")]},
        config={"configurable": {"thread_id": "first-turn"}},
    )

    assert retriever.queries == ["How should rice be irrigated?"]
    assert retriever.filters == [{"crop": "rice"}]
    assert result["messages"][-1].content.endswith("[1].")
    assert result["sources"][0]["source"] == "TNAU/AGRICULTURE.pdf"
    assert len(llm.prompts) == 1


def test_follow_up_is_rewritten_with_checkpointed_history(tmp_path: Path) -> None:
    llm = RecordingChatModel(
        responses=[
            "Initial grounded answer [1].",
            "rice irrigation during flowering",
            "Flowering-stage answer [1].",
        ]
    )
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )
    config = {"configurable": {"thread_id": "conversation"}}

    graph.invoke(
        {"messages": [HumanMessage(content="Tell me about rice irrigation.")]},
        config=config,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="What about during flowering?")]},
        config=config,
    )

    assert retriever.queries[-1] == "rice irrigation during flowering"
    assert result["messages"][-1].content == "Flowering-stage answer [1]."
    assert len(result["messages"]) == 4


def test_filters_and_prediction_context_reach_the_answer_prompt(
    tmp_path: Path,
) -> None:
    llm = RecordingChatModel(responses=["Use the model result with source [1]."])
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )

    graph.invoke(
        {
            "messages": [HumanMessage(content="Explain the recommendation.")],
            "retrieval_filters": {
                "crop": "rice",
                "region": "tamil nadu",
                "season": "kharif",
            },
            "prediction_context": {
                "crop": {
                    "prediction": "rice",
                    "confidence": 0.94,
                    "shap": [{"feature": "rainfall", "impact": 0.31}],
                }
            },
        },
        config={"configurable": {"thread_id": "prediction-context"}},
    )

    assert retriever.filters[0] == {
        "crop": "rice",
        "region": "tamil nadu",
        "season": "kharif",
    }
    assert retriever.filters[-1] == {"crop": "rice", "season": "kharif"}
    prompt = str(llm.prompts[-1][-1].content)
    assert '"prediction": "rice"' in prompt
    assert '"feature": "rainfall"' in prompt
    assert "NOT LIVE OR OBSERVED CONDITIONS" in prompt


def test_indic_question_is_translated_for_retrieval(
    tmp_path: Path,
) -> None:
    llm = RecordingChatModel(
        responses=[
            "rice irrigation during flowering",
            "फूल आने पर चरण के अनुसार सिंचाई करें [1]।",
        ]
    )
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="धान में फूल आने पर सिंचाई कैसे करें?")]},
        config={"configurable": {"thread_id": "hindi-question"}},
    )

    assert retriever.queries == ["rice irrigation during flowering"]
    assert result["messages"][-1].content.startswith("फूल आने पर")
    assert len(llm.prompts) == 2


def test_context_is_trimmed_to_the_token_budget() -> None:
    chunks = [
        RetrievedChunk(
            content="rice irrigation guidance " * 200,
            source="TNAU/AGRICULTURE.pdf",
            page=25,
            chunk_index=0,
            relevance=0.9,
            crop="rice",
            region="tamil nadu",
            season="kharif",
        )
    ]

    selected, used_tokens = fit_chunks_to_token_budget(chunks, max_tokens=80)

    assert len(selected) == 1
    assert used_tokens <= 80
    assert len(selected[0].content) < len(chunks[0].content)


def test_treatment_question_uses_one_source_page() -> None:
    chunks = [
        RetrievedChunk(
            content="Treat rice seed with Pseudomonas.",
            source="kerala.pdf",
            page=10,
            chunk_index=0,
            relevance=0.9,
        ),
        RetrievedChunk(
            content="Treat rice seed with Carbendazim.",
            source="jharkhand.pdf",
            page=20,
            chunk_index=0,
            relevance=0.88,
        ),
    ]

    selected = select_generation_evidence(
        "How should rice seed be treated before sowing?", chunks
    )

    assert [chunk.source for chunk in selected] == ["kerala.pdf"]


def test_decorative_citations_are_normalized() -> None:
    assert normalize_answer_citations("Use this treatment【5】.") == (
        "Use this treatment[5]."
    )


def test_missing_or_invalid_citation_gets_retrieved_source_list() -> None:
    assert ensure_source_citation("Use stage-specific irrigation.", 2).endswith(
        "Retrieved sources: [1] [2]"
    )
    assert ensure_source_citation("Use stage-specific irrigation [9].", 2).endswith(
        "Retrieved sources: [1] [2]"
    )
    assert ensure_source_citation("Use stage-specific irrigation [2].", 2).endswith(
        "[2]."
    )


def test_out_of_scope_question_abstains_without_retrieval(tmp_path: Path) -> None:
    llm = RecordingChatModel(responses=[])
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="What is tomorrow's tomato price?")]},
        config={"configurable": {"thread_id": "out-of-scope"}},
    )

    assert retriever.queries == []
    assert result["sources"] == []
    assert "current market" in result["messages"][-1].content


def test_live_advisory_is_grounded_even_when_scope_guard_rejects_live_queries(
    tmp_path: Path,
) -> None:
    llm = RecordingChatModel(responses=["Delay irrigation because rain is forecast [1]."])
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )
    live_chunk = RetrievedChunk(
        content="The current Maharashtra bulletin forecasts rain and advises delaying irrigation.",
        source="IMD current agromet advisory - Maharashtra",
        page=0,
        chunk_index=0,
        relevance=1.0,
        region="maharashtra",
        source_url="https://mausam.imd.gov.in/",
        live=True,
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="What is today's weather advice in Maharashtra?")],
            "supplemental_chunks": [live_chunk],
        },
        config={"configurable": {"thread_id": "live-advisory"}},
    )

    assert result["messages"][-1].content.endswith("[1].")
    assert result["sources"][0]["live"] is True
    assert result["sources"][0]["source_url"].startswith("https://mausam.imd.gov.in")
    assert "LIVE OFFICIAL BULLETIN" in str(llm.prompts[-1][-1].content)


def test_region_filter_falls_back_to_national_retrieval(tmp_path: Path) -> None:
    llm = RecordingChatModel(responses=["Use stage-specific irrigation [1]."])

    class FallbackRetriever(StaticRetriever):
        def search(self, query: str, *, k: int, filters=None):
            self.queries.append(query)
            self.filters.append(filters)
            if filters and filters.get("region"):
                return []
            return super().search(query, k=k, filters=filters)

    retriever = FallbackRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )
    graph.invoke(
        {
            "messages": [HumanMessage(content="How should rice be irrigated?")],
            "retrieval_filters": {"crop": "rice", "region": "maharashtra"},
        },
        config={"configurable": {"thread_id": "region-fallback"}},
    )

    assert retriever.filters[0] == {"crop": "rice", "region": "maharashtra"}
    assert retriever.filters[-1] == {"crop": "rice"}


def test_valid_question_after_abstention_is_retrieved(tmp_path: Path) -> None:
    llm = RecordingChatModel(
        responses=[
            "rice irrigation after transplanting",
            "Use stage-specific irrigation [1].",
        ]
    )
    retriever = StaticRetriever()
    graph = build_rag_graph(
        llm=llm, retriever=retriever, settings=settings(tmp_path)
    )
    config = {"configurable": {"thread_id": "abstention-follow-up"}}

    graph.invoke(
        {"messages": [HumanMessage(content="What is tomorrow's tomato price?")]},
        config=config,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="How should rice be irrigated?")]},
        config=config,
    )

    assert retriever.queries == ["rice irrigation after transplanting"]
    assert result["sources"][0]["source"] == "TNAU/AGRICULTURE.pdf"
