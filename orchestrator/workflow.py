"""Prediction and question-answering workflow used by the Streamlit app."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage

from memory.session_manager import add_message, get_memory, store_prediction
from prediction.fertilizer_subprocess import predict_fertilizer
from prediction.real_model import RealCropModel
from prediction.yield_subprocess import predict_yield
from src.rag.imd_advisory import (
    identify_state,
    retrieve_live_advisory,
    wants_live_advisory,
)
from src.rag.vector_store import RetrievedChunk


logger = logging.getLogger(__name__)

PREDICTION_EXPLANATION_PATTERN = re.compile(
    r"\b(why|explain|reason)\b.*\b(recommend|recommended|predict|predicted|result|chosen|chose)\b",
    flags=re.IGNORECASE,
)
KNOWLEDGE_CLAUSE_PATTERN = re.compile(
    r"\b(?:and|;)\s+(?=(?:what|how|when|which)\b)",
    flags=re.IGNORECASE,
)


def format_prediction_answer(prediction: dict[str, Any]) -> str:
    if prediction["type"] == "fertilizer":
        answer = (
            "Recommended fertilizer: "
            f"**{prediction.get('display_name') or prediction.get('prediction')}**"
        )
    elif prediction["type"] == "yield":
        answer = (
            f"Estimated yield: **{prediction.get('prediction'):.3f} "
            f"{prediction.get('unit', '')}**"
        )
    else:
        answer = f"Recommended crop: **{prediction.get('crop')}**"

    factors = prediction.get("explanation", {}).get("top_factors", [])
    if factors:
        names = ", ".join(item["label"] for item in factors[:3])
        answer += f"\n\nThe strongest model signals were {names}."
    return answer


def generate_prediction(prediction_type: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Run one trained model, calculate SHAP values, and store the result."""

    add_message("user", f"predict {prediction_type}")
    try:
        if prediction_type == "crop":
            output = RealCropModel().predict(inputs)
            prediction = {
                "type": "crop",
                "crop": output["crop"],
                "confidence": output["confidence"],
                "class_probabilities": output["class_probabilities"],
                "model_name": output["model_name"],
                "model_version": output["model_version"],
                "inputs": inputs,
                "explanation": output["explanation"],
            }
        elif prediction_type == "fertilizer":
            output = predict_fertilizer(inputs)
            prediction = {
                "type": "fertilizer",
                "prediction": output.get("prediction"),
                "display_name": output.get("display_name"),
                "confidence": output.get("confidence"),
                "model_name": output.get("model_name"),
                "model_version": output.get("model_version"),
                "inputs": inputs,
                "explanation": output["explanation"],
            }
        elif prediction_type == "yield":
            output = predict_yield(inputs)
            prediction = {
                "type": "yield",
                "prediction": output.get("prediction"),
                "unit": output.get("unit"),
                "model_name": output.get("model_name"),
                "model_version": output.get("model_version"),
                "inputs": inputs,
                "explanation": output["explanation"],
            }
        else:
            raise ValueError(f"Unknown prediction type: {prediction_type}")

        store_prediction(prediction)
        answer = format_prediction_answer(prediction)
        warning = prediction.get("explanation", {}).get("warning")
        if warning:
            answer += f"\n\n*Note: {warning}*"
        add_message("assistant", answer)
        return {"answer": answer, "prediction": prediction}
    except Exception as exc:
        logger.exception("Prediction failed")
        answer = "The prediction could not be completed. Check the inputs and try again."
        add_message("assistant", answer)
        return {
            "answer": answer,
            "prediction": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _prediction_filters(prediction: dict[str, Any] | None) -> dict[str, str]:
    if not prediction:
        return {}
    inputs = prediction.get("inputs", {})
    crop = prediction.get("crop") or inputs.get("crop_type") or inputs.get("crop")
    return {
        key: str(value)
        for key, value in {
            "crop": crop,
            "region": inputs.get("advisory_state") or inputs.get("state"),
            "season": inputs.get("season"),
        }.items()
        if value and str(value).strip()
    }


def _grounded_prediction_context(
    prediction: dict[str, Any] | None,
) -> dict[str, Any]:
    """Expose model output and SHAP signals without unverified raw field values."""

    if not prediction:
        return {}
    inputs = prediction.get("inputs", {})
    explanation = prediction.get("explanation", {})
    return {
        key: value
        for key, value in {
            "type": prediction.get("type"),
            "predicted_crop": prediction.get("crop"),
            "prediction": prediction.get("prediction"),
            "display_name": prediction.get("display_name"),
            "confidence": prediction.get("confidence"),
            "model_name": prediction.get("model_name"),
            "model_version": prediction.get("model_version"),
            "advisory_location": (
                inputs.get("advisory_state") or inputs.get("state")
            ),
            "shap_top_factors": explanation.get("top_factors", []),
            "shap_warning": explanation.get("warning"),
        }.items()
        if value not in (None, "", [], {})
    }


def _prediction_explanation_answer(
    question: str,
    prediction: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Separate deterministic SHAP explanation from an optional knowledge question."""

    if not prediction or not PREDICTION_EXPLANATION_PATTERN.search(question):
        return None, question
    parts = KNOWLEDGE_CLAUSE_PATTERN.split(question, maxsplit=1)
    knowledge_question = parts[1].strip() if len(parts) == 2 else None
    if prediction.get("type") == "crop":
        outcome = f"crop model predicted {prediction.get('crop')}"
    elif prediction.get("type") == "fertilizer":
        outcome = (
            "fertilizer model predicted "
            f"{prediction.get('display_name') or prediction.get('prediction')}"
        )
    else:
        outcome = f"yield model returned {prediction.get('prediction')}"
    factors = prediction.get("explanation", {}).get("top_factors", [])
    labels = [str(item.get("label")) for item in factors[:3] if item.get("label")]
    factor_text = ", ".join(labels) if labels else "the recorded model features"
    answer = (
        f"The {outcome}. Its strongest SHAP signals were {factor_text} [prediction]. "
        "These signals explain the model calculation; they do not prove agricultural "
        "suitability or cause and effect."
    )
    return answer, knowledge_question


def _live_chunks(documents: list[dict[str, Any]]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            content=str(document["content"]),
            source=str(document.get("source") or "IMD current agromet advisory"),
            page=int(document.get("page") or 0),
            chunk_index=index,
            relevance=1.0,
            crop="general",
            region=str(document.get("state") or "india").casefold(),
            season="current",
            organization="imd",
            document_version="live",
            source_url=str(document.get("source_url") or ""),
            live=True,
        )
        for index, document in enumerate(documents)
    ]


def answer_question(
    question: str,
    *,
    graph,
    thread_id: str,
    response_language: str | None = None,
) -> dict[str, Any]:
    """Answer through LangGraph, adding a current IMD bulletin when requested."""

    add_message("user", question)
    memory = get_memory()
    prediction = memory.get("prediction")
    inputs = (prediction or {}).get("inputs", {})
    advisory_state = (
        identify_state(question)
        or inputs.get("advisory_state")
        or inputs.get("state")
    )
    live_documents: list[dict[str, Any]] = []
    live_error = None
    prediction_answer, knowledge_question = _prediction_explanation_answer(
        question, prediction
    )
    if prediction_answer and not knowledge_question:
        add_message("assistant", prediction_answer)
        return {
            "answer": prediction_answer,
            "rag_sources": [],
            "trace": {"prediction_only": True},
        }
    graph_question = knowledge_question or question
    if wants_live_advisory(graph_question):
        live_documents, live_error = retrieve_live_advisory(graph_question, prediction)
        if not live_documents:
            location = str(advisory_state or "the selected state")
            answer = (
                f"I could not retrieve a readable current IMD bulletin for {location}, "
                "so I will not present stored documents or prediction inputs as current "
                "weather. Please try again later or check the official IMD agromet service."
            )
            add_message("assistant", answer)
            return {
                "answer": answer,
                "rag_sources": [],
                "trace": {
                    "advisory_state": advisory_state,
                    "live_imd": False,
                    "live_error": live_error,
                    "response_language": response_language,
                    "abstained": True,
                },
            }

    try:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=graph_question)],
                "retrieval_filters": _prediction_filters(prediction),
                "prediction_context": (
                    {} if prediction_answer else _grounded_prediction_context(prediction)
                ),
                "supplemental_chunks": _live_chunks(live_documents),
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        document_answer = str(result["messages"][-1].content)
        answer = (
            f"{prediction_answer}\n\n{document_answer}"
            if prediction_answer
            else document_answer
        )
        add_message("assistant", answer)
        return {
            "answer": answer,
            "rag_sources": result.get("sources", []),
            "trace": {
                "standalone_query": result.get("standalone_query"),
                "context_tokens": result.get("context_tokens", 0),
                "advisory_state": advisory_state,
                "live_imd": bool(live_documents),
                "live_error": live_error,
                "response_language": response_language,
            },
        }
    except Exception as exc:
        logger.exception("Question answering failed")
        answer = "I could not answer that question right now. Please try again."
        add_message("assistant", answer)
        return {
            "answer": answer,
            "rag_sources": [],
            "trace": {"error": f"{type(exc).__name__}: {exc}"},
        }
