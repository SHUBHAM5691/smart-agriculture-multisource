"""Prediction and question-answering workflow used by the Streamlit app."""

from __future__ import annotations

import logging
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
    if wants_live_advisory(question):
        live_documents, live_error = retrieve_live_advisory(question, prediction)

    try:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "retrieval_filters": _prediction_filters(prediction),
                "prediction_context": prediction or {},
                "supplemental_chunks": _live_chunks(live_documents),
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        answer = str(result["messages"][-1].content)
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
