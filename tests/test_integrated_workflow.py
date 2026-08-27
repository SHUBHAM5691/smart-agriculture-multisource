from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from orchestrator.workflow import answer_question, generate_prediction


@patch("orchestrator.workflow.add_message")
@patch("orchestrator.workflow.store_prediction")
@patch("orchestrator.workflow.RealCropModel")
def test_prediction_stores_model_output_and_shap(crop_model, store_prediction, add_message):
    crop_model.return_value.predict.return_value = {
        "crop": "rice",
        "confidence": 0.91,
        "class_probabilities": {"rice": 0.91},
        "model_name": "crop-model",
        "model_version": "v2-tuned",
        "explanation": {
            "type": "shap",
            "top_factors": [{"label": "Rainfall", "contribution": 0.3}],
            "warning": "SHAP is model attribution, not causation.",
        },
    }

    result = generate_prediction("crop", {"rainfall": 200})

    assert result["prediction"]["crop"] == "rice"
    assert result["prediction"]["explanation"]["type"] == "shap"
    store_prediction.assert_called_once_with(result["prediction"])
    assert add_message.call_count == 2


@patch("orchestrator.workflow.add_message")
@patch("orchestrator.workflow.retrieve_live_advisory")
@patch("orchestrator.workflow.get_memory")
def test_live_advisory_enters_the_langgraph_as_a_cited_source(
    get_memory, retrieve_live_advisory, _add_message
):
    get_memory.return_value = {
        "messages": [],
        "prediction": {
            "type": "crop",
            "crop": "rice",
            "inputs": {"advisory_state": "Maharashtra", "season": "Kharif"},
        },
    }
    retrieve_live_advisory.return_value = (
        [
            {
                "content": "Rain is forecast; delay irrigation.",
                "source": "IMD current agromet advisory - Maharashtra",
                "source_url": "https://mausam.imd.gov.in/advisory.pdf",
                "state": "Maharashtra",
            }
        ],
        None,
    )
    graph = MagicMock()
    graph.invoke.return_value = {
        "messages": [AIMessage(content="Delay irrigation [1].")],
        "sources": [{"citation": 1, "live": True}],
        "context_tokens": 20,
        "standalone_query": "current rice weather advice Maharashtra",
    }

    result = answer_question(
        "What is today's weather advice?",
        graph=graph,
        thread_id="test-thread",
    )

    graph_input = graph.invoke.call_args.args[0]
    assert graph_input["supplemental_chunks"][0].live is True
    assert graph_input["retrieval_filters"]["region"] == "Maharashtra"
    assert graph_input["prediction_context"]["predicted_crop"] == "rice"
    assert "inputs" not in graph_input["prediction_context"]
    assert result["answer"] == "Delay irrigation [1]."
    assert result["trace"]["live_imd"] is True


@patch("orchestrator.workflow.add_message")
@patch("orchestrator.workflow.retrieve_live_advisory")
@patch("orchestrator.workflow.get_memory")
def test_live_failure_abstains_instead_of_using_static_or_prediction_values(
    get_memory, retrieve_live_advisory, add_message
):
    get_memory.return_value = {
        "messages": [],
        "prediction": {
            "type": "crop",
            "crop": "rice",
            "inputs": {
                "advisory_state": "Tamil Nadu",
                "rainfall": 200,
                "humidity": 80,
            },
        },
    }
    retrieve_live_advisory.return_value = (
        [],
        "RuntimeError: IMD returned no readable current PDF bulletin",
    )
    graph = MagicMock()

    result = answer_question(
        "What is the current rain advisory?",
        graph=graph,
        thread_id="test-thread",
    )

    graph.invoke.assert_not_called()
    assert result["rag_sources"] == []
    assert result["trace"]["abstained"] is True
    assert "will not present stored documents or prediction inputs" in result["answer"]
    assert "200" not in result["answer"]
    add_message.assert_called_with("assistant", result["answer"])


@patch("orchestrator.workflow.add_message")
@patch("orchestrator.workflow.get_memory")
def test_prediction_why_is_deterministic_and_only_knowledge_clause_reaches_rag(
    get_memory, _add_message
):
    get_memory.return_value = {
        "messages": [],
        "prediction": {
            "type": "crop",
            "crop": "rice",
            "inputs": {"advisory_state": "Tamil Nadu", "rainfall": 200},
            "explanation": {
                "top_factors": [
                    {"label": "Rainfall"},
                    {"label": "Potassium"},
                    {"label": "Humidity"},
                ]
            },
        },
    }
    graph = MagicMock()
    graph.invoke.return_value = {
        "messages": [AIMessage(content="Apply basal phosphorus before sowing [1].")],
        "sources": [{"citation": 1}],
        "context_tokens": 20,
        "standalone_query": "rice field preparation before sowing",
    }

    result = answer_question(
        "Why was rice recommended, and what should I do before sowing?",
        graph=graph,
        thread_id="test-thread",
    )

    graph_input = graph.invoke.call_args.args[0]
    assert graph_input["messages"][0].content == "what should I do before sowing?"
    assert graph_input["prediction_context"] == {}
    assert "200" not in result["answer"]
    assert "Rainfall, Potassium, Humidity [prediction]" in result["answer"]
    assert "do not prove agricultural suitability" in result["answer"]
    assert result["answer"].endswith("Apply basal phosphorus before sowing [1].")
