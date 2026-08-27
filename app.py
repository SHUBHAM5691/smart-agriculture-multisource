import hashlib
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from streamlit_geolocation import streamlit_geolocation
except ImportError:  # Keep manual location available if the optional component is unavailable.
    streamlit_geolocation = None

from memory.session_manager import clear_session, get_prediction, initialize_session
from location.service import LocationError, normalize_state, reverse_geocode
from orchestrator.workflow import answer_question, generate_prediction
from src.rag.config import RAGSettings
from src.rag.indexer import index_documents
from src.rag.models import GroqConfigurationError
from src.rag.service import build_retriever, build_service_graph
from utils.config import settings
from voice import (
    VoiceError,
    normalize_transcript,
    resolve_language,
    synthesize_speech,
    transcribe_audio,
)


DEFAULT_VALUES = {
    "crop_n": 90.0, "crop_p": 42.0, "crop_k": 43.0, "crop_temperature": 25.0,
    "crop_humidity": 80.0, "crop_ph": 6.5, "crop_rainfall": 200.0,
    "fert_soil_ph": 6.2, "fert_soil_moisture": 35.0, "fert_organic_carbon": 1.0,
    "fert_ec": 0.2, "fert_nitrogen": 80.0, "fert_phosphorus": 40.0,
    "fert_potassium": 50.0, "fert_temperature": 28.0, "fert_humidity": 70.0,
    "fert_rainfall": 180.0, "fert_used_last": 100.0, "fert_yield_last": 3.0,
    "yield_year": 2024, "yield_area": 1.0, "yield_production": 1.0,
    "yield_rainfall": 1200.0, "yield_fertilizer": 100.0, "yield_pesticide": 10.0,
}

PRESETS = {
    "Crop": {
        "Rice-like conditions": {
            "crop_n": 90.0, "crop_p": 42.0, "crop_k": 43.0,
            "crop_temperature": 25.0, "crop_humidity": 80.0,
            "crop_ph": 6.5, "crop_rainfall": 200.0,
        },
        "Maize-like conditions": {
            "crop_n": 78.0, "crop_p": 45.0, "crop_k": 20.0,
            "crop_temperature": 24.0, "crop_humidity": 65.0,
            "crop_ph": 6.4, "crop_rainfall": 85.0,
        },
    },
    "Fertilizer": {
        "Rice nutrient example": {
            "fert_soil_ph": 6.2, "fert_soil_moisture": 35.0,
            "fert_organic_carbon": 1.0, "fert_ec": 0.2,
            "fert_nitrogen": 80.0, "fert_phosphorus": 40.0,
            "fert_potassium": 50.0, "fert_temperature": 28.0,
            "fert_humidity": 70.0, "fert_rainfall": 180.0,
            "fert_soil_type": "Clay", "fert_crop_type": "Rice",
            "fert_season": "Kharif", "fert_growth_stage": "Vegetative",
            "fert_irrigation": "Canal", "fert_previous_crop": "Wheat",
            "fert_region": "South", "fert_used_last": 100.0,
            "fert_yield_last": 3.0,
        },
    },
    "Yield": {
        "Rice retrospective example": {
            "yield_crop": "Rice", "yield_season": "Kharif     ",
            "yield_state": "Tamil Nadu", "yield_year": 2024,
            "yield_area": 1.0, "yield_production": 1.0,
            "yield_rainfall": 1200.0, "yield_fertilizer": 100.0,
            "yield_pesticide": 10.0,
        },
    },
}

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands", "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
]


@st.cache_resource(show_spinner="Loading the local BGE embedding model...")
def cached_retriever(
    persist_directory: str,
    collection_name: str,
    embedding_model: str,
    embedding_device: str,
):
    rag_settings = RAGSettings.from_env(
        persist_directory=Path(persist_directory),
        collection_name=collection_name,
        embedding_model=embedding_model,
        embedding_device=embedding_device,
    )
    return build_retriever(rag_settings)


def location_inputs() -> dict:
    with st.expander("📍 Location for advisory (optional)", expanded=False):
        st.caption(
            "State is required to personalise document and live-weather advice. It is not used as a "
            "feature by prediction models that were not trained with location."
        )
        latitude = longitude = accuracy = None
        saved_detection = st.session_state.get("detected_advisory_location") or {}
        detected_state = saved_detection.get("state")
        detected_district = saved_detection.get("district")
        share_location = st.checkbox(
            "I agree to share my current coordinates and use OpenStreetMap to detect my state and district",
            key="share_current_location",
        )
        if share_location:
            st.caption(
                "Click the location button below and approve the browser prompt. The coordinates "
                "are sent to OpenStreetMap Nominatim only to identify the state and district."
            )
            if streamlit_geolocation is None:
                st.warning("Current-location support is unavailable. Select the state manually.")
            else:
                result = streamlit_geolocation()
                if isinstance(result, dict) and result.get("latitude") is not None:
                    latitude = float(result["latitude"])
                    longitude = float(result["longitude"])
                    accuracy = result.get("accuracy")
                    try:
                        resolved = reverse_geocode(latitude, longitude)
                        detected_state = normalize_state(resolved.get("state"), INDIAN_STATES)
                        detected_district = resolved.get("district")
                        st.session_state["detected_advisory_location"] = {
                            "state": detected_state,
                            "district": detected_district,
                            "latitude": latitude,
                            "longitude": longitude,
                            "accuracy": accuracy,
                        }
                        if detected_state:
                            st.success(
                                "Detected location: "
                                f"{detected_district + ', ' if detected_district else ''}{detected_state}"
                            )
                        else:
                            st.warning("Coordinates were received, but the state could not be identified.")
                    except LocationError as exc:
                        st.warning(f"Coordinates were received, but automatic place detection failed. {exc}")
                else:
                    st.warning(
                        "The browser has not returned coordinates. Check location permission, "
                        "or use the coordinate/manual fallback below."
                    )
            with st.expander("Coordinate fallback", expanded=False):
                st.caption(
                    "If this embedded browser cannot share GPS, paste latitude and longitude "
                    "from your phone's Maps application and detect the place automatically."
                )
                lat_col, lon_col = st.columns(2)
                manual_latitude = lat_col.number_input(
                    "Latitude", min_value=-90.0, max_value=90.0,
                    value=None, format="%.6f", key="manual_latitude",
                )
                manual_longitude = lon_col.number_input(
                    "Longitude", min_value=-180.0, max_value=180.0,
                    value=None, format="%.6f", key="manual_longitude",
                )
                if st.button("Detect state and district from coordinates"):
                    if manual_latitude is None or manual_longitude is None:
                        st.error("Enter both latitude and longitude.")
                    else:
                        try:
                            resolved = reverse_geocode(float(manual_latitude), float(manual_longitude))
                            detected_state = normalize_state(resolved.get("state"), INDIAN_STATES)
                            detected_district = resolved.get("district")
                            latitude, longitude = float(manual_latitude), float(manual_longitude)
                            st.session_state["detected_advisory_location"] = {
                                "state": detected_state,
                                "district": detected_district,
                                "latitude": latitude,
                                "longitude": longitude,
                                "accuracy": None,
                            }
                            st.success(
                                "Detected location: "
                                f"{detected_district + ', ' if detected_district else ''}{detected_state}"
                            )
                        except LocationError as exc:
                            st.error(str(exc))
        else:
            st.session_state.pop("detected_advisory_location", None)
            detected_state = detected_district = None
        if saved_detection and latitude is None:
            latitude = saved_detection.get("latitude")
            longitude = saved_detection.get("longitude")
            accuracy = saved_detection.get("accuracy")
        manual_state = st.selectbox(
            "State or Union Territory (manual fallback or correction)",
            ["Not specified", *INDIAN_STATES],
            key="advisory_state",
        )
        manual_district = st.text_input(
            "District (manual fallback or correction)",
            key="advisory_district",
            placeholder="Example: Nagpur",
        ).strip()
        state = manual_state if manual_state != "Not specified" else detected_state
        district = manual_district or detected_district
        if not state:
            st.error("State is required. Share coordinates or select the state manually.")
        else:
            st.write(f"Advisory location: **{district + ', ' if district else ''}{state}**")
    return {
        "advisory_state": state,
        "advisory_district": district or None,
        "latitude": latitude,
        "longitude": longitude,
        "location_accuracy_m": accuracy,
    }


def preset_picker(prediction_type: str) -> None:
    choices = ["Enter manually", *PRESETS[prediction_type]]
    left, right = st.columns([3, 1])
    selected = left.selectbox(
        "Load a preset example (optional)", choices,
        key=f"{prediction_type.lower()}_preset_choice",
    )
    if right.button("Apply preset", key=f"apply_{prediction_type.lower()}_preset", width="stretch"):
        if selected == "Enter manually":
            st.info("Enter or edit the values in the form below.")
        else:
            for key, value in PRESETS[prediction_type][selected].items():
                st.session_state[key] = value
            st.rerun()
    st.caption("Presets are demonstration inputs only; verify actual field measurements before use.")


def number(label: str, key: str, minimum: float, maximum: float, step: float = 1.0):
    default = DEFAULT_VALUES.get(key, minimum)
    if all(isinstance(value, int) and not isinstance(value, bool) for value in (minimum, maximum, default)) and float(step).is_integer():
        return st.number_input(
            label, min_value=int(minimum), max_value=int(maximum),
            value=int(default), step=int(step), key=key,
        )
    return st.number_input(
        label, min_value=minimum, max_value=maximum,
        value=float(default), step=float(step), key=key,
    )


def select(label: str, options: list[str], key: str):
    return st.selectbox(label, options, index=0, key=key)


def crop_form() -> dict | None:
    preset_picker("Crop")
    with st.form("crop_inputs"):
        st.subheader("Crop prediction inputs")
        left, right = st.columns(2)
        with left:
            nitrogen = number("Nitrogen (N)", "crop_n", 0.0, 200.0)
            phosphorus = number("Phosphorus (P)", "crop_p", 0.0, 200.0)
            potassium = number("Potassium (K)", "crop_k", 0.0, 200.0)
            temperature = number("Temperature (°C)", "crop_temperature", -10.0, 60.0, 0.1)
        with right:
            humidity = number("Humidity (%)", "crop_humidity", 0.0, 100.0, 0.1)
            ph = number("Soil pH", "crop_ph", 0.0, 14.0, 0.1)
            rainfall = number("Rainfall (mm)", "crop_rainfall", 0.0, 3000.0, 0.1)
        submitted = st.form_submit_button("Generate Crop Prediction", type="primary")
    if not submitted:
        return None
    values = [nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]
    if any(value is None for value in values):
        st.error("Complete all crop inputs before generating the prediction.")
        return None
    return {
        "_prediction_type": "crop", "nitrogen": nitrogen, "phosphorus": phosphorus,
        "potassium": potassium, "temperature": temperature, "humidity": humidity,
        "ph": ph, "rainfall": rainfall,
    }


def fertilizer_form() -> dict | None:
    preset_picker("Fertilizer")
    with st.form("fertilizer_inputs"):
        st.subheader("Fertilizer prediction inputs")
        left, right = st.columns(2)
        with left:
            soil_ph = number("Soil pH", "fert_soil_ph", 0.0, 14.0, 0.1)
            soil_moisture = number("Soil moisture", "fert_soil_moisture", 0.0, 100.0, 0.1)
            organic_carbon = number("Organic carbon", "fert_organic_carbon", 0.0, 100.0, 0.1)
            electrical_conductivity = number("Electrical conductivity", "fert_ec", 0.0, 100.0, 0.01)
            nitrogen = number("Nitrogen level", "fert_nitrogen", 0.0, 500.0)
            phosphorus = number("Phosphorus level", "fert_phosphorus", 0.0, 500.0)
            potassium = number("Potassium level", "fert_potassium", 0.0, 500.0)
            temperature = number("Temperature (°C)", "fert_temperature", -10.0, 60.0, 0.1)
            humidity = number("Humidity (%)", "fert_humidity", 0.0, 100.0, 0.1)
            rainfall = number("Rainfall (mm)", "fert_rainfall", 0.0, 3000.0, 0.1)
        with right:
            soil_type = select("Soil type", ["Clay", "Loamy", "Sandy", "Silt"], "fert_soil_type")
            crop_type = select("Crop type", ["Cotton", "Maize", "Potato", "Rice", "Sugarcane", "Tomato", "Wheat"], "fert_crop_type")
            season = select("Season", ["Kharif", "Rabi", "Zaid"], "fert_season")
            growth_stage = select("Crop growth stage", ["Flowering", "Harvest", "Sowing", "Vegetative"], "fert_growth_stage")
            irrigation = select("Irrigation type", ["Canal", "Drip", "Rainfed", "Sprinkler"], "fert_irrigation")
            previous_crop = select("Previous crop", ["Cotton", "Maize", "Potato", "Rice", "Sugarcane", "Tomato", "Wheat"], "fert_previous_crop")
            region = select("Region", ["Central", "East", "North", "South", "West"], "fert_region")
            used_last_season = number("Fertilizer used last season (numeric quantity)", "fert_used_last", 0.0, 100000.0)
            yield_last_season = number("Yield last season (numeric quantity)", "fert_yield_last", 0.0, 100000.0, 0.1)
        submitted = st.form_submit_button("Generate Fertilizer Prediction", type="primary")
    values = [soil_ph, soil_moisture, organic_carbon, electrical_conductivity, nitrogen, phosphorus,
              potassium, temperature, humidity, rainfall, soil_type, crop_type, season, growth_stage,
              irrigation, previous_crop, region, used_last_season, yield_last_season]
    if not submitted:
        return None
    if any(value is None for value in values):
        st.error("Complete all fertilizer inputs before generating the prediction.")
        return None
    return {
        "_prediction_type": "fertilizer", "ph": soil_ph, "soil_moisture": soil_moisture,
        "organic_carbon": organic_carbon, "electrical_conductivity": electrical_conductivity,
        "nitrogen": nitrogen, "phosphorus": phosphorus, "potassium": potassium,
        "temperature": temperature, "humidity": humidity, "rainfall": rainfall,
        "soil_type": soil_type, "crop_type": crop_type, "season": season,
        "crop_growth_stage": growth_stage, "irrigation_type": irrigation,
        "previous_crop": previous_crop, "region": region,
        "fertilizer_used_last_season": used_last_season, "yield_last_season": yield_last_season,
    }


def yield_form() -> dict | None:
    preset_picker("Yield")
    with st.form("yield_inputs"):
        st.subheader("Yield prediction inputs")
        crop = select("Crop", ["Arecanut", "Arhar/Tur", "Bajra", "Banana", "Barley", "Cotton(lint)", "Maize", "Rice", "Sugarcane", "Wheat", "Potato"], "yield_crop")
        season = select("Season", ["Autumn     ", "Kharif     ", "Rabi       ", "Summer     ", "Whole Year ", "Winter     "], "yield_season")
        state = select("State", ["Andhra Pradesh", "Assam", "Bihar", "Gujarat", "Haryana", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Odisha", "Punjab", "Tamil Nadu", "Telangana", "Uttar Pradesh", "West Bengal"], "yield_state")
        left, right = st.columns(2)
        with left:
            crop_year = number("Crop year", "yield_year", 1900, 2100)
            area = number("Area (hectares)", "yield_area", 0.01, 100000000.0, 0.01)
            production = number("Production", "yield_production", 0.0, 1000000000.0, 0.1)
        with right:
            rainfall = number("Annual rainfall (mm)", "yield_rainfall", 0.0, 5000.0, 0.1)
            fertilizer = number("Fertilizer used", "yield_fertilizer", 0.0, 1000000000.0, 0.1)
            pesticide = number("Pesticide used", "yield_pesticide", 0.0, 1000000000.0, 0.1)
        submitted = st.form_submit_button("Generate Yield Prediction", type="primary")
    values = [crop, season, state, crop_year, area, production, rainfall, fertilizer, pesticide]
    if not submitted:
        return None
    if any(value is None for value in values):
        st.error("Complete all yield inputs before generating the prediction.")
        return None
    return {
        "_prediction_type": "yield", "crop": crop, "season": season, "state": state,
        "crop_year": crop_year, "area": area, "production": production,
        "rainfall": rainfall, "fertilizer": fertilizer, "pesticide": pesticide,
    }


def run_prediction(inputs: dict) -> None:
    prediction_type = inputs.pop("_prediction_type")
    with st.spinner("Generating prediction..."):
        generate_prediction(prediction_type, inputs)


def render_shap_explanation(prediction: dict | None) -> None:
    explanation = (prediction or {}).get("explanation", {})
    if explanation.get("type") != "shap":
        return
    factors = explanation.get("top_factors", [])
    with st.expander("Why did the model choose this result?", expanded=False):
        st.write("The chart shows which inputs had the strongest effect on this prediction.")
        if factors:
            chart = pd.DataFrame({
                "Feature": [item["label"] for item in factors],
                "Effect on result": [item["contribution"] for item in factors],
            }).set_index("Feature")
            st.bar_chart(chart)
            st.dataframe(
                [{
                    "Feature": item["label"],
                    "Effect": "Higher" if item["contribution"] >= 0 else "Lower",
                    "Strength": round(abs(item["contribution"]), 3),
                } for item in factors],
                width="stretch",
                hide_index=True,
            )
        st.caption(explanation.get("warning"))


def render_voice_playback() -> None:
    if st.session_state.get("voice_answer_audio"):
        autoplay = bool(st.session_state.get("voice_audio_autoplay"))
        st.audio(
            st.session_state.voice_answer_audio,
            format="audio/mp3",
            autoplay=autoplay,
        )
        st.session_state.voice_audio_autoplay = False


def main() -> None:
    st.set_page_config(page_title="Smart Agriculture Assistant", page_icon="🌾", layout="wide")
    initialize_session()
    rag_settings = RAGSettings.from_env()
    retriever = cached_retriever(
        str(rag_settings.persist_directory),
        rag_settings.collection_name,
        rag_settings.embedding_model,
        rag_settings.embedding_device,
    )

    with st.sidebar:
        st.header("RAG runtime")
        model = st.text_input("Groq model", value=rag_settings.groq_model)
        api_key = st.text_input(
            "Groq API key",
            value=rag_settings.groq_api_key or "",
            type="password",
            help="Used for this session and never written to the repository.",
        )
        st.write(f"Embeddings: `{rag_settings.embedding_model}`")
        st.write("Vector store: `ChromaDB (cosine)`")
        st.metric("Indexed chunks", f"{retriever.count():,}")
        rebuild = st.checkbox("Rebuild the RAG collection")
        if st.button("Index agricultural knowledge", width="stretch"):
            with st.spinner("Extracting, chunking and embedding the knowledge base..."):
                report = index_documents(rag_settings, retriever, rebuild=rebuild)
            st.success(
                f"Indexed {report.documents} sources, {report.pages} pages and "
                f"{report.chunks} chunks."
            )
            st.rerun()

    key_fingerprint = hashlib.sha256(api_key.encode()).hexdigest() if api_key else ""
    graph_signature = (model, key_fingerprint, rag_settings.collection_name)
    if st.session_state.get("graph_signature") != graph_signature:
        try:
            st.session_state.rag_graph = build_service_graph(
                rag_settings, retriever, model=model, api_key=api_key
            )
            st.session_state.graph_signature = graph_signature
            st.session_state.thread_id = str(uuid.uuid4())
        except GroqConfigurationError:
            st.session_state.pop("rag_graph", None)
    st.session_state.setdefault("thread_id", str(uuid.uuid4()))

    st.title("🌾 Smart Agriculture Decision Support System")
    if "rag_graph" not in st.session_state:
        st.info("Enter a Groq API key in the sidebar to enable grounded follow-up questions and voice input.")
    active_prediction = get_prediction()
    prediction_ready = active_prediction is not None

    if prediction_ready:
        st.success(f"{active_prediction['type'].title()} prediction is active. Inputs are frozen for this interaction.")
        if st.button("Start New Interaction", type="primary"):
            clear_session()
            st.rerun()
    else:
        st.subheader("Choose a prediction type")
        prediction_type = st.radio(
            "What would you like to predict?", ["Crop", "Fertilizer", "Yield"],
            index=None, horizontal=True, key="prediction_type_choice",
        )
        inputs = None
        advisory_location = {}
        if prediction_type == "Crop":
            advisory_location = location_inputs()
            inputs = crop_form()
        elif prediction_type == "Fertilizer":
            advisory_location = location_inputs()
            inputs = fertilizer_form()
        elif prediction_type == "Yield":
            inputs = yield_form()
        if inputs is not None:
            if prediction_type in {"Crop", "Fertilizer"} and not advisory_location.get("advisory_state"):
                st.error("Select or detect your state before generating the prediction.")
            else:
                inputs.update(advisory_location)
                run_prediction(inputs)
                st.rerun()

    with st.sidebar:
        st.header("Session")
        if prediction_ready:
            st.write(f"Prediction: `{active_prediction['type']}`")
            if st.button("Start New Interaction", width="stretch"):
                clear_session()
                st.rerun()
        st.divider()
        st.write(f"LLM via Groq: `{model}`")
        st.write("RAG workflow: `LangGraph`")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prediction_ready:
        render_shap_explanation(active_prediction)
    render_voice_playback()

    submission = st.chat_input(
        (
            "Type or ask by voice about this prediction..."
            if prediction_ready
            else "Ask an agricultural question by text or voice..."
        ),
        accept_audio=settings.voice_enabled,
        audio_sample_rate=16000,
        disabled="rag_graph" not in st.session_state,
        key="unified_chat_input",
    )
    if submission:
        question = submission if isinstance(submission, str) else submission.text.strip()
        recorded_audio = None if isinstance(submission, str) else submission.audio
        response_language = None
        if recorded_audio is not None:
            try:
                with st.spinner("Listening and detecting language..."):
                    transcription = transcribe_audio(
                        recorded_audio.getvalue(),
                        getattr(recorded_audio, "name", "farmer-question.wav"),
                        language_hint=None,
                        api_key=api_key,
                    )
                    language = transcription["language"]
                    question = normalize_transcript(transcription["text"], language)
                    response_language = resolve_language(language)
            except VoiceError as exc:
                st.error(str(exc))
                return
        if not question:
            st.warning("No question was detected. Please type or record again.")
            return
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Analysing query and context..."):
                result = answer_question(
                    question,
                    graph=st.session_state.rag_graph,
                    thread_id=st.session_state.thread_id,
                    response_language=response_language.name if response_language else None,
                )
            st.markdown(result["answer"])
            if recorded_audio is not None and response_language is not None:
                try:
                    st.session_state.voice_answer_audio = synthesize_speech(
                        result["answer"], response_language.code
                    )
                    st.session_state.voice_audio_autoplay = True
                    st.audio(
                        st.session_state.voice_answer_audio,
                        format="audio/mp3",
                        autoplay=True,
                    )
                    st.session_state.voice_audio_autoplay = False
                except VoiceError as exc:
                    st.warning(f"The text answer is ready, but audio playback failed. {exc}")
            if result.get("rag_sources"):
                with st.expander("Retrieved sources"):
                    for item in result["rag_sources"]:
                        label = item.get("source", "Unknown source")
                        page = f", page {item['page']}" if item.get("page") else ""
                        st.markdown(f"**[{item['citation']}] {label}{page}**")
                        st.caption(
                            f"Relevance: {item['relevance']:.3f} · "
                            f"{'Live advisory' if item.get('live') else 'Indexed document'}"
                        )
                        st.write(item["excerpt"])
                        if item.get("source_url"):
                            st.link_button("Open official source", item["source_url"])
            if getattr(settings, "debug", False):
                with st.expander("Technical diagnostics"):
                    st.json(result.get("trace", {}))


if __name__ == "__main__":
    main()
