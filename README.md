# Smart Agriculture Assistant — Groq Edition

The application connects prediction and document-grounded follow-up questions:

1. A submitted Crop, Fertilizer, or Yield form runs the selected trained model.
2. The prediction and its SHAP explanation are displayed and stored in memory.
3. LangGraph rewrites follow-ups, checks scope, retrieves evidence and composes the answer.
4. BGE embeddings and persistent ChromaDB search the official multi-source corpus with
   dense retrieval, a lexical candidate path, reranking and crop, state and season metadata. State is a soft
   preference so that a weak local match cannot hide stronger national evidence.
5. Current weather-sensitive questions add a state bulletin from IMD as a labelled live
   source inside the same graph instead of embedding stale advisories.
6. Groq GPT-OSS-20B answers from the stored prediction, SHAP context and cited passages.
7. A turn-based voice layer can transcribe Hindi agricultural speech, let the user correct
   the transcript, retrieve against the English corpus, and speak the answer in Hindi.

A standalone agricultural question can be asked before running a prediction. Prediction and
SHAP context are included only after a model result is active.

## Voice advisory

After a validated prediction is active, use the microphone inside the same chat input used
for typing, speak one question, and submit it. No separate voice panel, language selection,
or transcription button is required. Groq Whisper detects
the language and produces the transcript; an agricultural normalization step standardizes
clear numbers and units without inventing missing values. The recording is automatically
submitted through the normal RAG/prediction-memory workflow, and a multilingual neural TTS
adapter automatically plays the answer in the detected language.

Hindi, Gujarati, Marathi, and English are registered in `voice/service.py`; adding another
language requires a language profile rather than changes to the Streamlit workflow. Voice
questions do not infer required prediction-form values, because silently guessing soil or
field measurements would make model results unreliable.

ASR uses `whisper-large-v3` by default for accuracy on agricultural terminology. Set
`GROQ_ASR_MODEL=whisper-large-v3-turbo` when lower latency and cost matter more. TTS is a
separate network service because Groq TTS does not currently provide a Hindi voice.

Evaluate ASR on consented agricultural recordings with a CSV manifest containing
`audio_path,reference_text,language` (use `hi` for Hindi):

```bash
python scripts/evaluate_asr.py evaluation/hindi_agriculture.csv
```

The script reports per-recording and corpus word error rate (WER). Include crop names,
fertilizer terms, numbers, units, accents, background noise, and both male and female
speakers in the evaluation set; do not commit identifiable farmer recordings without consent.

## Multi-source knowledge base

The source manifest is `data/sources.json`. It currently includes ICAR natural-resource
management, Vikaspedia package-of-practices, TNAU Agriculture and Horticulture 2020 guides,
and the ICAR 2025 Kharif state advisories. The original `data/agriculture_knowledge.txt`
remains only as a safe fallback.

Static RAG answers use only passages collected in this repository. The application does not
perform an open-web search. Current conditions are the one exception: they require a readable,
official IMD bulletin fetched for that request.

Build or refresh the local knowledge corpus:

```bash
python3 scripts/ingest_sources.py
```

To ingest a subset while developing:

```bash
python3 scripts/ingest_sources.py --source tnau_agriculture_2020
```

Collected passages are written to `data/knowledge/chunks.jsonl`; source PDFs are cached in
`data/downloads/`. Each record keeps the official URL, publication year, page, state,
inferred crops and topics. Use **Index agricultural knowledge** in the Streamlit sidebar to
apply the BGE-token-aware splitter and build the local persistent Chroma collection. Use the
rebuild option after the corpus, embedding model or chunking settings change. The `.chroma`
directory is local generated state and is not committed.

Current IMD state advisories are requested at question time. A state must be present in the
question or in the active prediction inputs. If IMD is unavailable or returns an unreadable
PDF, the application explicitly declines the current-data request. It does not substitute a
stored document or present prediction-form rainfall, humidity or temperature as live weather.

Crop filtering also requires the retrieved text to name the requested crop. Incidental phrases
such as `rice-fallows`, `rice kanji` or a standing paddy crop do not make the surrounding pulse
recommendation valid rice guidance.

Streamlit session state stores only `messages` and `prediction`.

## Explainability

The crop Random Forest, fertilizer LightGBM classifier, and yield XGBoost regressor
use real per-prediction SHAP values through `shap.TreeExplainer`. Classification
explanations are selected for the predicted class. Yield SHAP values explain the
model's `log1p(yield)` output. The app displays the largest contributions in a
chart and table. SHAP explains model behavior, not agricultural causation.

The fertilizer model runs in a short-lived worker process. This keeps its native
LightGBM runtime isolated from Streamlit and the embedding runtime on macOS while preserving
the original trained artifact, preprocessing, probabilities, and SHAP explanation.

The current artifact bundle contains mixed serialization provenance: some
preprocessing objects were created with scikit-learn 1.5.1, while the final crop
estimator was exported with 1.9.0. The deployment therefore pins 1.9.0 to match the
final estimator, but compatibility warnings can still appear for older preprocessing
objects. The prediction smoke tests pass. For a production release, retrain and
export every estimator and preprocessing object in one pinned environment.

The current yield model includes reported production and production-per-area among
its inputs. This creates target leakage for a true pre-season forecast, so the app
labels it as a retrospective estimate. Retrain the model without those features
before using it for forward-looking yield prediction.

The yield artifact is served with `xgboost==3.0.5`. Newer `3.3.0` native wheels
segfault while unpickling this legacy artifact on macOS, whereas 3.0.5 loads and
passes the prediction tests. Re-export the model with `Booster.save_model()` before
upgrading that runtime.

## Diagnostics

This build is configured for transparent development diagnostics. Unexpected
failures display their exception type and message instead of a generic model error.
Retrieved passages, relevance values and source links are shown after an interaction.
Additional routing details are available through the **Technical diagnostics** expander
when `DEBUG=true`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure the Groq API in `.env`. Never commit this file or send the key in chat:

```env
GROQ_API_KEY=your_real_groq_api_key
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=openai/gpt-oss-20b
GROQ_TIMEOUT=60
GROQ_MAX_RETRIES=2
GROQ_ASR_MODEL=whisper-large-v3
VOICE_ENABLED=true
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
RAG_DATA_DIR=data/knowledge
CHROMA_PERSIST_DIR=.chroma
RAG_TOP_K=5
RAG_CHUNK_SIZE=500
RAG_CHUNK_OVERLAP=80
RAG_MIN_RELEVANCE=0.62
RAG_HYBRID_ENABLED=true
RAG_HYBRID_CANDIDATES=20
RAG_REGION_MATCH_BOOST=0.25
DEBUG=true
```

## RAG evaluation

The checked-in benchmark contains 38 questions: 35 answerable questions linked to an
answer-bearing source, page and phrase set, plus three abstention cases. Twenty-five
answerable questions form the development split; the remaining ten answerable questions
and three safety cases form the holdout split.

Run retrieval and safety evaluation without an API call:

```bash
python scripts/evaluate_rag.py --output outputs/rag_evaluation_retrieval.json
```

Run a rate-limited five-answer Groq sample while retrieving all 38 questions:

```bash
python scripts/evaluate_rag.py --generate --generation-limit 5 \
  --request-interval 10 --resume --output outputs/rag_evaluation.json
```

The improved retriever reached answer-bearing Hit@5 `0.9714`, MRR `0.8905` and
nDCG@5 `0.9112`, compared with `0.9143`, `0.7986` and `0.8278` for the earlier
dense-candidate configuration. The five completed Groq answers scored token F1 `0.4801`
and ROUGE-L F1 `0.4253`. These lexical metrics compare wording with short references;
they are not factuality scores. See [docs/RAG_EVALUATION.md](docs/RAG_EVALUATION.md) for
the formulas, workflow, case analysis and limitations.

Run:

```bash
source .venv/bin/activate
./run_app.sh
```

This edition runs locally on port `8504`. The `.gitignore` excludes `.env` and `.venv`.

Run the test suite from the repository root with `python -m pytest -q`. Using the
standalone `pytest` executable may omit the repository root from Python's import path in
some environments.

## M6 deployment interface

The Streamlit sidebar exposes three pages:

- `app` — single-record prediction, labelled presets, SHAP and voice/text follow-ups.
- `How to Use` — dedicated instructions, examples, input notes and troubleshooting.
- `Batch Testing` — downloadable CSV templates, validation, a 50-row batch limit,
  prediction preview and downloadable results.

Uploaded CSV files are processed only for the current Streamlit session. They are not
added to the RAG corpus or persistent Chroma collection. On Streamlit Community Cloud, set
`GROQ_API_KEY` and the other values from `.env.example` through application Secrets;
never upload or commit the local `.env` file.

For Jenkins, configure `GROQ_API_KEY` as a secret credential/environment variable,
use Python 3.12, install `requirements.txt`, and launch `./run_app.sh`. The script
uses `$PORT` when Jenkins or the hosting platform supplies it and otherwise uses 8504.

Crop and fertilizer forms also accept an optional advisory state/district. A user may
explicitly opt in to the browser geolocation component, which returns coordinates only
after the browser permission prompt is approved. Location is stored in the current
prediction session for advisory routing; it is not silently added as a feature to models
that were trained without location.

## Example queries

- Which crop should I cultivate?
- Why was that crop recommended?
- How should I irrigate it?
- Which crop should I cultivate and how should I grow it?
- How can you help me in cultivation?
