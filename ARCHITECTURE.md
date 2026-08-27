# Smart Agriculture Assistant Architecture

## Prediction flow

1. The user selects Crop, Fertilizer or Yield and submits validated inputs.
2. `orchestrator/workflow.py` runs the matching trained model adapter.
3. TreeSHAP calculates model-specific feature contributions for that prediction.
4. The result, inputs and explanation are stored for the current interaction.

Prediction is deterministic model inference. It does not call the language model or retrieve
documents.

## Follow-up and advisory flow

1. A typed or transcribed question enters LangGraph. An active prediction is included when available.
2. `rewrite_query` resolves follow-up wording and translates Indic-script questions for the
   English embedding corpus.
3. `assess_scope` rejects requests that cannot be answered from supported evidence.
4. `retrieve` searches the persistent Chroma collection using normalized BGE-base-en-v1.5
   embeddings, metadata filters and lexical/page reranking. A state filter falls back to
   national evidence when no state-specific passage is available.
5. A current-weather question fetches the matching official IMD state bulletin. Those passages
   enter the same graph as live supplemental sources and are not stored in Chroma.
6. `compose_answer` gives Groq GPT-OSS-20B only the selected passages and clearly labelled
   prediction/SHAP context. It enforces concise grounded answers and numbered citations.
7. The answer and source metadata return to Streamlit and remain in the checkpointed thread.

## Main modules

- `app.py` — prediction forms, SHAP view, location consent, text/voice chat and sources.
- `orchestrator/workflow.py` — connects trained inference, session state, IMD and LangGraph.
- `prediction/` — crop, fertilizer and retrospective yield adapters plus TreeSHAP.
- `src/rag/graph.py` — LangGraph nodes, branching, prompt construction and citations.
- `src/rag/vector_store.py` — persistent Chroma search and hybrid reranking.
- `src/rag/indexer.py` — PDF/JSONL loading, BGE-token-aware splitting and deterministic IDs.
- `src/rag/imd_advisory.py` — current official IMD state bulletin retrieval.
- `voice/` and `location/` — speech services and consent-based reverse geocoding.
- `pages/2_Batch_Testing.py` — validated CSV inference for up to 50 rows.

## Important parameters

- BGE-base-en-v1.5, 768 dimensions, normalized vectors and cosine distance.
- Maximum 500 BGE tokens per chunk with 80-token overlap.
- 50 dense candidates reranked to the top five passages.
- Minimum dense relevance `0.62` and a 4,000-token context budget.
- Groq `openai/gpt-oss-20b`, temperature `0`, 60-second timeout and two retries.

These are the settings carried from the Group 12 evaluated RAG implementation. The larger
multi-source corpus still needs its own labelled retrieval and generation benchmark before
claiming equivalent metric results.

## Safety and limitations

- SHAP explains model behaviour, not agricultural causation.
- Live IMD retrieval depends on the official site and a supplied or detected state.
- Location sharing is optional and requires browser consent; manual selection remains available.
- The yield model uses production-derived inputs and is retrospective, not a pre-season forecast.
- Chemical recommendations must be checked against current labels and local extension advice.
- Chroma data and conversation checkpoints are local runtime state, not a multi-user database.
