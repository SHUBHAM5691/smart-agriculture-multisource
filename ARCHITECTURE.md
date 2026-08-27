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
   embeddings, metadata filters, a lexical candidate path and lexical/page reranking.
   State-specific and national candidates are compared together with a bounded local
   preference. Crop evidence must name
   the requested crop after incidental terms such as `rice-fallows` are removed.
5. A current-weather question fetches the matching official IMD state bulletin. Those passages
   enter the same graph as live supplemental sources and are not stored in Chroma. A missing,
   empty or unreadable bulletin causes an explicit abstention before the graph can use static
   documents or prediction inputs as current conditions.
6. `compose_answer` gives Groq GPT-OSS-20B only the selected passages and clearly labelled
   prediction/SHAP context. Prediction inputs are labelled as model features rather than live
   observations. The prompt enforces concise grounded answers and numbered citations.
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
- 50 dense candidates plus 20 lexical candidates reranked to the top five passages.
- Minimum dense relevance `0.62` and a 4,000-token context budget.
- Lexical weight `0.4`, page-context weight `0.5`, and state-match boost `0.25`.
- Groq `openai/gpt-oss-20b`, temperature `0`, 60-second timeout and two retries.

The 38-question multi-source benchmark reached answer-bearing Hit@5 `0.9714`, MRR
`0.8905` and nDCG@5 `0.9112`. Five completed Groq generations scored token F1 `0.4801`
and ROUGE-L F1 `0.4253`. Full formulas, commands and question-level evidence are in
`docs/RAG_EVALUATION.md` and `outputs/rag_evaluation.json`.

## Safety and limitations

- SHAP explains model behaviour, not agricultural causation.
- Live IMD retrieval depends on the official site and a supplied or detected state.
- Static answers are restricted to the official passages collected under `data/knowledge`;
  the workflow does not search the general web.
- Location sharing is optional and requires browser consent; manual selection remains available.
- The yield model uses production-derived inputs and is retrospective, not a pre-season forecast.
- Chemical recommendations must be checked against current labels and local extension advice.
- Chroma data and conversation checkpoints are local runtime state, not a multi-user database.
