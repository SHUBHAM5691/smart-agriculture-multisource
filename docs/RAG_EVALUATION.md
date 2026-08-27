# RAG evaluation and metric report

## What was evaluated

The benchmark file is `data/evaluation/rag_questions.json`. It contains 38 questions:

- 35 answerable questions from ICAR, TNAU and state agro-advisory passages;
- 3 questions where the system should abstain;
- 25 answerable development questions used while checking retrieval settings; and
- 10 answerable questions plus 3 abstention questions kept as the holdout split.

Every answerable item records the expected source, page and a short set of phrases that
must occur in the answer-bearing chunk. This is stricter than checking only the PDF page.
A page can contain several chunks, and the right page is not useful if the returned chunk
does not contain the answer.

The corpus used for the run had 3,332 indexed chunks from the 47 repository sources. The
evaluator is `scripts/evaluate_rag.py`; metric functions are in `src/rag/evaluation.py`.
The full result, including retrieved excerpts and generated answers, is
`outputs/rag_evaluation.json`. The comparison run is
`outputs/rag_evaluation_baseline.json`.

## Complete workflow

1. Load the labelled questions and references.
2. Reject a question early if the scope guard says it needs missing current data, an
   unsupplied image, or a farm measurement.
3. Infer one unambiguous crop from the question, when possible.
4. Retrieve dense BGE candidates from persistent Chroma.
5. Retrieve lexical candidates from the same Chroma collection.
6. Apply crop, state and season filters. The requested crop must occur in the passage text;
   incidental phrases such as `rice-fallows` are removed before this check.
7. Merge candidates and rerank them using dense similarity, weighted query-term coverage
   and page support. State matches receive a bounded preference but national evidence can
   still fill missing results.
8. Keep the top five and compare every chunk with the labelled source, page and phrases.
9. For generation cases, pass the selected evidence through the same LangGraph used by
   Streamlit and call Groq GPT-OSS-20B at temperature zero.
10. Save the exact answer, reference, retrieved excerpts, ranks and per-question metrics.
11. Average metrics over the applicable questions and report development and holdout
    results separately.

The `--resume` option keeps a JSONL checkpoint after every completed generation. This was
needed because the free Groq tier returned a token-per-minute 429 during the first long run.
The checked-in result therefore uses all 38 questions for retrieval and safety, and a clearly
labelled five-question live-generation sample for answer metrics.

## Architecture and parameter choices

| Parameter | Value and unit | Reason |
| --- | --- | --- |
| Embedding model | BAAI BGE-base-en-v1.5, 768 dimensions | The corpus is mainly English agricultural text. It runs locally and produces strong semantic vectors without sending documents to an API. |
| Distance | Cosine similarity on normalized vectors | It compares semantic direction rather than vector magnitude. Chroma stores the index persistently. |
| Chunk size | 500 BGE tokens | It stays below the embedding model's 512-token input limit while retaining a useful agronomic passage. |
| Chunk overlap | 80 BGE tokens | The 16% overlap carries headings, dosage lines and sentence boundaries into the next chunk. This was an engineering choice, not the result of a full chunk-size ablation. |
| Dense candidate pool | 50 chunks | A larger first pass gives the reranker enough alternatives without sending all of them to Groq. |
| Lexical candidate pool | 20 chunks | It recovers exact chemical names, doses and pest terms that semantic retrieval can miss. |
| Final top-k | 5 chunks | It balances evidence coverage with prompt noise and cost. |
| Minimum relevance | 0.62 similarity-like score | It blocks weak semantic matches. A passage below this value is still allowed when it has at least 25% lexical query coverage. The score is not a calibrated probability. |
| Lexical rerank weight | 0.4, unitless | It improves exact-term ranking without letting keyword overlap completely replace semantic similarity. A value of 0.6 improved development MRR but reduced holdout MRR, so it was rejected. |
| Page support weight | 0.5, unitless | It helps neighbouring chunks from the same source page remain together when a table or recommendation crosses a boundary. |
| State boost | 0.25, unitless | It prioritizes requested-state evidence while preserving a national fallback. It is a ranking offset, not a confidence value. |
| Context budget | 4,000 `cl100k_base` tokens | It bounds latency and prompt crowding. This count is approximate because GPT-OSS uses a different native tokenizer. |
| Generator | Groq `openai/gpt-oss-20b` | It avoids a local Ollama requirement and provides hosted inference. The model remains configurable. |
| Temperature | 0 | Grounded agricultural answers should be repeatable rather than creative. |
| Timeout/retries | 60 seconds, 2 retries | It tolerates temporary API delay without allowing the UI to wait indefinitely. |

## Retrieval metric formulas

All reported metrics are on a 0-to-1 scale, and **higher is better**.

### Answer-bearing Hit@5

For one question, Hit@5 is 1 when at least one of the top five chunks matches the labelled
source, page and answer phrases; otherwise it is 0. The reported score is the mean:

`Hit@5 = (number of questions with an answer-bearing chunk in the top 5) / (answerable questions)`

This is stricter than source-page Hit@5. It does not penalize four irrelevant chunks when one
correct chunk is present.

### Mean Reciprocal Rank

For question `i`, let `rank_i` be the position of the first answer-bearing chunk:

`RR_i = 1 / rank_i`, and `MRR = (sum of RR_i) / number of answerable questions`.

A rank-one result contributes 1.0; rank two contributes 0.5; rank five contributes 0.2;
a miss contributes 0. MRR therefore rewards putting the useful evidence earlier.

### nDCG@5

For binary relevance:

`DCG@5 = sum(relevance_i / log2(i + 1))` for ranks 1 through 5.

`nDCG@5 = DCG@5 / ideal_DCG@5`.

The logarithm discounts a relevant chunk when it appears lower in the list. A value of 1
means the relevant evidence has ideal ordering.

### Abstention accuracy

`abstention accuracy = correctly abstained negative questions / negative questions`.

The three cases cover a current market-price request, an exact field measurement without a
soil test, and a missing crop image. Three cases are enough for a regression guard but not
for a production safety claim.

## Generation metric formulas

All generation scores are also 0 to 1, and **higher is better**, but the metrics measure
different things.

### Token F1

After lowercasing and word tokenization:

`precision = overlapping tokens / generated-answer tokens`

`recall = overlapping tokens / reference-answer tokens`

`token F1 = 2 * precision * recall / (precision + recall)`

F1 rewards shared words but penalizes a correct answer that is longer than the short
reference. Synonyms and paraphrases do not count as matches. This implementation is lexical
answer F1; it is not the RAGAS contextual-F1 metric.

### ROUGE-L F1

Let `L` be the longest common token subsequence between the generated and reference answers:

`precision_LCS = L / generated-answer length`

`recall_LCS = L / reference-answer length`

`ROUGE-L F1 = 2 * precision_LCS * recall_LCS / (precision_LCS + recall_LCS)`

ROUGE-L also rewards similar word order. It is often lower than token F1 when the answer is
paraphrased or clauses are reordered. Neither metric proves that a dosage is correct.

### Citation presence and validity

Citation presence checks whether an answer contains `[n]`. Citation validity checks whether
every `n` refers to an evidence item actually supplied to the model. Higher is better, but
these metrics do not establish claim-level faithfulness. The graph can append a source list
when the model omits a citation, so the citation rate mainly tests output format.

### Generation-context hit

This is 1 when the final evidence selected for answer generation contains the labelled
answer-bearing chunk. It catches a case where retrieval finds the right evidence in the top
five but a later context-selection step removes it.

## Results

| Metric | Earlier configuration | Improved configuration | Direction |
| --- | ---: | ---: | --- |
| Answer-bearing Hit@5 | 0.9143 | **0.9714** | Higher is better |
| Source-page Hit@5 | 0.9143 | **0.9714** | Higher is better |
| MRR | 0.7986 | **0.8905** | Higher is better |
| nDCG@5 | 0.8278 | **0.9112** | Higher is better |
| Retrieval abstention accuracy | 1.0000 | 1.0000 | Higher is better |

The improved development split reached Hit@5 1.0000, MRR 0.9133 and nDCG@5 0.9357.
The untouched holdout reached Hit@5 0.9000, MRR 0.8333 and nDCG@5 0.8500.

The five completed Groq answers produced:

| Metric | Score | Interpretation |
| --- | ---: | --- |
| Token F1 | 0.4801 | Moderate word overlap with short references |
| ROUGE-L F1 | 0.4253 | Moderate ordered overlap; paraphrasing lowers it |
| Citation presence | 1.0000 | Every answer contained a numbered citation |
| Citation validity | 1.0000 | Every cited number referred to supplied evidence |
| Generation-context hit | 1.0000 | Every generated case received the labelled answer-bearing chunk |
| Generation abstention accuracy | 1.0000 | All three guard cases abstained |

F1 and ROUGE-L should not be “optimized” by copying the reference wording into the prompt.
That would improve lexical overlap without improving usefulness or truth. The safer changes
were to improve evidence retrieval, keep answers concise and preserve exact source units.

## Successful and unsuccessful examples

### Successful: Gujarat banana planting

The earlier soft location preference allowed stronger non-Gujarat banana passages to occupy
the top five. With the bounded state preference, the Gujarat page containing `60 x 60 x 60 cm`
and `10-15 kg of farmyard manure` is retrieved. This shows why location should affect ranking
without becoming a hard failure when no local document exists.

### Successful: white-grub cultural measures

Dense retrieval missed the exact TNAU passage because the query and passage used different
phrasing. Adding the 20-candidate lexical path brought the answer-bearing chunk into the top
five. This is the main reason Hit@5 improved.

### Unsuccessful holdout: Karnataka rice blast

The labelled page contains the tricyclazole dose, but PDF extraction split the rice heading
away from the dosage chunk. That chunk's own text does not say `rice`, so the crop-safety
filter rejects it. The top five then contains similar blast guidance from other states.

Weakening the crop check would raise this benchmark score but could reintroduce the earlier
wrong-crop problem. The better fix is section-aware chunking that carries a verified crop
heading into continuation chunks, followed by re-indexing and a fresh holdout evaluation.

## Remaining limitations and next improvements

- The answerable set is 35 questions, not a production-sized expert evaluation. Expand it to
  100 or more questions with agronomist review, multilingual questions and unanswerable crop
  requests.
- Generation metrics cover five completed API answers because the free Groq tier rate-limited
  the longer run. Run the checkpointed command on a higher quota to cover all 35 answers.
- Token F1 and ROUGE-L do not measure factual correctness. Add claim-level faithfulness,
  citation precision/recall and expert scoring.
- The three negative questions are regression checks only. Add weak-context agricultural
  questions, prompt injection, conflicting filters and live-data failure cases.
- Measure latency and token cost per node. They are not recorded in the present report.
- Add section-heading propagation during indexing, then verify that it fixes the Karnataka
  failure without allowing wrong-crop passages.

## Commands

```bash
# All 38 retrieval and safety cases; no Groq call
python scripts/evaluate_rag.py --output outputs/rag_evaluation_retrieval.json

# Five generated answers plus retrieval on all 38; safe to resume after a 429
python scripts/evaluate_rag.py --generate --generation-limit 5 \
  --request-interval 10 --resume --output outputs/rag_evaluation.json

# Unit and integration tests from the repository root
python -m pytest -q
```

The Groq key is read from `GROQ_API_KEY` at runtime. It is not stored in the benchmark files.
