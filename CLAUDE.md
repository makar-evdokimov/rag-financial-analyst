# rag-financial-analyst

## Project overview
Financial RAG system for querying SEC 10-K annual report filings.
Supports single-company Q&A and side-by-side multi-company comparison.

Currently upgrading from **v1** (basic RAG, Streamlit demo) to **v2**:
- ✅ Evaluation harness (RAGAS benchmark, 48 QA pairs across 6 companies)
- ✅ Table-aware ingestion (pdfplumber `find_tables()` + pipe-delimited serialization)
- ✅ Retrieval depth increase (k=5 → k=8 → k=20; k=8 fixed balance-sheet two-section misses,
  k=20 — promoted 2026-07-18 — recovers most of the rest of JPMorgan's context-metric
  regression alongside the prose small-to-big extension below; see eval history "k-widening +
  prose small-to-big" writeup)
- ✅ Dual LLM backend (Anthropic SDK `api` or `claude -p` subprocess `cli`)
- ✅ Hybrid retrieval (BM25 + FAISS, weighted RRF)
- ✅ Small-to-big retrieval (rank fragments, return full parent table or, as of 2026-07-18,
  full prose column for two-column JPMorgan/Goldman pages)
- ✅ Two-column layout fix (JPMorgan/Goldman prose de-splicing, Known Issue #11)
- ✅ Cross-encoder reranking (`rerank=True` is now the default on `retrieve()`, promoted
  2026-07-18; recovers most of the two-column fix's JPMorgan context-metric regression —
  see eval history "Reranking" writeup)
- 🔄 Fine-tuned financial embeddings (GPL-style, MNR loss, separate training companies) — resumed
  2026-07-18, see build step 8 / Known Issues #7-10/#14. GPL training-pair generation done for
  all 6 training companies as of 2026-07-19 (1,602 pairs total); `train_embeddings.py`
  (MNR fine-tuning) not yet run
- AWS deployment (S3 for storage, SageMaker for fine-tuning)

## Run commands
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

# Re-ingest all 6 eval companies (run after changing ingest.py)
python eval/ingest_all.py

# Fine-tuning pipeline (step 8)
python finetuning/ingest_training_companies.py        # ingest 6 training companies
python finetuning/generate_training_pairs.py          # GPL-style pair generation + cross-encoder filter
python finetuning/train_embeddings.py                 # MNR fine-tuning → finetuning/models/financial-minilm/
FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/ingest_all.py   # re-ingest eval companies
FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/run_eval.py --output v6_finetuned_hybrid --backend api --mode hybrid
FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/run_eval.py --output v6_finetuned_dense  --backend api --mode dense

# Generate QA pairs (skips companies already in qa_pairs.json)
python eval/generate_qa_pairs.py

# Smoke test: one pair per company, no RAGAS scoring (~10s, ~$0.01)
python eval/run_eval.py --smoke
python eval/run_eval.py --smoke --backend cli   # use claude -p instead of API

# Full eval with custom run name
python eval/run_eval.py --output v2_k8
python eval/run_eval.py --output v2_k8 --backend cli

# Isolate one retrieval leg (hold ingestion + backend fixed, vary only --mode)
python eval/run_eval.py --output v4_dense  --backend cli --mode dense
python eval/run_eval.py --output v4_hybrid --backend cli --mode hybrid   # default
```

## Project structure
```
rag-financial-analyst/
├── app.py                      ← Streamlit entry point (upload + query UI)
├── rag/
│   ├── __init__.py
│   ├── ingest.py               ← PDF → chunks → FAISS index
│   │                             pdfplumber find_tables() + RecursiveCharacterTextSplitter
│   ├── retriever.py            ← FAISS similarity search; single + comparison modes (k=8)
│   └── chain.py                ← Prompt construction + LLM call (api or cli backend)
├── data/
│   ├── reports/                ← PDF files (gitignored)
│   └── indexes/                ← FAISS indexes saved to disk (gitignored)
├── notebooks/
│   └── demo.ipynb              ← Pipeline walkthrough + empirical retrieval findings
├── eval/
│   ├── generate_qa_pairs.py    ← Generate QA pairs from PDFs via claude -p
│   ├── generate_ground_truth.py← Retrieve chunks + write prompts for external GT creation
│   ├── ingest_all.py           ← Re-ingest all 6 companies in one shot
│   ├── run_eval.py             ← RAGAS metrics runner (--backend api|cli)
│   ├── qa_pairs.json           ← 48 QA pairs, 8 per company × 6 companies
│   └── results/                ← Eval run outputs (gitignored)
├── finetuning/
│   ├── ingest_training_companies.py ← Ingest 6 training-only companies (separate from eval)
│   ├── generate_training_pairs.py   ← GPL: Claude generates questions → cross-encoder filters
│   ├── train_embeddings.py          ← MNR fine-tuning → finetuning/models/financial-minilm/
│   ├── training_pairs.json          ← Generated (question, passage) pairs (gitignored)
│   └── models/                      ← Fine-tuned model checkpoint (gitignored)
├── requirements.txt
└── README.md
```

## Tech stack
| Layer | Library | Detail |
|---|---|---|
| PDF parsing | pdfplumber | `find_tables()` for structured extraction; prose from non-table areas |
| Chunking | langchain-text-splitters | RecursiveCharacterTextSplitter for prose; tables split at row boundaries above 800 chars |
| Embeddings | sentence-transformers | all-MiniLM-L6-v2, 384-dim, 256-token max, runs locally |
| Vector store | faiss-cpu | IndexFlatL2, saved as .faiss + .pkl; one index per company |
| LLM (pipeline) | claude-haiku-4-5-20251001 | Via Anthropic SDK or claude -p; selected by CLAUDE_BACKEND env var |
| LLM (RAGAS judge) | claude-sonnet-4-6 | Different model than pipeline to avoid circular self-evaluation |
| UI | streamlit | Single-file app with session state |

## Ingestion pipeline (v2)
```
PDF
→ pdfplumber find_tables(): extract table objects per page
    → _serialize_table(): pipe-delimited rows
    → 60pt anchor band above the bbox, read at y_tolerance=1, prepended as title + column labels
    → one Document per table, content_type="table"
→ pdfplumber extract_text() on the page area outside BOTH table bboxes and anchor bands
    → one Document per page, content_type="text"
→ chunk_documents():
    → tables: split at row boundaries when > 800 chars (_split_table_doc), repeating the
      detected header block and overlapping one row per fragment
    → prose: RecursiveCharacterTextSplitter (chunk_size=500, overlap=50)
→ sentence-transformers encode all chunks → FAISS IndexFlatL2 → saved to disk
```

The anchor band is excluded from the prose area, not merely copied onto the table — see
"The anchor band" below for why that matters.

Each chunk carries metadata: `company`, `page` (1-indexed), `source` (filename), `content_type`, `chunk_index`.

### Table serialization detail
`_serialize_table()` in `ingest.py` converts a pdfplumber table (list of lists) to pipe-delimited rows:
```
Revenue | 394,328 | 391,035 | 383,285
Operating income | 123,216 | 119,437 | 114,301
```
### The anchor band (`_ANCHOR_BAND_HEIGHT = 60`, `_ANCHOR_Y_TOLERANCE = 1`)
The 60pt text band directly above the table bounding box is prepended as a title line — this
"semantic anchor" keeps the table title co-located with its figures in the embedding, so a query
for "net sales by segment" retrieves the right table rather than nearby prose.

`find_tables()` draws the bbox *below* the column-label row, so for a financial statement this
band is also the only place the year headers (`September 27, ... | 2025 2024 2023`) come from.
They are not in the table object at all.

**The band is moved onto the table chunk, not copied.** Its bbox is added to the exclusion list
used for prose extraction. Leaving it in the prose as well (the behaviour before `[this fix]`)
produced one decoy chunk per statement carrying the title, units and year headers but *none of
the figures* — pure topic words with no numeric dilution, which outranked the very table it named.
It was the top hit for `apple_005` at cosine 0.7205, handing the LLM a heading with nothing under
it. Removing it dropped Apple from 693 to 652 chunks.

**Read the band with `y_tolerance=1`.** pdfplumber groups characters into lines by baseline and
merges runs within `y_tolerance` (default 3), sorting the merged result by x. A table title and
the `(In millions)` note beside it sit ~2pt apart, so the default interleaves them character by
character into `CONSOLIDATED ST(AInT mEMilliEoNnsT)S OF CASH FLOWS`. This was mistaken for an OCR
artifact; it is a line-grouping parameter. `y_tolerance=1` eliminates it corpus-wide (Microsoft
4 garbled lines → 0, JPMorgan 2 → 0, Apple and ExxonMobil 1 → 0, no regression elsewhere).

### Table splitting (`_split_table_doc`, `_TABLE_EMBED_LIMIT = 800`)
Tables **are** split, at row boundaries, when they exceed 800 chars. Splitting is mandatory: the
largest unsplit table in the corpus (Apple's cash flow statement, 2,290 chars) is 765 tokens and
`all-MiniLM-L6-v2` truncates at 256, so two-thirds of it would never reach the vector.

Every fragment repeats the table's **header block** and overlaps one data row with the fragment
before it. The header block is found by `_header_boundary()`, which scans for the first line
carrying a financial figure (thousands separator, or a parenthesised negative) and treats
everything above it as title + column labels. This replaced a hardcoded `lines[:2]`, which took
the title and the units note and left every fragment after the first with unlabelled columns —
the LLM could not tell 2025 from 2024.

## Query pipeline (v2)
```
User query
→ dense leg:  embed with all-MiniLM-L6-v2 → FAISS scores over the whole corpus
→ lexical leg: BM25Okapi scores over the same chunk list
→ weighted Reciprocal Rank Fusion of the two rankings (_RRF_K=60, 50/50 weights)
→ cross-encoder (ms-marco-MiniLM-L-6-v2) rescores top rerank_pool=50 candidates
    (rerank=True is the default; pass rerank=False to disable — see "Reranking" in eval history)
→ top-k (default 20, was 8 until 2026-07-18) chunks + query → prompt (SYSTEM_PROMPT in
    chain.py) → Claude Haiku → grounded answer
```

### Hybrid retrieval (`mode="hybrid"`, the default)
`retrieve()` takes `mode="hybrid" | "dense" | "bm25"`. The single-leg modes exist to measure
each retriever separately against a fixed ingestion; `--mode` on the eval runner exposes them.

**Both legs are load-bearing — they fail in opposite directions:**

| | fails on | why |
|---|---|---|
| dense | financial tables | scores generic document topicality; pipe-delimited rows lose to prose (Issue #0) |
| BM25 | synonyms | "net sales" and "revenue" share no tokens (Issue #4) |

Fraction of ground-truth figures present in the retrieved top-8, over the 38 QA pairs whose
ground truth contains figures:

| mode | coverage |
|---|---|
| dense | 34.7% |
| bm25 | 35.9% |
| **hybrid** | **46.2%** ← beats both legs individually |

JPMorgan makes the complementarity concrete: dense scores **0.0%** there and only BM25 recovers
it. Amazon and Walmart run the other way, where BM25 alone is worse than dense.

**Ranks are fused, not raw scores.** BM25 emits unbounded term-frequency sums and FAISS emits
L2 distances; the two are not on a comparable scale and cannot be added directly. RRF sidesteps
this by combining `weight / (_RRF_K + rank)`.

**Weights are 50/50 and a sweep says leave them there:** 0.5 → 46.2%, 0.6 → 46.4%, and both
endpoints collapse (34.7% / 35.9%). The 0.2pp edge for 0.6 is inside the noise on 38 pairs.
Do not tune the weight on this proxy metric and then report it — that is overfitting. Retune
only against the eval harness, and only if a run shows the plateau has moved.

**Not `EnsembleRetriever`.** The index is raw `faiss` + `pickle`, not a langchain vectorstore, so
langchain's `EnsembleRetriever` would force an on-disk format change for ~15 lines of RRF.

**Why k=8:** 10-K balance sheets are often detected by pdfplumber as two separate table objects
(assets section + liabilities/equity section). With k=5, the equity section chunk typically ranks
6–8 after the income statement, equity statement, and assets chunks. k=8 ensures both sections
are present in the context window.

## LLM backend selection

**The answering model and the scoring judge are selected independently.** They used to share one
`--backend` flag, which made them impossible to tell apart: an api-vs-cli run swapped the Haiku
that *writes* the answers and the Sonnet that *grades* them at the same time, so no change in
`faithfulness` or `answer_relevancy` could be attributed to either.

| Flag | Controls | Which metrics it can move |
|---|---|---|
| `--answer-backend api\|cli` | the Haiku that answers each question | `faithfulness`, `answer_relevancy` |
| `--judge-backend api\|cli` | the Sonnet RAGAS judge | **all four** |
| `--backend api\|cli` | shorthand, sets both | all four (and confounds them) |

`context_precision` and `context_recall` take the **answer as no input at all** — they are computed
from question + contexts + ground_truth. Only the judge can move them. This is why the hybrid
result (`context_recall` +0.0922) is robust to everything that touches the answering model.

To isolate the judge — the one open confound in the eval history — hold the answerer fixed:
```bash
python eval/run_eval.py --output v5_judge_api --answer-backend cli --judge-backend api --mode dense
```

**`rag/chain.py` auto-detection** (used by `app.py`):
```python
# CLAUDE_BACKEND env var takes priority; fallback to key presence
_BACKEND = os.environ.get("CLAUDE_BACKEND",
    "api" if os.environ.get("ANTHROPIC_API_KEY") else "cli")
```

**CLI rate limiting**: `ClaudeCLI` (the judge wrapper) acquires a threading lock and sleeps 1.5s
between subprocess calls. RAGAS scoring runs single-threaded on the cli judge — the lock already
serializes it, so extra workers only queue and burn their timeout.

**RAGAS judge is always Sonnet 4.6, the pipeline is always Haiku 4.5** — using the answer-generating
model as its own judge would inflate faithfulness.

**You do not need a flag to isolate the judge for the context metrics — they are already isolated.**
RAGAS's `context_precision` and `context_recall` declare `evaluation_mode=qcg` (question, contexts,
ground_truth). **The answer is not an input.** So swapping the answering model cannot move them by
any mechanism, and a cross-backend run *is* a valid judge-only comparison for those two. Only
`faithfulness` and `answer_relevancy` (`qac`) read the answer, and those are the ones a shared
`--backend` flag confounds — which is what `--answer-backend` / `--judge-backend` now separate.


### 🚨 Every `claude -p` call must run from a neutral cwd (`_CLI_CWD`)

`claude -p` inherits the working directory and loads that project's CLAUDE.md. Launched from the
repo root, **both** the judge and the answerer read this file while being evaluated by it.

- **The judge** could recite the value of the metric it was computing (`context_recall = 0.4094`).
- **The answerer** is worse in one way: this file says *"the retrieved chunks genuinely lack the
  figures"* and counts how many answers carry a "not available" disclaimer. A Haiku primed with
  that is being told to produce the very failure the eval measures — a self-fulfilling prophecy in
  the exact mode under test.

Both now run with `cwd=_CLI_CWD` (an empty temp dir). The `api` backend was never affected.

**Neither the scoring of a run, nor the answers it grades, may depend on what the repo says about
that run.**

## Eval harness
48 QA pairs across 6 companies (Apple, Amazon, Meta, ExxonMobil, Walmart, JPMorgan Chase),
8 questions per company across categories: income_statement, balance_sheet, cash_flow,
segment_performance, expenses, ratios.

### RAGAS metrics
| Metric | What it measures | How it works |
|---|---|---|
| `faithfulness` | Are all claims in the answer supported by the retrieved chunks? | LLM extracts claims from answer, checks each against contexts |
| `answer_relevancy` | Does the answer address the question asked? | Embeds generated questions from the answer, cosine sim to original |
| `context_precision` | Are relevant chunks ranked near the top of the retrieved list? | Rank-weighted MAP — a relevant chunk at position 1 counts more than position 8 |
| `context_recall` | What fraction of ground-truth information is covered by the retrieved chunks? | LLM checks each claim in ground_truth against the context list |

Context precision is rank-sensitive: identical relevant chunks retrieved at rank 1 vs rank 4
yield very different scores. Context recall is claim-based: if ground truth mentions 3 figures
and chunks contain 2 of them, recall = 0.67.

### Reading faithfulness and answer_relevancy swings (read before the eval history below)

The two answer-dependent metrics do **not** fail the same way, and conflating them when a number
moves has produced wrong conclusions in this history before (see `v6_ingestion_fixed`'s ExxonMobil
case and `v8_hybrid_rerank`'s "Reranking" writeup). Know the mechanism before reading a swing as
a quality signal.

**`faithfulness` structurally rewards hedging over informativeness.** It's a ratio over the
answer's *own* claim count — extract claims from the answer (one LLM call), check each against
the context (another LLM call), report supported/total. There is no fixed target of "what a
complete answer should say." A hedge ("this information is not available in the filing") produces
almost no checkable claims, so the ratio trivially lands near 1.0. A complete, correct answer with
real figures and computed deltas produces many claims, and every one is a fresh chance for the
verification LLM — which is demonstrably bad at recognizing legitimate synthesis (a computed
percentage, a paraphrased cause) as "supported" — to flag it as unfaithful even when a human would
agree it's right. Directly confirmed in `v8_hybrid_rerank`: `exxonmobil_001`/`exxonmobil_005` show
the version that actually answered the question scoring *lower* than the version that refused to.
**On top of that**, the verification step is noisy in the plain reproducibility sense — the same
judge-classification-flip already caught on `context_precision` (ExxonMobil, `v6_ingestion_fixed`)
shows up here too: `amazon_001`/`amazon_005` had near-identical, equally-well-sourced answers
across two runs and faithfulness swung 0.889→0.375 and 1.0→0.0. Because the denominator (claim
count) is small, one flipped verdict moves the score 10-20+ points. **Do not read a faithfulness
drop as "the answer got worse" without reading the actual answers** — it has been wrong in that
direction every time this project has checked.

**`answer_relevancy` does not share this bug — it's typically biased the opposite way.** It never
looks at claims or context at all: an LLM reverse-engineers a few questions the answer would suit,
embeds them, and cosine-similarities them against the original question. A hedge/non-answer
generates vague reverse-questions that don't reconstruct the specific original question, so it
scores *low*, not high — confirmed by JPMorgan's pre-fix garbled answers scoring 0.0
answer_relevancy and jumping to 0.94-0.99 once the source text was coherent
(`v7_two_column_fix`), and by ExxonMobil's answer_relevancy moving **+0.1115** in the exact same
`v8_hybrid_rerank` run where its faithfulness cratered −0.3086 from the same underlying change
(more complete answers) — same cause, opposite direction on the two metrics, about as clean a
natural experiment as this harness has produced.

**`answer_relevancy` has its own, different limitation: it measures topicality, not correctness.**
It never touches the retrieved context, so a fluent, on-topic answer citing the *wrong* figures
(last year's table instead of this year's) can still score high. It also runs its similarity check
through the same `all-MiniLM-L6-v2` embedding model this project has already documented a
vocabulary gap for (Known Issue #4, "net sales" vs "revenue") — a generated reverse-question
phrased in different-but-correct financial terminology than the original could plausibly be
undervalued for the same underlying reason dense retrieval is. Not confirmed as an active problem
here, but a live mechanism-level risk worth remembering.

**Practical rule for reading any future run:** `context_precision`/`context_recall` remain the
metrics to trust first (the answer is not their input — see "LLM backend selection" above).
`answer_relevancy` moving with a qualitative change in answer completeness is corroborating
evidence, not just noise. A `faithfulness` move, especially a large one on its own, is the
one to distrust by default — verify by reading a few actual answers before citing it, the same
way `v6`'s ExxonMobil case and `v8`'s Amazon/ExxonMobil case both had to be.

### Eval result history

| Run | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Notes |
|---|---|---|---|---|---|
| v1_baseline | 0.8041 | 0.4075 | 0.2994 | 0.2945 | api judge, k=5, unsplit tables. **Corrected 2026-07-18** — see note below the "content per chunk" section; do not cite the old 0.8354/0.8481/0.6352/0.6580 |
| v2_tables_with_headers | 0.8288 | 0.3256 | 0.2358 | 0.2348 | api judge; header-per-row format confused LLM. **Corrected 2026-07-18**, see below |
| v2_tables_v3 | 0.8571 | 0.4510 | 0.2941 | 0.3163 | api judge, k=5, **unsplit** tables. **Corrected 2026-07-18**, see below |
| ~~v2_k8~~ | ~~0.8287~~ | ~~0.4553~~ | ~~0.3264~~ | ~~0.3105~~ | 🚨 contaminated judge — do not cite |
| ~~v3_chunkfix~~ | ~~0.8671~~ | ~~0.4791~~ | ~~0.3243~~ | ~~0.3125~~ | 🚨 contaminated judge — do not cite |
| ~~v3_hybrid~~ | ~~0.8568~~ | ~~0.6680~~ | ~~0.3891~~ | ~~0.4094~~ | 🚨 contaminated judge — do not cite |
| v4_dense | 🚨 0.8021 | 🚨 0.4575 | ✅ 0.3572 | ✅ 0.3069 | cli judge (clean), **cli answerer (contaminated)**, dense |
| v4_hybrid | 🚨 0.8429 | 🚨 0.6129 | ✅ **0.4367** | ✅ **0.3991** | cli judge (clean), **cli answerer (contaminated)**, hybrid |
| **v4_hybrid_api** | ✅ **0.8648** | ✅ **0.6237** | ✅ 0.3882 | ✅ **0.5107** | ✅✅ api judge **and** api answerer — the only fully clean run |
| **v5_hybrid_s2b** | ✅ **0.8694** | ✅ **0.7022** | ✅ **0.4180** | ✅ **0.5201** | ✅✅ api, k=8, hybrid, **small-to-big retrieval** |
| v6_ingestion_fixed | 0.8625 | 0.7012 | 0.4111 | 0.5196 | same config as v5, **corpus rebuilt** with Known Issues #7-9 fixed (all 12 companies re-ingested) |
| v7_two_column_fix | 0.9046 ⚠️ 46/48 | 0.6685 | 0.3860 | 0.5009 | same config as v6, **JPMorgan + Goldman re-ingested** with Known Issue #11 fixed (two-column de-splicing) |
| v8_hybrid_rerank | 0.8171 ⚠️ 46/48 | 0.6815 | **0.4261** | **0.5814** | same config as v7, **cross-encoder rerank added** (`rerank=True`, pool=50) — see "Reranking" writeup below |
| **v9_k20_prose_s2b** | **0.8964** 47/48 | **0.8404** | 0.3982 | **0.6967** | same config as v8, **k=8→20** and **small-to-big extended to two-column prose** — see "k-widening + prose small-to-big" writeup below |
| v6_finetuned_dense | 0.9170 47/48 | 0.7449 | 0.4235 45/48 | **0.7079** | same config as v9 but **dense-only** (BM25 leg off) and **fine-tuned embeddings** (GPL+MNR, 6 non-eval training companies) — see "Fine-tuned embeddings" writeup below |
| v6_finetuned_hybrid | 0.8869 47/48 | 0.8187 | **0.4304** | **0.7406** | same config as v9, **fine-tuned embeddings**, hybrid — see "Fine-tuned embeddings" writeup below |

**`v4_dense` → `v4_hybrid` is the trustworthy experiment — for the context metrics only.**
Same ingestion, same isolated judge, same k=8; only `--mode` differs.

| | context_recall | context_precision | answer_relevancy | faithfulness |
|---|---|---|---|---|
| **hybrid over dense** | ✅ **+0.0922** | ✅ **+0.0795** | 🚨 +0.1554 | 🚨 +0.0408 |

🚨 **The v4 answerer was still contaminated.** `_CLI_CWD` was applied to the judge but not to
`_answer_question_cli`, so the Haiku *writing* the answers was reading this file — which says
"the retrieved chunks genuinely lack the figures". Fixed now, but it means **`faithfulness` and
`answer_relevancy` on every cli run, v4 included, are not trustworthy.**

✅ **The context metrics are unaffected and the hybrid conclusion stands.** `context_precision`
and `context_recall` are computed from question + contexts + ground_truth — **the answer is not
an input**, so no amount of answerer contamination can move them, and the v4 judge was isolated.
The retrieval-level evidence (figure coverage 34.7% → 46.2%, `apple_005` rank 80 → 6) uses no LLM
at all and independently agrees.

⚠️ `v4_hybrid` faithfulness covers 46/48. This is **not** an infrastructure failure — judge
subprocess failures were zero. RAGAS itself emits `NaN` when an answer yields no extractable
claims ("No statements were generated from the answer"), which is a legitimate verdict on a
noncommittal answer, not a dropped pair. Do not compare a 46-pair mean to a 48-pair mean.

#### CLI judge vs API judge — `v4_hybrid` vs `v4_hybrid_api`

Same ingestion, same k=8, same hybrid mode; only `--backend` differs (and therefore both the
pipeline LLM *and* the RAGAS judge swap together — see "LLM backend selection").

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v4_hybrid (cli) | 0.8429 ⚠️ 46/48 | 0.6129 | **0.4367** | 0.3991 |
| v4_hybrid_api (api) | **0.8648** 48/48 | **0.6237** | 0.3882 | **0.5107** |
| api − cli | +0.0219 | +0.0108 | −0.0485 | **+0.1116** |

**The gap is 100% judge calibration — the answering model cannot be responsible.** RAGAS declares
`context_precision` and `context_recall` as `evaluation_mode=qcg` (question, contexts,
ground_truth): the answer is **not an input**. So although `--backend api` swapped the answerer
*and* the judge together, neither context metric can see the answerer. "The API pipeline generates
answers that steer RAGAS differently" is ruled out for exactly these two metrics.

Not a parsing artifact either: the cli runs logged **zero** `Failed to parse output` /
`ValidationError` / job exceptions, so the cli judge is not silently dropping ground-truth claims
to malformed JSON. It is genuinely grading differently.

Which judge to believe: the **api** judge is raw Sonnet through the Messages API, which is the
configuration RAGAS's prompts were written and calibrated for. The cli judge is the same Sonnet
wrapped in Claude Code's agent harness (its own system prompt, tool scaffolding). Prefer `api` for
any number that will be quoted; use `cli` when there is no API budget, and only compare cli-to-cli.

**Do not mix cli and api runs in the same A/B comparison.** The backend gap on recall (+0.1116) is
*larger* than the hybrid-over-dense gain (+0.0922 on a clean cli judge), so a naive cross-backend
comparison would completely swamp the retrieval signal.

🚧 **The 2×2 is incomplete — `v4_dense_api` is missing.** We have hybrid on both judges, but dense
only on cli. So the hybrid-over-dense gain on the *api* judge is **unknown**, and 0.5107 cannot be
read as an improvement over anything. Run this to close it (any answerer will do — the context
metrics cannot see it):
```bash
python eval/run_eval.py --output v4_dense_api --backend api --mode dense
```

#### Small-to-big retrieval — `v4_hybrid_api` → `v5_hybrid_s2b`

Same ingestion, same k=8, same hybrid mode, same api backend; only retrieval expansion added.
Fragment metadata now carries `parent_content`; `retrieve()` expands split table fragments to
their full parent table and deduplicates by parent identity.

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v4_hybrid_api | 0.8648 | 0.6237 | 0.3882 | 0.5107 |
| **v5_hybrid_s2b** | **0.8694** | **0.7022** | **0.4180** | **0.5201** |
| s2b gain | +0.0046 | **+0.0785** | **+0.0298** | +0.0094 |

All four metrics improve. The largest gain is `answer_relevancy` (+0.0785) — the LLM now
receives the full financial statement rather than a slice, producing more complete answers.
`context_precision` improves (+0.0298) despite the k-collapse concern: deduplication removes
near-identical same-table fragments from the top-k and frees those slots for diverse content,
which lands relevant material higher in the ranking.

`context_recall` improves only modestly (+0.0094). This is smaller than expected given H2 — the
content-per-chunk hypothesis predicted recall would be the primary beneficiary. Two possible
explanations: (a) the api judge was already more lenient on recall (0.5107 vs cli's 0.3991), so
the ceiling is closer; (b) the weak companies (ExxonMobil, JPMorgan) have a retrieval problem
that small-to-big cannot fix — their answer rows never rank in the top-k at all, so expanding
whatever fragment does appear doesn't help.

#### Ingestion fixes — `v5_hybrid_s2b` → `v6_ingestion_fixed`

Same config as v5 (api backend, k=8, hybrid, small-to-big retrieval) — only the corpus differs.
All 12 companies were re-ingested with Known Issues #7 (ruled-table recovery), #8 (prose
misclassified as tables), and #9 (row-fragmented tables) fixed. This is the first eval run against
that corpus.

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v5_hybrid_s2b | 0.8694 | 0.7022 | 0.4180 | 0.5201 |
| **v6_ingestion_fixed** | 0.8625 | 0.7012 | 0.4111 | 0.5196 |
| Δ | −0.0069 | −0.0010 | −0.0069 | −0.0005 |

**All four metrics are flat — within noise for a 48-pair sample, not a regression.** Both runs
score 47/48 for faithfulness (same denominator, directly comparable). Read alongside the
per-company breakdown, not just the aggregate:

| Company | faithfulness Δ | answer_relevancy Δ | context_precision Δ | context_recall Δ |
|---|---|---|---|---|
| Apple | +0.0235 | −0.0087 | +0.0759 | −0.0179 |
| Amazon | −0.0098 | −0.0116 | +0.0731 | +0.0417 |
| Meta | −0.0242 (n=8→7) | −0.0146 | −0.0292 | +0.0042 |
| Walmart | +0.0279 (n=7→8) | **+0.1157** | −0.0853 | −0.0406 |
| JPMorgan Chase | +0.0615 | −0.0904 | +0.0658 | +0.0142 |
| ExxonMobil | −0.1187 | +0.0041 | −0.1417 | −0.0042 |

**Why the flat aggregate doesn't mean the fixes didn't matter — and why JPMorgan's per-company
gain shouldn't be over-read either:** JPMorgan gained on context_precision/recall (+0.0658/+0.0142)
and ExxonMobil dropped sharply on the same two metrics (−0.1417/−0.0042 — precision only, recall is
flat), and these roughly offset across a 6-company mean. But the size of these swings needs a
control, and there is one sitting right in this table: **Walmart's ingestion barely changed at
all** (a separate page-by-page diff found only 1 of 207 pages different), yet its
answer_relevancy moved +0.1157 and context_precision moved −0.0853 — swings as large as anything
attributed to JPMorgan or ExxonMobil above. That means most of the per-company movement in this
table, in both directions, is question-level and judge-level noise on an 8-pair-per-company
sample, not a signal reliably tied to which companies' ingestion actually changed.

Digging into ExxonMobil's specific regression (its two largest movements) supports this reading
rather than a real quality drop:
- **context_precision** (exxonmobil_008, driving nearly the entire company-level swing): the
  retrieved chunk set was almost unchanged (6 of 8 pages identical between runs), and the
  top-ranked chunk — containing the exact `$228.2 billion` figure matching ground truth — is
  byte-identical text in both runs. The judge called the full retrieved set "relevant" in v5
  (precision 1.000) and "not relevant" in v6 (precision 0.000) for that same evidence — a judge
  classification flip, not a retrieval change.
- **faithfulness** (moved on 6 of 8 ExxonMobil questions, one of them *up* substantially): page
  numbers retrieved stayed nearly identical, but small-to-big retrieval expands a ranked fragment
  to its full parent table, and the row-fragment-merge fix (#9) changed what many parent tables
  actually contain. The LLM is plausibly writing genuinely different (not necessarily worse)
  answers from correctly-changed source content, and faithfulness scores each new answer
  independently — noisy on a per-question basis, not evidence of degraded retrieval.

**Bottom line:** treat `v6_ingestion_fixed` as a valid, current baseline. The structural
improvements from Issues #7-9 (recovering JPMorgan's previously-invisible balance sheet,
eliminating prose-as-table and headerless-fragment corruption corpus-wide) are independently
verified at the corpus level and real, but they are not the dominant lever for *this specific
48-question benchmark* — JPMorgan and ExxonMobil remain the two weakest companies by a wide margin
(context_recall ~0.25-0.31 vs ~0.60-0.72 for the other four), most plausibly because JPMorgan's
still-unfixed two-column garbling (Issue #11, 86% of its chunks) caps how much a table-extraction
fix alone can move it, and ExxonMobil's weakness was never diagnosed as an ingestion bug in the
first place (its two-column check came back clean) — it looks more like the dense-embedding
vocabulary gap that fine-tuning (step 8, still paused) was scoped to address.

#### Two-column fix — `v6_ingestion_fixed` → `v7_two_column_fix`

Same config as v6 (api backend, k=8, hybrid, small-to-big retrieval) — only JPMorgan and Goldman
were re-ingested, with Known Issue #11 (two-column prose de-splicing) fixed. Goldman isn't an eval
company, so every point of movement in this comparison is attributable to JPMorgan's re-ingestion.

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v6_ingestion_fixed | 0.8625 (47/48) | 0.7012 | 0.4111 | 0.5196 |
| **v7_two_column_fix** | 0.9046 (46/48) | 0.6685 | 0.3860 | 0.5009 |
| Δ (aggregate) | not comparable — different denominator | −0.0327 | −0.0251 | −0.0187 |

The aggregate looks like a wash or a mild regression. It is neither — it is two opposite, large
effects on JPMorgan alone diluted across 48 questions (JPMorgan is 8/48 ≈ 17% of the benchmark).
The per-company breakdown:

| | v6 | v7 | Δ |
|---|---|---|---|
| JPMorgan faithfulness | 0.8088 (8/8) | 0.8522 (7/8) | not directly comparable |
| JPMorgan answer_relevancy | 0.3541 | 0.6053 | **+0.2512** |
| JPMorgan context_precision | 0.2887 | 0.1490 | **−0.1397** |
| JPMorgan context_recall | 0.3059 | 0.1821 | **−0.1238** |

**The fix delivered exactly what it was built for, on the metrics that read the answer.** Several
JPMorgan questions went from a 0.0 answer_relevancy — RAGAS's score for an answer it judges
off-topic, which for `jpmorgan_chase_002`/`003`/`004` meant an answer visibly built from spliced,
incoherent context — to 0.94-0.99 once the source text was coherent. This is the qualitative
failure mode Issue #11 documented (a Haiku reading two interleaved sentences producing a garbled
or hedging answer), now gone.

**But context_precision and context_recall — the metrics that cannot see the answer, computed
from question + contexts + ground_truth alone — got worse for JPMorgan, not better.** This was
checked against judge noise before being treated as a real effect: companies whose ingestion was
completely untouched by this fix (Walmart, Amazon) show context_recall *identical* between v6 and
v7 (0.5979 and 0.6354 respectively, unchanged to four decimal places), and Apple/Meta/ExxonMobil's
untouched-company recall moved by only ±0.03-0.04 — establishing this specific metric's noise
floor as near zero on this 48-pair harness. JPMorgan's −0.1238 recall move is roughly 4x that
floor. context_precision has a documented noisier history (the ExxonMobil judge-flip case in the
v6 writeup above swung ±0.08 with byte-identical retrieved text), so JPMorgan's −0.1397 there is
closer to, but still larger than, that precedent.

**Mechanism, confirmed by inspecting retrieved contexts directly (`jpmorgan_chase_001`, recall
0.333 → 0.0):** page 49 of JPMorgan's 10-K has a table ("Selected income statement data": exact
`Noninterest revenue $87,004`, `Net interest income 95,443`, `Total net revenue 182,447`) sitting
beside a "Firmwide overview" narrative paragraph (`"Total net revenue was $182.4 billion..."`) in
two columns. Under the pre-fix splice, both landed in **one** chunk — the interleaving garbled the
prose but left the numbers, which sit on their own lines, intact — so that single chunk carried
both the precise figures and enough narrative language to rank in the top-8 by both legs of hybrid
retrieval. Issue #11's fix correctly separates this into two clean chunks. But retrieval now has
to choose between them, and for this query the narrative chunk (closer to the query's own phrasing)
outranks the table chunk — the table carrying the NII/noninterest breakdown the ground truth
needs drops out of the top-8 entirely. Splitting one lucky, answer-complete chunk into two
answer-partial chunks is a chunk-boundary effect in the same family as the "content per chunk" H2
finding that originally motivated small-to-big retrieval (see `v2_tables_v3` vs `v4_hybrid` above)
— except here the *fix* is what shrank the chunk, not the original table splitter.

**Bottom line: do not read `v7_two_column_fix` as an unqualified win or an unqualified regression.**
The fix is doing its documented job — corpus-wide validation (zero changed pages on the 10
non-two-column companies) and the qualitative answer-quality jump both hold — but it surfaced a
new, genuine retrieval-ranking side effect specific to JPMorgan that partially offsets the gain on
the two metrics this project treats as the trustworthy signal for retrieval quality. Candidate
follow-ups, not yet attempted: check whether this is a k=8 ceiling effect (does the table chunk
reappear at k=10-12?), or whether small-to-big's parent-expansion should apply to split prose
columns the same way it already does to split table fragments.

#### Reranking — `v7_two_column_fix` → `v8_hybrid_rerank`

Same config as v7 (api backend, k=8, hybrid, small-to-big) — only `rerank=True, rerank_pool=50`
added. This is the first of the two follow-ups the two-column-fix writeup left open: does a
cross-encoder rerank of the hybrid candidates recover the JPMorgan context-metric regression
Issue #11 introduced (splitting one lucky combined table+narrative chunk into two chunks that now
compete for the top-8, with the narrative chunk usually winning)?

**Pool size 50 is not a guess.** Swept `rerank_pool` (N) from 1 to JPMorgan's full 3,556-chunk
index on a proxy (rank-weighted AP@8 as a precision stand-in, ground-truth-figure top-8 coverage
as a recall stand-in): coverage plateaus at N≈50, AP plateaus at N≈300, and reranking against the
*entire corpus* (N=3,556) scores identically to N≈300 — there is no larger-N gain to chase, because
the cross-encoder's score for a given (query, chunk) pair doesn't depend on N; N only gates which
chunks compete, and once the pool is large enough to contain the model's own global top-8 nothing
past that point can change the outcome. 50 sits at the recall knee and already captures nearly all
the precision gain too. Separately, holding rerank_pool=300 fixed and sweeping the final k found a
much bigger, distinct lever: coverage is flat from k=8 to k=16 then jumps 0.42→0.47 at k=20 and
→0.58-0.60 by k=50-100 — i.e. many "missing" answer chunks are being ranked outside the top-8/16 by
the cross-encoder but not permanently lost. **Not yet tested against real RAGAS** — k is not
currently a CLI flag on `run_eval.py`. Candidate follow-up.

**Aggregate — both context metrics improve, faithfulness drops:**

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v7_two_column_fix | 0.9046 (46/48) | 0.6685 | 0.3860 | 0.5009 |
| **v8_hybrid_rerank** | 0.8171 (46/48) | 0.6815 | **0.4261** | **0.5814** |
| Δ | **−0.0875** | +0.0130 | +0.0401 | +0.0805 |

**The targeted fix worked.** JPMorgan's context metrics — the ones Issue #11 regressed — recover
to roughly `v6_ingestion_fixed` (pre-regression) levels:

| JPMorgan Chase | v6 (pre-regression) | v7 (regressed) | v8 (rerank) |
|---|---|---|---|
| context_precision | 0.2887 | 0.1490 | 0.2771 |
| context_recall | 0.3059 | 0.1821 | 0.3077 |

**But the aggregate faithfulness drop is concentrated entirely outside JPMorgan.** Per-company
faithfulness Δ (v7→v8): Apple +0.0301, Meta +0.0601, Walmart −0.0302, JPMorgan −0.0252 (small, as
expected), **Amazon −0.2367**, **ExxonMobil −0.3086**. Both of the latter also *improved* sharply on
context_recall in the same run (Amazon +0.0717, ExxonMobil +0.1917 — its best-ever score on this
metric). A large recall gain paired with a large faithfulness drop on the same two companies
warranted checking before accepting either number, the same standard applied to every other
suspicious per-company swing in this history (see the ExxonMobil judge-flip case under
`v6_ingestion_fixed` above).

**Direct inspection of the four worst-hit questions (exxonmobil_001, exxonmobil_005, amazon_001,
amazon_005) found no case where v8's answer was actually worse — two distinct non-regression
explanations account for all four:**

- **RAGAS's faithfulness metric structurally rewards hedging over informativeness.**
  `exxonmobil_005`: v7 answers "Leverage Ratio Information: **this information is not available in
  the filing**" — a hedge with almost no checkable claims, scored 0.692. v8 actually answers it
  (debt-to-capital ratio 14.0%/13.4%/16.4% across three years, real sourced figures), scored lower
  (0.5). `exxonmobil_001` is the same shape: v7 gives a flat non-answer ("I cannot give you a
  complete answer"), scored 1.0; v8 gives the exact ground-truth figures ($334.7B→$323.9B, −3.2%),
  scored 0.5. A hedging answer has few extractable claims to check, so it trivially scores near-
  perfect; a detailed correct answer has many claims, and any one phrased slightly differently from
  the source (a computed percentage, a paraphrased cause) can be flagged "unsupported" even when
  substantively right. More informative answers have more surface area to be penalized — structural,
  not a sign the answer is worse.
- **Plain judge-scoring noise on answers that are substantively unchanged.** `amazon_005`: v7 and
  v8 report identical figures ($624.9B→$818.0B assets, $286.0B→$411.1B equity, same drivers, same
  sources) — the only difference is one added attribution detail. Faithfulness: 1.0 → **0.0**.
  `amazon_001`: same shape, same figures and sources, formatting-only differences
  (`$716.924 billion` vs `$716,924 million`). Faithfulness: 0.889 → 0.375. Matches the
  byte-identical-context judge-classification-flip already documented for ExxonMobil's
  `context_precision` under `v6_ingestion_fixed` — same unreliability, different metric.

**Bottom line: treat `context_precision`/`context_recall` as the trustworthy signal here, per this
project's established convention, and read the faithfulness drop as a probable judge-reliability
artifact, not a genuine regression** — in every inspected case v8's answer was equal to or more
complete/correct than v7's, never worse. Reranking is a real, targeted fix for the two-column
regression.

**✅ Promoted to the default (2026-07-18).** `rerank=True` is now `retrieve()`'s default (was
`rerank=False`, opt-in). The direct-inspection evidence above — checked against the worst four
drops specifically, not a cherry-picked easy case, and converging with an independent precedent
already in this history (the ExxonMobil `context_precision` judge-flip under
`v6_ingestion_fixed`) — was judged strong enough to act on without waiting for the two things
originally listed as blocking: the k-widening follow-up is a separate, additional lever, not a
prerequisite for trusting this one; and a full 16-question re-check or a judge-reproducibility
rerun would tighten the evidence further but weren't judged necessary to reach this call. If a
future run surfaces a *new* large faithfulness drop, don't reflexively re-litigate this one —
check whether it fits the same two known patterns (hedge-vs-complete-answer, or judge noise on an
unchanged answer) before treating it as a fresh regression.

#### k-widening + prose small-to-big — `v8_hybrid_rerank` → `v9_k20_prose_s2b`

Two follow-ups left open by the two-column-fix and reranking writeups above, tested together
rather than in three separate real RAGAS runs. They are not independent: both target the exact
same JPMorgan regression (splitting one lucky table+narrative chunk into two chunks that compete
for the top-8, narrative usually winning), so their effects could overlap or cancel rather than
add — worth checking in combination before spending real eval budget on either alone.

**Change 1 — `k`: 8 → 20**, capped at 20 for latency (a k-widening proxy sweep in an earlier
session found coverage kept climbing well past 20, but 20 was set as a hard ceiling on
prohibitive-latency grounds, not because it was the technical optimum). Required adding a `--k`
CLI flag to `eval/run_eval.py` (previously hardcoded to 8 in `run_rag_pipeline()`); `retrieve()`
already accepted `k` as a parameter.

**Change 2 — small-to-big extended to two-column prose** (JPMorgan/Goldman only, Known Issue
#11's fix). Small-to-big previously applied only to split financial tables: `_split_table_doc()`
tags each fragment with `parent_content` (the whole table's text), and `retrieve()` expands and
dedups on it generically. Two-column prose fragments never got this — `_extract_prose()` joined
both columns into one string with `"\n".join(parts)` before `chunk_documents()` ever saw it, so a
fragment could straddle the seam between two unrelated columns with no way back to a coherent
parent.

**Column-level parent, not whole-page.** `_extract_prose()` now returns `[left_text, right_text]`
instead of joining them — each column is its own Document, tagged `is_two_column: True` only when
the two-column path actually fired (never on ordinary single-column pages, including
single-column JPMorgan/Goldman pages). `chunk_documents()`'s prose branch mirrors
`_split_table_doc`'s pattern: a fragment gets `parent_content` = its own column's full text only
when `is_two_column` is set and the column produced more than one fragment. Whole-page-as-parent
was considered and rejected — it would hand back two independent column narratives concatenated
as one semantic unit on expansion, reintroducing the same "unrelated things treated as
continuous" failure Issue #11 fixed, just one level up. Column-as-parent keeps "parent = the
coherent unit a fragment belongs to," the same principle `_split_table_doc` follows by parenting
on a whole table, not a whole page. Re-ingesting JPMorgan and Goldman confirmed the mechanism
fired as expected: 1,560 of JPMorgan's 3,621 chunks (43%) and 2,263 of Goldman's 5,626 (40%) are
now tagged `is_two_column`, with `parent_content` attached on all but a handful (the ones that
came out as a single fragment, where expansion would be a no-op).

**Proxy-sweep first, one real RAGAS run to confirm — the established pattern from the
`rerank_pool` sweep.** A rank-weighted-AP@k / ground-truth-figure-coverage@k proxy (no LLM calls)
was run against the re-ingested JPMorgan corpus across all four cells of the 2×2 grid, simulating
"prose fix off" by ignoring `parent_content` on `is_two_column` chunks specifically (table
small-to-big untouched in both variants):

| config | AP@k | coverage@k |
|---|---|---|
| k=8, prose fix off (≈v8) | 0.9321 | 0.4985 |
| k=8, prose fix on | 0.9628 | 0.5506 |
| k=20, prose fix off | 0.9114 | 0.5811 |
| **k=20, prose fix on** | **0.9488** | **0.6198** |

The combination dominates the `v8`-equivalent baseline on both proxies (AP +0.0167, coverage
+0.1213) and beats each individual change's coverage number too — decisive enough to skip
separate k-alone and prose-alone real RAGAS runs and confirm the combination directly.

**Real RAGAS confirms it, aggregate:**

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v8_hybrid_rerank | 0.8171 (46/48) | 0.6815 | **0.4261** | 0.5814 |
| **v9_k20_prose_s2b** | **0.8964** (47/48) | **0.8404** | 0.3982 | **0.6967** |
| Δ | +0.0793 | +0.1589 | −0.0279 | **+0.1153** |

**JPMorgan — the target of both interventions — improved on both context metrics at once for the
first time in this whole regression saga:**

| JPMorgan Chase | v6 (pre-regression) | v7 (regressed) | v8 (rerank, partial recovery) | v9 (k=20+prose) |
|---|---|---|---|---|
| context_precision | 0.2887 | 0.1490 | 0.2771 | **0.3371** |
| context_recall | 0.3059 | 0.1821 | 0.3077 | **0.6333** |

v7's fix improved answer-facing metrics but broke both context metrics; v8's reranking partially
recovered them; v9 is the first run where JPMorgan clears its pre-regression (`v6`) baseline on
**both** — context_recall more than doubles (+0.3256 over v8 alone), and it's the largest
per-company recall gain in the run (every company's context_recall improved, from Meta's +0.0229
to JPMorgan's +0.3256 — k-widening is a universal lever, not JPMorgan-specific, but the
combination with the prose fix lands hardest exactly where it targeted).

**The cost is on context_precision, and it's not JPMorgan-specific either:** Apple −0.0331,
Amazon −0.0882, Meta −0.1034 (Walmart/ExxonMobil roughly flat, JPMorgan actually improved).
Expected mechanism: truncating at k=20 instead of k=8 keeps more marginal-ranked candidates even
after reranking, diluting precision most on companies whose top-8 was already precision-heavy
(Apple and Meta had the two highest context_precision scores in `v8`). Aggregate context_recall
gained roughly 4x what aggregate context_precision lost — read as a real net win by this
project's own standard (context_recall/precision are qcg; the answer is not their input, so
neither can be attributed to the answering model).

**faithfulness/answer_relevancy moved up almost everywhere** (Apple and Meta dipped slightly on
faithfulness while answer_relevancy still rose for both) — matches the already-documented
hedge-vs-complete-answer pattern from the `v8` writeup above, not a new finding to chase.

**Latency — measured, not estimated, JPMorgan-for-JPMorgan against the `v8` (k=8) run's own log**
(same questions, same company, isolating the k effect from cross-company context-size variance):
retrieve+answer phase averaged **~3.9s/question at k=8 → ~6.5s/question at k=20**, a ~1.7x
increase. Mechanism: more chunks *and* small-to-big expansion means several of those chunks are
now a full table or a full prose column rather than a ~500-char fragment, so the Haiku answer
call's prompt is substantially larger at k=20. This is the exact tradeoff the k≤20 latency ceiling
was set to bound — the measurement confirms the direction of concern but doesn't change the
call, since 20 was already the accepted ceiling going in.

**✅ Promoted to the default (2026-07-18).** `retrieve()`'s `k` default is now 20 (was 8);
`eval/run_eval.py`'s `k` parameter and `--k` flag default were updated to match, the same way
`rerank`'s default was kept in sync between the two files. `app.py` calls `retrieve()` without
passing `k` explicitly, so the Streamlit app picks up the new default automatically, same as it
did for `rerank=True`.

#### Fine-tuned embeddings — `v9_k20_prose_s2b` → `v6_finetuned_dense` / `v6_finetuned_hybrid`

Build step 8 (see "Fine-tuning pipeline" below). GPL-style training pairs (1,602, 6 non-eval
companies) generated 2026-07-19; Netflix and Goldman Sachs capped 325→300 and 510→300 before
training so no one company's vocabulary dominates MNR's unweighted batch sampling (Goldman was
32% of the raw data). MNR fine-tuning ran 5 epochs, eval_loss falling monotonically each epoch
(0.334 → 0.260 → 0.219 → 0.203 → 0.202) — no sign of overfitting at this pair count. All 6 eval
companies re-ingested with the fine-tuned model (`FINETUNED_MODEL_PATH=finetuning/models/
financial-minilm python eval/ingest_all.py`); chunk counts matched the base-model corpus
exactly (Apple 652, JPMorgan 3,610, etc.) — only the vectors changed, not the extraction or
chunking logic.

**Cheap proxy check before spending on ingestion or eval — the established pattern from the
`rerank_pool` and k sweeps.** Loaded both models in-memory against the *existing*, unmodified
chunk text (page_content doesn't depend on which model embeds it) and measured where a known
answer chunk ranks under dense-only cosine similarity, replicating Known Issue #0's original
methodology, on the three worst dense-retrieval eval companies:

| Company | Query | Base rank | Fine-tuned rank | out of |
|---|---|---|---|---|
| Apple (`apple_005`) | cash from operating activities | 80 | 11 | 651 |
| ExxonMobil | cash from operating activities | 33 | 3 | 1,129 |
| JPMorgan Chase | total net revenue | 254 | 175 | 3,621 |

Directionally positive on all three (JPMorgan least so) — enough to justify the real
re-ingestion + RAGAS run, not a metric in its own right (single query per company, dense-only,
no rerank/hybrid/small-to-big layered on top the way the real pipeline applies them).

**Real RAGAS aggregate, against `v9_k20_prose_s2b` — the correct baseline, not the `v4_dense` /
`v5_hybrid_s2b` targets the Eval plan section originally named.** Those predate the k=8→20 and
`rerank=True` promotions; comparing against them would confound the embedding-model effect with
two unrelated retrieval-config changes already baked into every run since `v9`. `v9` holds
everything else constant, but not *quite* everything: re-ingesting the 6 eval companies to pick up
fine-tuned embeddings also silently applied Known Issue #14's prose-detection fix to them (that
fix isn't company-gated, unlike #11's two-column fix — see Known Issue #14's updated status),
removing 40 zero-digit table chunks corpus-wide (Apple 1, ExxonMobil 7, JPMorgan 32→16). Small
relative to each company's total chunk count, not expected to change the conclusions below, but a
real second variable this comparison isn't fully isolating — noted here rather than glossed over:

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| v9_k20_prose_s2b (base embeddings, hybrid) | 0.8964 (47/48) | 0.8404 | 0.3982 | 0.6967 |
| v6_finetuned_dense (fine-tuned, dense-only) | 0.9170 (47/48) | 0.7449 | 0.4235 (45/48) | **0.7079** |
| **v6_finetuned_hybrid** (fine-tuned, hybrid) | 0.8869 (47/48) | 0.8187 | **0.4304** | **0.7406** |

Fine-tuning improved both context metrics in hybrid mode (+0.0322 precision, +0.0439 recall) —
the two this project treats as trustworthy since the answer is not their input. faithfulness and
answer_relevancy dipped slightly (−0.0095 / −0.0217), within the noise band this project's
history has repeatedly found for those two (see "Reading faithfulness and answer_relevancy
swings" above) — not investigated further per that established rule, since neither drop is
large on its own.

**But the per-company breakdown does not show the gain where fine-tuning was aimed, and that's
the finding worth remembering here, not the aggregate.** Training companies were picked
specifically so Goldman Sachs' vocabulary would transfer to JPMorgan and Chevron's to
ExxonMobil (see the training-company table below) — the two companies Known Issue #0 documented
as nearly invisible to dense retrieval (JPMorgan 0.0% coverage, ExxonMobil 11.4%). Comparing
`v9` (base) to `v6_finetuned_hybrid` per company:

| Company | context_recall Δ | context_precision Δ |
|---|---|---|
| Apple | +0.1125 | +0.0691 |
| Walmart | +0.0873 | +0.0277 |
| Amazon | +0.0833 | +0.0310 |
| Meta | −0.0250 | +0.0762 |
| JPMorgan Chase (Goldman-targeted) | +0.0105 | +0.0290 |
| ExxonMobil (Chevron-targeted) | −0.0051 | **−0.0396** |

**The largest gains landed on Apple, Walmart, and Amazon — companies with no specific training
analog — while the two companies fine-tuning was explicitly built to fix moved only marginally
(JPMorgan) or slightly backwards (ExxonMobil, on the metric that matters most for a company
already this weak).** Most of the aggregate context_recall gain is not coming from where the
training-company sector-matching rationale predicted it would. Candidate explanation, not yet
confirmed: 4 of the 6 training companies (Microsoft, Netflix, Johnson & Johnson, NVIDIA) are
"breadth" picks rather than JPMorgan/ExxonMobil-targeted, and Goldman's share of training data was
just cut from 510 to 300 pairs for the unrelated diversity reason recorded above — between the
breadth-company majority and the cap, general financial-statement vocabulary shared across most
10-Ks may be the dominant thing MNR actually learned, which would help already-strong companies
(Apple, Amazon, Walmart's phrasing is closer to the training mix) more than it closes JPMorgan's
or ExxonMobil's specific vocabulary gap. Not confirmed — would need per-company error analysis on
the actual missed queries to establish, not just the aggregate metric delta.

**Fine-tuned dense alone (0.7079 recall) still trails fine-tuned hybrid (0.7406) — do not read
this run as license to drop BM25.** Consistent with Known Issue #0's standing guidance: fine-tuning
narrowed the dense leg's vocabulary gap, it did not close it. Hybrid still wins.

**Coverage note, and a documented cost-saving technique.** `v6_finetuned_hybrid`'s first scoring
attempt lost 9 of 48 pairs to the Anthropic account running out of credit mid-run (`credit balance
is too low`, not a legitimate RAGAS NaN) — confirmed by checking which failures were
`BadRequestError` (billing) vs the ordinary `TimeoutError`/"no statements generated" this project's
history already documents as expected background noise (see `v6_finetuned_dense`'s own 47/48 and
45/48 coverage, which came from timeouts, not billing). Rather than rerun all 48 pairs (paying
again for the ~85-94% that already scored cleanly), only the 9 affected pairs (`apple_004/005/006,
amazon_007/008, exxonmobil_008, jpmorgan_chase_001/002, walmart_005`) were re-scored — reusing the
already-saved question/answer/contexts/ground_truth (no re-retrieval, no re-answering) and
re-invoking only the RAGAS judge on those rows, then merging the result back into the same file.
Final coverage: 47/48, 48/48, 48/48, 48/48 (`walmart_005` faithfulness stayed null — legitimate
"No statements were generated from the answer" on a hedge, the ordinary kind of gap this project
already treats as expected, not a re-run target). **This is a reusable pattern**: when a run is
interrupted by an infrastructure or billing failure rather than a legitimate judge NaN, identify
the exact missing `(pair, metric)` set from the saved `per_question` records and re-score only
those — it is not a partial or degraded result, since RAGAS scores each row independently and the
already-scored 85-94% never needed to be touched.

**Not promoted to the default.** Unlike `rerank=True` and `k=20`, which had unambiguous aggregate
*and* per-company wins before being promoted, this result is mixed: real aggregate improvement on
the trustworthy metrics, but the improvement isn't demonstrated to come from closing the
vocabulary gap the fine-tuning was built to close, and the one company weak enough to worry about
(ExxonMobil) moved backwards on context_precision. `FINETUNED_MODEL_PATH` remains opt-in via env
var — `ingest.py`/`retriever.py` still default to base `all-MiniLM-L6-v2` with no env var set. Do
not hardcode the fine-tuned model as the default until the per-company mechanism above is
understood or a second training run (larger pool, or reweighted toward JPMorgan/ExxonMobil's
specific training analogs) shows the targeted companies actually benefiting.

#### The contaminated runs, and what they did and did not distort

The `v2_k8` / `v3_*` rows were scored by a judge that could read this file (see "Judge
contamination" below). They are struck out and must not be cited. But the re-run shows the
contamination **did not change the conclusion**:

| A/B | context_recall | context_precision | answer_relevancy |
|---|---|---|---|
| contaminated (`v3_chunkfix` → `v3_hybrid`) | +0.0969 | +0.0648 | +0.1889 |
| **clean** (`v4_dense` → `v4_hybrid`) | **+0.0922** | **+0.0795** | **+0.1554** |

Hybrid's advantage survives on an uncontaminated judge, essentially unchanged. The fear that the
hybrid arm had been inflated by docs announcing its own success was worth testing and proved
mostly unfounded — the priming was worth roughly half a point of recall.

What contamination *did* move is **faithfulness** (0.8671 → 0.8021 on the dense arm). A judge
that has read "hybrid fixes this" is more willing to accept an answer's claims. So the metric to
distrust on the old runs is faithfulness, not the context metrics.

#### 🚨 Correction (2026-07-18): `v1_baseline`/`v2_tables_with_headers`/`v2_tables_v3` were
mis-transcribed for months — do not cite the old numbers, and see the retraction below

The eval history table above reported `answer_relevancy`/`context_precision`/`context_recall` for
these three earliest runs at roughly **2x their real values** (faithfulness was close to right).
Caught by directly reading each file's own stored `metrics` field, which does not match what was
written here:

| Run | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| v1_baseline | 0.8041 | 0.4075 | 0.2994 | 0.2945 |
| v2_tables_with_headers | 0.8288 | 0.3256 | 0.2358 | 0.2348 |
| v2_tables_v3 | 0.8571 | 0.4510 | 0.2941 | 0.3163 |

`git log -S "0.8354" CLAUDE.md` traces the error to `4988182`, the very first "update CLAUDE.md to
reflect v2 state" commit — written right after the eval harness shipped and never re-checked
against the underlying JSON as every later row got added beneath it. **Comparisons *between* these
three rows still hold** (the ~2x inflation was uniform, not a scramble — v2_tables_with_headers
really did regress on relevancy/recall from the header-per-row bug, v2_tables_v3 really did fix
it). What it broke was every comparison *against a later run*: the inflated numbers made the
earliest, weakest configuration (k=5, no hybrid retrieval, no ingestion fixes) look like the best
one in the entire history. It wasn't — v1_baseline's real context_recall (0.2945) is the lowest in
this table, exactly what a pre-hybrid baseline should score.

Root cause unconfirmed — `eval/results/` is gitignored, so whatever file the original number came
from, if it ever differed from what's on disk now, is unrecoverable. Two candidates, both worth
guarding against regardless of which one it was: a plain transcription error, or — `run_eval()`'s
default output name is `v1_baseline_{today's date}` with no uniqueness beyond the date, so a second
same-day run without `--output` silently overwrites the first; if this file was written from an
earlier same-day run's console output before a later same-day rerun overwrote the file on disk, the
two would disagree permanently with no way to reconcile after the fact. Either way: **a number in
this file is a claim about a JSON file, not a fact in its own right. Verify against
`eval/results/<run>.json`'s own `metrics` field before citing or building on an old row** —
especially one from before the eval harness matured, when nothing else had cross-checked it yet.

#### Why `v4_hybrid` (0.3991) does *not* need explaining relative to `v2_tables_v3` — retracted

This section used to ask "why does `v2_tables_v3` (0.6960) still beat `v4_hybrid` (0.3991)" and
built a two-hypothesis test to explain a gap that never existed. `v2_tables_v3`'s real
context_recall is **0.3163** — 0.0094 *higher* than `v4_dense`'s 0.3069 (nearly identical, not a
0.39-point gap) and lower than `v4_hybrid`'s own 0.3991. There is no dramatic recall regression
from table-splitting here to explain.

**H1 (judge contamination, ruled out) still stands** — that comparison (`v4_dense` 0.3069 vs
0.3125 contaminated) never depended on the wrong `v2_tables_v3` number and is unaffected by this
correction.

**H2 ("content per chunk" causes a big recall loss from splitting) is retracted, not confirmed.**
The comparison that appeared to support it was built on a number wrong by a factor of ~2.2x. The
real, much smaller residual gap (`v2_tables_v3` unsplit-**api** 0.3163 vs `v4_dense` split-**cli**
0.3069) is well within the size of the documented api-vs-cli judge gap on this exact metric
elsewhere in this file (+0.1116, see "CLI judge vs API judge" above) — and that confound (this
section's own original ⚠️ note: `v2_tables_v3` used the api judge, `v4_dense` used cli) was never
closed. With the headline number gone, there is nothing left in this comparison pointing at
"content per chunk" as a real, measured effect.

**This does not retract small-to-big retrieval's benefit — that rests on its own, independent,
correctly-documented comparison** (`v4_hybrid_api` → `v5_hybrid_s2b`, all four metrics improved —
see that section above, unaffected by any of this). What's retracted is the *original
justification* for prioritizing it. Splitting was already known to be mandatory on its own grounds
(a 765-token table will never fit a 256-token embedder) and decoupling match-on from returned
content is sound logic regardless — small-to-big was a reasonable thing to build either way. The
specific "we lost this much recall to splitting, here's the fix" argument that motivated building
it first, though, was never actually supported by data.

## ⚠️ Known issues — do NOT re-introduce these patterns

**0. Dense retrieval cannot surface financial tables — FIXED by hybrid retrieval**

**Do not remove the BM25 leg from `retrieve()`.** This section records why it exists.

**This was originally filed as a table-chunking bug. That diagnosis was wrong.** Chunking *was*
broken, and is now fixed (see "Table splitting" above), but fixing it did not restore recall.
The chunking defects were masking the real blocker, which is the embedding model.

Measured on Apple's cash flow statement (page 36), query `apple_005`, which needs
`Cash generated by operating activities | 111,482 | 118,254`. After the chunking fix, against
the full 652-chunk Apple index:

| Chunk | Cosine | Rank |
|---|---|---|
| p45 prose — `"2023, respectively."` | 0.6876 | 1 |
| p29 prose — generic risk-factor boilerplate | 0.6156 | 2 |
| **cash flow fragment holding the answer row** | **0.4311** | **80 / 652** |

Under dense retrieval the top-8 is **entirely prose**. `all-MiniLM-L6-v2` scores generic
*financial-document topicality*, not answer-bearing content: it rates the vacuous fragment
`"2023, respectively."` at 0.69 while rating a clean, correctly-headed
`Cash generated by operating activities | 111,482` line at 0.50. **No chunk boundary can fix
this** — the table is well-formed, correctly headed, and still loses to boilerplate by 0.26 cosine.

This is Known Issues #3 and #4 (prose/keyword mismatch, "net sales" vs "revenue") biting the
whole pipeline rather than just the retrieval step.

**The fix is the BM25 leg of the hybrid retriever.** `operating activities` is a rare exact term
sitting verbatim in the target row, so lexical matching finds what the embedding cannot. On
`apple_005` it pulls the answer row from rank **80 → 6** and the financing rows from **58 → 2**;
both enter the top-8 for the first time. Corpus-wide, top-8 figure coverage goes 34.7% (dense)
→ 46.2% (hybrid). See "Hybrid retrieval" above.

The chunking fix is its prerequisite, not a substitute: BM25 gets the row into the context
window, and the repeated year header is what makes it *readable* once there.

**Confirmed on the eval harness, clean judge:** `v4_dense` → `v4_hybrid`, same ingestion, same
isolated judge, same k — only `--mode` differs. context_recall **0.3069 → 0.3991**,
context_precision 0.3572 → 0.4367, answer_relevancy 0.4575 → 0.6129.

**Still not solved:** 46.2% figure coverage / 0.3991 recall is an improvement, not a cure.
ExxonMobil (recall 0.146) and JPMorgan (0.158) remain weak. Two levers remain, and they attack
different halves of the problem:
- **small-to-big retrieval** — recovers the claim coverage lost to splitting (see the eval
  history section); targets `context_recall` directly
- **fine-tuned embeddings** (build step 7) — targets the dense leg's vocabulary gap, which BM25
  cannot cover

What the chunking fix did buy, for the record: the answer fragment went from cosine 0.3114 and
**not in the top 50** (unsplit) to 0.4311 at rank 80/652 — plus correct year headers on every
fragment, a de-garbled title, and the removal of the decoy chunks described above.

Verify cheaply before any eval run: the fragment holding the answer row should enter the top-8.

**1. Do not revert to `page.extract_text()` for the full page**
`page.extract_text()` flattens income statement / balance sheet tables into a stream of
concatenated headers and numbers — "Revenue 394,328 391,035 Operating income 123,216..." —
which embeds poorly and makes figures unretrievable. v2 fixes this with `find_tables()` +
separate serialization. If removing table extraction for any reason, the entire financial
figure retrieval degrades.

**2. LLM query rewriting worsens retrieval for specific financial queries**
Tested and confirmed: rewriting "what was revenue in Q3?" into a more natural form moves the
query vector *away* from relevant chunks. `rewrite_query_for_retrieval()` in `chain.py` exists
for experimentation only — do not add it to the main pipeline. It helps for vague queries but
hurts for specific financial ones where exact terminology matters.

**3. Natural language queries underperform keyword queries at the retrieval step**
"net sales 2025 2024" retrieves better than "what were the net sales and how do they compare
to the previous year?" — the former resembles document language, the latter is conversational.
The full pipeline handles natural language fine (LLM bridges the gap). QA pairs in
`eval/qa_pairs.json` are written in natural language. Only apply this rule if evaluating the
retrieval step in isolation.

**4. Semantic mismatch between query language and document terminology**
Apple's 10-K uses "net sales", not "revenue". Generic embeddings treat these as only weakly
related. This is a core motivation for fine-tuning (v2 step 4).

**5. Header-per-row table serialization degrades answer quality**
Tested in v2_tables_with_headers: formatting each row as "Revenue: 394,328 | Revenue: 391,035"
caused the LLM to say figures were "not available" even when the right chunk was retrieved.
The embedding was fine; the generated text was unreadable as financial data. Use plain
pipe-delimited rows instead.

**6. Amazon page 24 garbled text (pre-existing pdfplumber artifact)**
`where Nweet rseacleosr din rcelvuedneu...` — OCR/encoding issue on a specific Amazon 10-K page.
Not introduced by any v2 changes. The chunk ranks in retrieval but the LLM correctly ignores it
and falls back to other chunks. Track for future EDGAR HTML ingestion path.

### 🔍 Ingestion audit (started 2026-07-16) — four distinct table-extraction bugs found

Triggered by spot-checking fine-tuning training-pair quality: a large fraction of table chunks
across **every** company (62% training corpus, 77% eval corpus, up to 89% for JPMorgan) carry no
fiscal-year header. That one symptom turned out to have four separate causes. Only the first is
fixed so far.

**7. `find_tables()` misses statements ruled with horizontal-only lines — ✅ FIXED for JPMorgan/Goldman**
Some statements (JPMorgan's Consolidated Balance Sheet, page 169; several "Selected Metrics" and
Parent Company schedules, often two side by side on one page) are typeset with horizontal-only
ruling lines — column alignment is whitespace, not a grid. `find_tables()`'s default strategy
needs vertical lines to infer columns and returns **zero tables** for the whole page; the
statement then falls through to `extract_text()`, where Known Issue #11 below can also interleave
it into nonsense. Confirmed directly on JPMorgan page 169 (verified as the real balance sheet via
"Total assets"/"Total liabilities"/"Total stockholders" markers all present): 17 horizontal lines
spanning the statement width, zero vertical lines, `find_tables()` → 0 objects. Corpus-wide on
JPMorgan: of 462 `find_tables()` objects total, 307 (66%) were prose misclassified as tables
(Issue #8) and the handful of genuinely numeric ones topped out at 9 rows — nothing resembling an
actual balance sheet. The real financial statements were **completely absent** from table-aware
extraction, not just poorly headed.

**Fix** (`rag/ingest.py`: `_detect_ruled_regions()` + `_extract_ruled_table()`): when
`find_tables()` returns nothing for a page, cluster its horizontal lines by x-span — so
side-by-side statements are kept as separate regions rather than merged — and require ≥4 lines
sharing the same span (`_RULED_MIN_LINES`, `_RULED_MIN_WIDTH_FRAC=0.25`). For each qualifying
region, crop the band between each consecutive pair of lines and call plain
`extract_text(y_tolerance=_ANCHOR_Y_TOLERANCE)` on it — sidestepping cell/column detection
entirely, since that's exactly what fails on these pages. `y_tolerance=1` matters here for the
same character-interleaving reason as the anchor band above: without it, ruled regions with an
embedded sub-column (an exhibit index's description next to its incorporated-by-reference note)
produced `"JfiPleMdo Mrgaarcnh C 1h7a, s2e0 2&1 C).o."` for "Filed March 17, 2021 & Co.". The first
band (date/units line, no figures) becomes the header naturally — `_header_boundary()` and
`_split_table_doc()` need no changes, since they already operate on newline-separated lines
regardless of how those lines were produced.

⚠️ **A known limitation was investigated across three review rounds and deliberately left
unfixed — do not re-attempt without new evidence.** X-clustering alone can't separate two
statements *stacked* on a page (not side by side) that happen to share the same margins; in
principle they'd be read as one region, with the gap between them treated as a spurious row and
the second statement's rows mislabeled under the first one's header. An independent code review
caught this as a real gap. Two fix attempts followed, each independently reviewed, each found to
introduce a *worse, confirmed* bug than the one being fixed:

- **Attempt 1 — flat distance cutoff** (split a cluster wherever the gap between rules exceeded
  200pt): rejected on review because distance alone can't distinguish "wide internal spacing
  within one statement" (JPMorgan's own Assets/Liabilities section break is a legitimate 117pt
  gap) from "the next statement starts here," and a wrong split produces a second region with
  **no header recovery at all** — the same "wrong header on wrong rows" bug in a new trigger.
- **Attempt 2 — gap must contain title-like text** (only split where the gap's own extracted text
  is non-empty and doesn't match `_is_data_line()`, reusing that text as the new region's header):
  passed its own validation (a corpus-wide scan found zero cross-statement merges, and it
  correctly separated a real previously-unnoticed case — JPMorgan page 169, used throughout this
  fix's development as "known good," turned out to already contain two statements silently
  merged: the Consolidated Balance Sheet and a VIE supplementary schedule introduced by `"(a) The
  following table presents information on assets and liabilities related to VIEs..."`). A third
  review round then found it broke on real content anyway: `_is_data_line()` only recognizes
  comma-grouped thousands and parenthesized negatives as data, not percentages or small ratios —
  so JPMorgan page 71's "Financial ratios" subsection (`Return on equity 18 % 18 % 14 %`) reads as
  non-data, triggers a false split, and repurposes three of JPMorgan's actual reported figures as
  a fake header. The same review also found splits silently dropping content when either side
  fell under `_RULED_MIN_LINES` (no fallback, no logging — a regression against *both* prior
  versions, which each kept every line somewhere even if mislabeled), and found the gap-check
  firing on non-statement pages (exhibit indices, legal citations) it was never scoped for,
  producing more numerous, more finely mislabeled bogus table chunks than before the change.

**Reverted.** Given a full corpus scan for cross-statement-merge corruption found **zero
instances** under the original (no-gap-awareness) version, and every attempt at closing the gap
introduced a confirmed correctness bug of comparable or greater severity than the theoretical risk
it targeted, the pragmatic call is to accept the residual risk as documented rather than keep
iterating: "two related statements sharing one slightly-imprecise chunk" is a minor precision
cost; mislabeling real figures as a header or silently dropping data are correctness bugs. If this
resurfaces with a *confirmed* real example (not just a plausible one), revisit — but the fix needs
a design that survives independent review without reproducing the same trade, not another point
threshold.

**Measured impact (re-ingested 2026-07-16, final version after the revert):** table chunks
JPMorgan 524 → 629 (+105), Goldman Sachs 117 → 298 (+181) — all newly-recovered real data (balance
sheet, income statement, segment revenue, capital ratios, credit quality stats). Headerless-chunk
rate: JPMorgan 89% → 76%, Goldman 79% → 68% (measured before Issues #8/#9 below were also applied
the same session). **Zero regression** on the other 10 filings: a full page-by-page diff against
the pre-fix baseline across all 12 companies found no unexplained differences — every changed page
matches one of the three Known-Issue-#7/#8/#9 fixes' expected behavior, gated on `find_tables()`
returning empty and verified to trigger 0 times on Apple, Amazon, Meta, ExxonMobil, Walmart,
Netflix, Microsoft, Chevron, J&J, NVIDIA. Known minor imperfection: a few Goldman rows show a
duplicated leading fragment (figures correct, just redundant) — not investigated further.

🚨 **JPMorgan is an eval company.** `data/indexes/JPMorgan Chase.pkl` was regenerated with this
fix (plus #8/#9); every eval run from now on reflects the new corpus. **v1-v5 in the table below
do not** — do not compare a fresh run against that history directly. `v6_ingestion_fixed` is the
first run against the new corpus — see its writeup below for the actual before/after, including
why the aggregate barely moved despite real per-company changes. Goldman Sachs is training-only,
so its re-ingestion doesn't touch the eval harness.

Do not remove the ruled-region fallback, and do not assume `find_tables()` returning `[]` means a
page has no tabular content — see the evidence above. Do not reintroduce gap-based splitting to
recover the stacked-statement precision this revert gave up without re-reading the review history
above first.

**8. `find_tables()` false-positive: narrative/legal prose misclassified as a table — ✅ FIXED**
`find_tables()` sometimes detects paragraph text as a table: Apple page 71 (debt-indenture
covenant language — "If an event of default with respect to debt securities of any series...");
Goldman page 6 (business-segment definitions). These get pipe-delimited and tagged
`content_type="table"` when they're really prose — of course they carry no numeric header, they
aren't tables. Scanned corpus-wide: Apple 42% of its `find_tables()` objects are prose, Goldman
32%, **JPMorgan 66%** (307/462) — the single largest contributor to JPMorgan's headerless-chunk
rate, bigger than Issue #7.

**Fix** (`rag/ingest.py`: `_looks_like_prose()`, gates the `for table_obj in table_objs:` loop):
reject a `find_tables()` result before serializing it as a table when a large fraction of its
cells are long, multi-word text (`_PROSE_FRAC_THRESHOLD=0.15`) — but only when numeric data is
*also* scarce (`_PROSE_MIN_NUMERIC_OVERRIDE=4`). The fraction check alone isn't safe: real tables
can have a few verbose row labels (AOCI-style "net of tax of $X and $Y" footnotes, or a long
title cell) and still be genuine data — the first version of this gate, tested before deploying,
produced 5 dangerous false-positive rejections of real numeric tables (Amazon p42/p63, ExxonMobil
p94, JPMorgan p133/p237) purely from fraction-only scoring. Adding the numeric-density override
(a real table keeps its figures regardless of how wordy the labels are; prose has essentially
none) fixed all 5 while leaving every other company's rejection count essentially unchanged —
re-validated corpus-wide with **zero dangerous rejections remaining**.

⚠️ **Revised after independent code review.** The gate originally ran only on the *merged* group
from `_merge_fragmented_tables()` (Issue #9), not on each raw `find_tables()` object — so a prose
fragment sitting next to a real numeric table (e.g. a footnote directly beneath a statement, same
column alignment, small gap) could have its long-text fraction diluted by the real table's numeric
cells and escape rejection once merged, and the mirror case — a small legitimate table dragged
into rejection by a merged-in prose neighbor — was also possible. **Fix:** `table_objs` is now
filtered with `_looks_like_prose()` per individual object *before* being passed to
`_merge_fragmented_tables()`; the group-level check after merging is kept as a cheap backstop for
the rarer case where several individually-fine objects still read as prose combined.

**9. Row-fragmented tables lose their header after 2-3 rows — ✅ FIXED**
The original diagnosis (Microsoft's page-80 AOCI note): `find_tables()` sometimes detects **each
data row as its own single-row table object** rather than one coherent table (no visible
separators between rows) — 13 separate objects on that one page, mostly 1 row each; Amazon's
lease-cost tables showed the same thing (12 objects). The 60pt anchor band was designed for "one
table, header right above it" — it happens to still reach the true title for the first 2-3 of
these row-objects (rows are ~15-20pt tall, band is 60pt), then the header scrolls out of the
window and every later row-object's "anchor" is just the previous few data rows, misread as a
header.

**Fix** (`rag/ingest.py`: `_merge_fragmented_tables()`): before the per-table loop, cluster
adjacent same-page table objects whose x0/x1 agree (within `_TABLE_MERGE_X_TOL=5pt`) and whose
vertical gap is small (`_TABLE_MERGE_MAX_GAP=20pt` — observed gaps were ~13-15pt within a
fragmented table's own rows vs. 44-73pt between genuinely distinct tables on the same page, a
clean separation). Anchor, serialization, and claimed-bbox exclusion all operate on the merged
group instead of the individual fragment. Verified on Amazon page 55: 12 single-row objects
correctly merged into the 4 real tables they represent (lease cost, weighted-average terms, and
both years' lease liabilities), each with the correct header. Single-table pages are unaffected —
a page with no fragmentation produces one single-element group per table, identical to the
unmerged behavior.

**10. "Empty anchor + numeric first row" — 🚫 RETRACTED, was never a real bug**
Originally diagnosed from Walmart page 55 and Netflix page 46 (both 20-30+ row equity-statement
rollforwards) as: no anchor-band text above the table, first row starts with a figure, so
`_header_boundary()`'s data-line detector fires immediately and the fragment is headerless from
row zero. **This diagnosis was wrong** — built from the chunked pkl output plus the crude
"year token in first 120 chars" proxy metric, not from directly checking the anchor band the way
Issues #7/#8/#9 were verified. Doing that check: the anchor band is **not** empty on either page —
it correctly finds and repeats the full column-header block
(`"(Amounts in millions) Shares Amount Par Value Earnings Loss Equity Interest Equity"` for
Walmart) on every split fragment. The proxy metric flagged these chunks because rollforward
tables label rows by **date** (`"Balances as of February 1, 2023"`), not by year-column, so there
was never a 4-digit year token near the top of the chunk to match — a measurement artifact, not
an ingestion defect. No code change needed. Lesson for next time: verify a diagnosis against the
actual anchor-band/pipeline output before trusting a proxy metric, the way the other three issues
were confirmed.

**11. Two-column page layout garbles prose text into nonsense — JPMorgan and Goldman only, ✅ FIXED (2026-07-17)**
`extract_text_from_pdf()` calls plain `page.extract_text()` / `page.filter(...).extract_text()`
with no column awareness. JPMorgan and Goldman's body text is genuinely two-column; pdfplumber's
default line reconstruction clusters words by y-coordinate only and sorts left-to-right within
that band, so on a two-column page it splices unrelated sentences from the left and right columns
into one incoherent line. Confirmed on JPMorgan page 5 and Goldman page 4 — e.g. *"...we mean the
consolidated subsidiaries of Group Inc. References to 'this Form 10-K' are to our Annual Report
on Form 10-K for the year ended December 31, 2025. All references to 2025, 2024 and 2023 refer to
our years ended, or the dates, as the context requires, December 31, **changes to our segments as
we continued to narrow our** 2025, December 31, 2024 and December 31, 2023..."* — two sentences
from different columns interleaved mid-thought. Checked all other 10 filings with a gutter-based
heuristic (does >85% of lines avoid having any word straddle the page's horizontal midpoint) —
all clean; ExxonMobil's 3 initial heuristic hits were a false positive (wide multi-column data
tables, verified coherent by reading the actual text).

**Why it matters:** not a minor edge case for these two companies — prose is 86% of JPMorgan's
chunks and 98% of Goldman's. Dense retrieval is hit hardest (a spliced sentence embeds as
semantic noise); BM25 is comparatively less affected since it doesn't care about word order, only
term presence.

**Fix** (`rag/ingest.py`: `_find_column_gutter()` + `_extract_prose()`): find the gutter — the
widest word-free vertical band within the middle 30–70% of the page width, requiring ≥10pt width
and ≥15 words on each side — then crop and extract each column separately and concatenate
left-then-right, instead of one `extract_text()` call over the whole page.

**Deliberately gated by a company allowlist (`_TWO_COLUMN_COMPANIES = {"JPMorgan Chase", "Goldman
Sachs"}`), not applied generically.** The same gutter-detection geometry fires on all 12 companies
— not just these two — but for the other 10 it's almost never a second prose column: it's an
exhibit index (Meta page 132, Netflix pages 73–74), a signature block (Walmart page 87), a
benefit-plan table of contents (Walmart page 141), or a wide financial statement `find_tables()`
missed (ExxonMobil, JNJ — right-side numeric fraction 0.76–1.00). Splitting any of those at the
gutter separates a row's label from its own figure or reference — the same corruption class as
Known Issue #5 — rather than recovering two independent columns. JPMorgan's and Goldman's own
exhibit indices and signature pages were checked directly and don't have this shape: each
record (one exhibit, one signature block) sits entirely within one column, as an overflow
continuation of a single list, so splitting is safe there specifically.

**Even within the two allowed companies, a numeric-density guard applies**
(`_COLUMN_MAX_NUMERIC_FRAC = 0.25`): if either resulting column is ≥25% numeric-formatted tokens
(thousands separator, decimal, `$`, `%`, or parenthesized negative — deliberately not counting a
bare integer like a stray year, so ordinary prose isn't penalized for mentioning "2025"), the
split is rejected and plain `extract_text()` is used. This exists because a wide financial table
sitting *beside* a paragraph (rather than one prose column beside another) produces the identical
geometric signal. Confirmed necessary on Goldman page 153 during development: an early version of
the gutter search had a window-containment bug (see below) that picked the wrong candidate gap
there and cut through an actual fair-value table, producing mid-word fragments ("ied in the",
"resents the" — the tails of "carried in the", "represents the"). Fixing that bug resolved page
153 cleanly on its own, but the numeric guard is kept as a second, independent line of defense
for whichever case like it wasn't caught during development.

**Independent code review caught two real bugs before this shipped:** (1) the gutter search
originally required a candidate gap to be *fully contained* in the [30%, 70%] search window
rather than merely overlapping it — for an unevenly-split page this can silently discard the true
gutter in favor of a narrower, spurious gap (e.g. wide inter-word spacing in a justified line)
that happens to fit entirely inside the window; fixed to an overlap test. (2) the crop-based
`extract_text()` calls didn't pass `y_tolerance=1`, inconsistent with every other close-text
extraction in this file (the anchor band, `_extract_ruled_table`) — left at the pdfplumber default
(3) it risks the same character-interleaving bug those fixes exist to prevent, just within a
column instead of across the whole page. Both fixed; see `_extract_prose()`.

**Validated corpus-wide before shipping:** a full page-by-page diff against the pre-fix baseline
found **zero** changed pages on all 10 non-two-column companies (Apple, Amazon, Meta, ExxonMobil,
Walmart, Netflix, Johnson & Johnson, NVIDIA, plus Microsoft/Chevron by the allowlist gate alone,
not independently re-diffed given Known Issue #12's ~26-minute open time) — the allowlist gate has
zero blast radius outside JPMorgan and Goldman. Within those two, 157 of JPMorgan's 593 text/table
documents and 235 of Goldman's 814 changed, matching the expected coverage (86%/98% of chunks are
prose per the original diagnosis).

A specific false-positive candidate raised on review — whether excluding a `find_tables()` region
from the page before searching for a gutter could leave a hole-shaped gap that produces a spurious
split unrelated to genuine columns — was checked directly rather than left theoretical: JPMorgan
page 145 and Goldman page 6 both have ~20 excluded table regions (the highest in the corpus) and
both were inspected in full. Goldman page 6 is clean in both the old and new code. JPMorgan page
145 does show fragmented text ("s ors or", "sure (for", "mining", "posure,", "arty,") — but the
identical fragments, in the identical form, are already present in the **currently-committed**
code before this fix (confirmed by running the pre-fix version directly), so this is a pre-existing,
unrelated defect, not something this fix introduced. See Known Issue #13.

🚨 **JPMorgan is an eval company; Goldman is not.** `data/indexes/JPMorgan Chase.pkl` and
`Goldman Sachs.pkl` were both regenerated with this fix; every eval run from now on reflects the
new JPMorgan corpus. `v7_two_column_fix` is the first run against it — see the eval history
section ("Two-column fix" writeup) for the actual result: answer-facing metrics improved sharply
(answer_relevancy +0.2512 on JPMorgan) confirming the qualitative fix, but context_precision and
context_recall — the retrieval-only metrics — both got *worse* for JPMorgan (−0.1397 / −0.1238),
traced to a genuine chunk-boundary side effect (splitting a page that used to accidentally pack
both a figures table and a narrative summary into one lucky chunk now makes retrieval choose one).
Not judge noise — confirmed against untouched-company controls in the same run. **Partially
resolved by cross-encoder reranking** (`v8_hybrid_rerank`, see "Reranking" writeup in eval history):
JPMorgan's context_precision/recall recover to roughly pre-regression levels. **Fully resolved by
k-widening + prose small-to-big** (`v9_k20_prose_s2b`, see that writeup in eval history):
JPMorgan clears its pre-regression (`v6`) baseline on both context_precision (0.3371 vs 0.2887)
and context_recall (0.6333 vs 0.3059) for the first time since the regression was introduced.
Both remaining follow-ups from this note — extending small-to-big's parent-expansion to split
prose columns, and widening k past 8 — are done and confirmed against real RAGAS, not just a
proxy metric.

**13. `find_tables()` misclassifies bulleted list items as tables on some pages, fragmenting the
surrounding prose — ❌ NOT STARTED, found while validating Issue #11's fix**
Confirmed on JPMorgan page 145 (a "Country risk management" bulleted list spanning two columns):
`find_tables()` returns 17 objects on this page, and several bullet points get individually
claimed and excluded from the prose pass, leaving short trailing/leading word fragments behind
("s ors or", "es which", "sure (for", "mining", "posure,", "arty," — tails and heads of words like
"creditors", "entities", "exposure", "determining", "counterparty" whose surrounding characters
were claimed as table content). This is independent of Known Issue #11 and pre-dates it: the same
fragments appear identically in the pre-Issue-#11 code, just interleaved into one single garbled
line instead of grouped into two more-readable columns. Not confirmed as systemic — Goldman's
closest analog (page 6, also ~20 claimed regions from a bulleted list) shows no fragmentation at
all in either the old or new code, so whatever triggers this on JPMorgan page 145 specifically
(likely some detail of that page's bullet/rule geometry causing `find_tables()` to slice mid-word)
hasn't been isolated. **Not started** — found opportunistically while validating a different fix;
scope and corpus-wide prevalence unknown. If pursued, start by checking whether
`_looks_like_prose()` (Issue #8's gate) should also catch this shape of `find_tables()` output, or
whether the claimed-bbox itself is misaligned to the actual character boundaries on this page.

**12. Microsoft and Chevron PDFs are ~26 minutes slow to open via `pdfplumber` — not a hang, no fix needed**
Isolated to the exact call: `pdfminer.six`'s `PDFParser(f)` is instant, the next line
`PDFDocument(parser)` (trailer/xref-table resolution) is what's slow — confirmed by letting it run
uninterrupted rather than assuming it was stuck: 1560.45s (~26 min) for Microsoft, then the rest
of parsing in under 0.2s more. `pypdfium2` (a different PDF engine, already a dependency via
`pdfplumber`) opens the identical bytes in 0.01s, so the files aren't corrupted — this is
`pdfminer.six` taking a slow/degenerate xref-recovery path on these two files' xref structure
specifically. Both `pdfminer.six`/`pdfplumber` install dates and the PDF files' mtimes predate
this being noticed, so nothing changed — it was always this slow, it just went unnoticed inside
the original `ingest_training_companies.py` run (over an hour elapsed between the PDF being added
and the index being written, plenty of room for a silent 26-minute stall). **Tested and ruled
out:** downgrading `pdfminer.six` alone (an older version opens both files in ~1.1s) — but
`pdfplumber==0.11.9` hard-requires `pdfminer.six==20251230` in its own metadata and crashes on
the older version with `AttributeError: 'LTRect' object has no attribute 'original_path'`, a real
internal-API dependency, not just a cautious pin. **No fix needed or attempted** — budget ~25-30
extra minutes for these two specifically in any full re-ingestion run (background it / use a
generous timeout), same as any other slow job.

**14. `_looks_like_prose()` misses a second prose shape: many short single-cell rows —
✅ FIXED for Goldman Sachs/Chevron, ⚠️ NOT YET FIXED for Apple/ExxonMobil/JPMorgan Chase**
Found 2026-07-19 while spot-checking `finetuning/training_pairs.json` for quality: 41 of 1,173
pairs (3.5%) were generated from passages with zero digits — Goldman Sachs pages 5-8 (business-
segment definitions, the exact example Issue #8's own docstring already cites) and Chevron pages
62/274 (audit-report boilerplate). Both were still tagged `content_type="table"` and fed to the
figure-targeting question generator, which produced exactly the generic questions Issue #8 exists
to prevent — e.g. "What technology platform does the company use to provide institutional
investors with market information?"

**Root cause is distinct from Issue #8's original bug, not a recurrence of it.** Issue #8's gate
(`_looks_like_prose()`) flags a table as prose when a high fraction of its cells are individually
long (`_PROSE_CELL_MIN_LEN=50` chars, `_PROSE_CELL_MIN_WORDS=8` words) and numeric content is
scarce. That assumes the misdetected prose reads as a few long cells — true for the original
motivating examples (Apple's debt-indenture paragraph). It misses a second shape: `find_tables()`
sometimes reads a bulleted business description as one short single-cell row per wrapped *line*
("assignments with respect to mergers", 5 words) rather than one long cell per paragraph. No
individual cell ever crosses the length bar, so the long-text-fraction pre-filter returns 0 and
the function returns "not prose" *before it ever reaches the numeric-density check* — even though
the whole group carries zero digits across dozens of rows. Confirmed directly: Goldman page 6's
groups have `numeric_cells == 0` throughout, but the old function never got that far to check it.

**First fix attempt was wrong and actively harmful — caught by testing, not shipped.** The initial
diagnosis suspected the ruled-region fallback (`_extract_ruled_table`, Issue #7) instead, since it
tags `content_type="table"` without ever calling `_looks_like_prose()`. Patching it to reuse the
same gate broke JPMorgan's Consolidated Balance Sheet (page 169, Issue #7's flagship case) —
because a ruled-table row band joins a label *and* several numeric columns into one long string
before any cell-splitting happens, so a normal, correct data row ("Total interest-bearing deposits
with banks $123,456 $234,567") reads as one long "cell" and gets misclassified as prose. Reverted
immediately after the regression was found; the ruled-table path was never actually implicated in
the observed contamination (Goldman/Chevron's bad chunks all come from the `find_tables()` path).

**Actual fix** (`rag/ingest.py`: `_looks_like_prose()` gained an `after_merge: bool` parameter):
when called on a fully-merged table group (not a single pre-merge `find_tables()` object) with
≥3 cells and zero numeric cells, reject as prose regardless of the cell-length fraction. Scoped to
post-merge only — applying it pre-merge would let a legitimate table's own header/sub-label row
(e.g. "Fixed Income | Equity | Total", zero numeric cells on its own) get wrongly stripped out
before it has a chance to merge with its numeric siblings, the exact Issue #9 failure mode.

A tighter variant was tried and reverted: requiring a numeric cell to carry a financial-formatting
marker (thousands separator, decimal, `$`, `%`, parenthesized negative — mirroring `_is_numeric_word`
in the two-column guard) to rule out a bare year mention counting as "real" data. This fixed one
remaining Goldman Sachs chunk (page 5, whose sole "numeric" cell was a stray `"2025"`) but broke
**both** of Issue #8's own originally-documented protected cases: JPMorgan pages 133 and 237, whose
only numeric cells are a split year header (`"202"`/`"5"`) with no formatting marker at all. Reverted
in favor of the simpler, unmarked version — validated to leave all five of Issue #8's original
dangerous-false-positive cases (Amazon p42/p63, ExxonMobil p94, JPMorgan p133/p237) unchanged.

**Validated and applied to Goldman Sachs and Chevron (both training-only, re-ingested 2026-07-19):**
zero-digit `content_type="table"` chunks went Chevron 2→0, Goldman Sachs 44→5 (the residual 5 are
mostly under `generate_training_pairs.py`'s 200-char minimum and never reach the question generator
anyway; only 2 do). GPL training pairs were regenerated for both from the fixed corpus.

**⚠️→✅ The same pattern was found, corpus-wide, in three companies not re-ingested with this fix
at the time: Apple (1 chunk), ExxonMobil (7), and JPMorgan Chase (32).** This was originally left
as a deliberate human decision, not something to do unilaterally while fixing a training-data
quality issue (re-ingesting an eval company invalidates comparability with prior eval runs — see
Known Issues #7/#11's convention). **That decision was effectively made 2026-07-20, as a side
effect of a different, explicitly-requested action**: all 6 eval companies were re-ingested to
pick up fine-tuned embeddings (see "Fine-tuned embeddings" in the eval history), and this fix is
not company-gated the way the two-column fix (#11) is — it lives in `_looks_like_prose()`'s
unconditional `after_merge` check, so any re-ingestion of any company now applies it. Confirmed
directly: zero-digit `content_type="table"` chunks are now Apple 1→0, ExxonMobil 7→0, JPMorgan
Chase 32→16 (JPMorgan's residual 16 were not investigated — likely a distinct failure shape this
gate doesn't catch, not a sign the fix partially failed). **This means `v6_finetuned_dense`/
`v6_finetuned_hybrid` are not a pure embedding-model isolation against `v9_k20_prose_s2b`** — they
also carry this small ingestion change. Given the total affected chunk count (40 across three
companies with thousands of chunks each) this is not expected to materially change either run's
conclusions, but it is a real, previously-undocumented confound in that comparison and is recorded
as such in the "Fine-tuned embeddings" writeup. No further action needed — the fresh eval run this
issue always required has now happened, incidentally rather than by deliberate separate decision.

## Coding conventions
- Type hints on all function signatures
- Docstrings on public functions: one-line summary + Args + Returns
- No `print()` in library code (`rag/` modules) — use `logging`
- LLM prompts (`SYSTEM_PROMPT`) live in `chain.py`, not scattered inline
- LLM calls go through `chain._call_claude()` or the eval backend functions —
  do not add raw `subprocess.run(["claude", ...])` calls outside these entry points
- `_MAX_CHARS = 500_000` in `generate_qa_pairs.py` — keeps 10-K text under ~125K tokens,
  leaving headroom for the prompt template and response within Claude's 200K context window
- `stdin` for all `claude -p` calls, not shell args — avoids Windows 8K command-line limit

## v2 build sequence (current priority order)
1. ✅ **Eval harness** — RAGAS benchmark, 48 QA pairs, 6 companies, 4 metrics
2. ✅ **Table-aware ingestion** — `find_tables()` + pipe-delimited serialization + semantic header anchor
3. ✅ **Retrieval depth** — k=5 → k=8; fixes balance-sheet two-section misses
4. ✅ **Dual LLM backend** — `CLAUDE_BACKEND=api|cli`; `--backend` flag on eval runner
5. ✅ **Fix table chunking** — detected header block repeated per fragment, one-row overlap,
   de-garbled anchor, anchor band moved out of prose (killed the decoy chunks).
   Necessary but **not sufficient**: it did not restore recall on its own. See Known Issue #0.
6. ✅ **Hybrid retrieval** — BM25 + FAISS fused by weighted RRF. This was **the fix for Known
   Issue #0**: dense retrieval alone cannot surface a numeric table against a natural-language
   question, no matter how well the table is chunked. Top-8 figure coverage 34.7% → 46.2%.
7. ✅ **Small-to-big retrieval** — match and rank on the 800-char fragments (they embed within the
   256-token limit), but return the **full parent table** to the LLM. Fragment metadata carries
   `parent_content`; `retrieve()` expands and deduplicates by parent identity. All four metrics
   improved: answer_relevancy +0.0785, context_precision +0.0298, context_recall +0.0094.
8. ✅ **Fine-tune embeddings** — GPL-style training data generation + MNR fine-tuning of
   `all-MiniLM-L6-v2`. See "Fine-tuning pipeline" section below for the full methodology.
   Was paused 2026-07-16 after a spot-check of training-pair quality surfaced four suspected
   table-extraction bugs (Known Issues #7-10) affecting both the training and eval corpora.
   Three were real and are now **fixed in `rag/ingest.py`** (#7, #8, #9); the fourth (#10)
   turned out not to be a bug on closer inspection.
   **Resumed 2026-07-18 — the re-ingestion/re-eval blocker was already cleared and this note
   just hadn't been updated.** Verified directly against commit timestamps, index file mtimes,
   and eval result `run_date` fields: fixes #7/#8/#9 landed 2026-07-16 at 02:01/13:10/19:32
   (`d42d738`/`3839eda`/`436ba30`), and all 10 non-JPMorgan/Goldman companies' `.pkl` indexes
   are dated 20:29–21:32 that same evening — *after* all three fixes, not before. JPMorgan and
   Goldman were re-ingested even more recently (07-17/07-18) with the two-column fix (#11) on
   top. `eval/results/v6_ingestion_fixed.json` records `run_date: 2026-07-16` — the "fresh eval
   run to confirm no regression" this note demanded already happened, and v7/v8/v9 all build on
   that same corpus without incident. Both prerequisites were satisfied; nothing in the
   fine-tuning pipeline itself (training-pair generation, MNR training) had actually been run
   yet as of 07-18. See the Known Issues section for the fixes and their validation.
   **GPL training-pair generation (`finetuning/generate_training_pairs.py`) complete for all 6
   training companies as of 2026-07-19 (1,602 pairs total):** Microsoft (285), Netflix (325),
   Johnson & Johnson (81), NVIDIA (279), Chevron (122, regenerated after the Known Issue #14
   ingestion fix), Goldman Sachs (510). While spot-checking the output, found and fixed a second
   failure mode in Known Issue #8's prose-detection gate — see Known Issue #14.
   **`train_embeddings.py` run 2026-07-20** (Netflix/Goldman capped 300 before training; see
   `cap_per_company` in that file). All 6 eval companies re-ingested with the resulting model and
   evaluated in both dense and hybrid mode — see the "Fine-tuned embeddings" writeup in the eval
   history above for the full result. **Net: real improvement on the trustworthy context metrics
   in hybrid mode, but not demonstrated to come from the vocabulary-gap mechanism this step was
   built to fix — JPMorgan and ExxonMobil, the two companies the training-company sector-matching
   specifically targeted, barely moved or moved backwards.** `FINETUNED_MODEL_PATH` stays opt-in;
   not promoted to the default pending that gap being understood.
9. **AWS deployment** — S3 for PDFs/indexes, SageMaker Training Job for fine-tuning,
   FastAPI serving layer

## Fine-tuning pipeline (v2 step 8)

### Goal
Close the dense leg's vocabulary gap: `all-MiniLM-L6-v2` scores generic document topicality,
not answer-bearing content. JPMorgan (0.0%) and ExxonMobil (11.4%) are nearly invisible to
dense retrieval. BM25 compensates but cannot match synonyms ("net sales" vs "revenue") or
cover domain-specific terminology ("net interest income", "upstream operations").

### Training vs eval corpus — why they must be separate

Training on the same 6 companies that appear in the eval set creates **passage-level leakage**:
even phrasing training questions differently from eval questions, if the training positive is
the same passage the eval question requires, MNR teaches "this query type → this passage" for
exactly what the eval tests. The improvement is real but not evidence of generalization.

Training and eval use completely different companies. This gives a clean generalization claim:
the model improves on companies it never saw during training.

**Eval companies:** Apple, Amazon, Meta, ExxonMobil, Walmart, JPMorgan Chase

**Training companies** (selected for sector diversity to cover the eval's vocabulary gaps):

| Company | Sector | Target eval gap |
|---|---|---|
| Microsoft | Enterprise tech / cloud | Apple, Amazon, Meta (tech vocab) |
| Netflix | Entertainment / streaming | Breadth — sector absent from eval |
| Goldman Sachs | Investment banking | JPMorgan Chase (financial sector vocab) |
| Chevron | Oil & gas | ExxonMobil (energy sector vocab) |
| Johnson & Johnson | Healthcare / pharma | Breadth — major SEC sector not in eval |
| NVIDIA | Semiconductors | Breadth — distinct capital structure |

### GPL approach (Generative Pseudo Labeling)

Three-step pipeline following Wang et al. 2022:

1. **Generate** — For each table chunk in the training company indexes, call Claude Haiku
   (`claude -p`, `cwd=_CLI_CWD`) to generate 4 specific, figure-targeting questions the
   passage answers. Questions target named line items and fiscal-year figures, not general topics.
   CLI runs from a neutral temp dir — same contamination guard as the eval runner.

2. **Score** — Run every (question, passage) pair through
   `cross-encoder/ms-marco-MiniLM-L-6-v2`. The cross-encoder filters out vague or
   poorly-anchored questions before they corrupt the training signal. Default threshold: 0.3.

3. **Train** — Fine-tune `all-MiniLM-L6-v2` with `MultipleNegativesRankingLoss` (MNR):
   for each (query, positive) pair in a batch, all other positives are in-batch negatives.
   80/20 stratified train/val split by company. 5 epochs, batch size 32, 10% warmup steps.
   Trained with `SentenceTransformerTrainer` (sentence-transformers 3.x API).

### Model selection at runtime

`load_embedding_model()` in `rag/ingest.py` checks `FINETUNED_MODEL_PATH` first:
```bash
# Use fine-tuned model for ingestion and retrieval
FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/ingest_all.py

# Without the env var → falls back to all-MiniLM-L6-v2 (base model, unchanged)
python eval/ingest_all.py
```
Both `ingest.py` and `retriever.py` call `load_embedding_model()`, so one env var swaps both.

**Re-ingestion is mandatory after swapping models.** Vectors produced by the base model and
the fine-tuned model are not comparable — they live in different geometric spaces.

### Eval plan — done, see "Fine-tuned embeddings" in the eval history above

Both runs are complete (2026-07-20). The table below is kept as a record of the original plan;
**the `v4_dense`/`v5_hybrid_s2b` comparison targets it names are stale** — they predate the
k=8→20 and `rerank=True` promotions, so comparing against them would confound the embedding-model
effect with two unrelated retrieval-config changes. The actual comparison used `v9_k20_prose_s2b`
instead, since it's the most recent run that holds every other variable fixed. See the writeup
above for results, per-company breakdown, and why this was not promoted to the default.

| Run | Purpose | Originally planned comparison (stale, see above) |
|---|---|---|
| `v6_finetuned_dense` | Does fine-tuning improve the dense leg alone? | ~~v4_dense (recall 0.3069)~~ → compared to v9 instead |
| `v6_finetuned_hybrid` | Does fine-tuning improve the full pipeline? | ~~v5_hybrid_s2b (recall 0.5201)~~ → compared to v9 instead |

## What NOT to do
- Do not revert LLM calls to raw subprocess without going through `chain._call_claude()` or
  the eval backend abstractions — both app and eval share the same backend-selection logic
- Do not replace FAISS with a managed vector DB until v2 retrieval improvements are validated
  on the eval harness first
- Do not add dependencies not in requirements.txt without checking whether they conflict with
  faiss-cpu or sentence-transformers
- Do not add LLM-based query rewriting to the retrieval pipeline (see Known Issue #2)
- Do not "fix" table retrieval by raising `_TABLE_EMBED_LIMIT` to disable splitting. Tested at
  2500: the unsplit 765-token table drops out of the top-50 entirely because the embedder
  truncates at 256 tokens. Splitting is mandatory.
- Do not expect better chunking to fix table retrieval. It was tried (build step 5) and it is
  not enough — a well-formed, correctly-headed cash flow table still ranks 80th behind prose
  boilerplate. The bottleneck is the embedding model, not the chunk boundaries. See Issue #0.
- Do not drop the BM25 leg or set `mode="dense"` as the default. Dense-only retrieval scores
  0.0% figure coverage on JPMorgan and 11.4% on ExxonMobil. See Issue #0.
- Do not drop the dense leg either, however good BM25 looks on table lookups — BM25 cannot match
  "net sales" to a query saying "revenue" (Issue #4). Hybrid beats *both* legs individually.
- Do not tune the RRF weights on the figure-coverage proxy and then report that proxy. Retune
  only against the eval harness. The 50/50 default sits on a plateau (0.5 → 46.2%, 0.6 → 46.4%).
- Do not add raw scores from BM25 and FAISS together. They are on incomparable scales (unbounded
  term-frequency sums vs L2 distances); fuse the *ranks*, which is what RRF does.
- Do not let the anchor band survive into the prose text. It must be excluded from prose
  extraction, not merely copied onto the table chunk — otherwise each statement yields a decoy
  chunk of pure headings that outranks the table it names. See "The anchor band" above.
- Do not compare any eval run against `v2_tables_v3` across a backend change without checking
  which metrics the backend can actually affect (`context_precision`/`context_recall` cannot)
- Do not assume `find_tables()` returning `[]` means a page has no tabular content — it missed
  JPMorgan's entire Consolidated Balance Sheet this way. See Known Issue #7.
- Fine-tuning step 8's re-ingestion/re-eval blocker is cleared (see the build sequence entry
  above) — all 12 companies' saved indexes reflect Issues #7-9, confirmed against commit
  timestamps and index mtimes, and `v6_ingestion_fixed` (`run_date: 2026-07-16`) is the fresh
  eval run that confirmed no regression. Do not re-litigate this by re-reading the old
  "only JPMorgan/Goldman re-ingested" claim — it was stale documentation, not a live blocker.
- `rerank=True` is the default on `retrieve()` as of 2026-07-18 (was opt-in). Do not revert it to
  `False` on account of `v8_hybrid_rerank`'s faithfulness drop without re-reading the "Reranking"
  writeup first — direct inspection of the worst-hit Amazon/ExxonMobil answers found none of them
  actually worse, and the drop matches two already-understood failure patterns (hedge-vs-complete
  answer scoring, judge noise on an unchanged answer). If a *new* run shows a fresh large
  faithfulness drop, check whether it fits one of those two patterns before treating it as a real
  regression or reflexively reverting the default.
- Do not tune `rerank_pool` past 50 expecting more gain, and do not rerank against the full corpus
  "to be safe." Swept N=1..3,556 on JPMorgan: recall plateaus at N≈50, precision at N≈300, and the
  full corpus scores identically to N≈300 — the cross-encoder's per-chunk score doesn't depend on
  N, so once the pool contains its own global top-8 nothing past that point can change the result.
- `retrieve()`'s `k` default is 20 as of 2026-07-18 (was 8). Do not raise it further without a
  fresh eval run — the k≤20 ceiling was set on latency grounds (measured ~1.7x slower per
  question, JPMorgan-for-JPMorgan, at k=20 vs k=8, from larger per-question context after
  small-to-big expansion), not because 20 was shown to be a technical optimum; an earlier proxy
  sweep found coverage still climbing past 20. Do not revert it to 8 on account of
  `v9_k20_prose_s2b`'s per-company context_precision drops (Apple/Amazon/Meta) without weighing
  the aggregate context_recall gain first — it's roughly 4x the precision cost, and JPMorgan (the
  regression this change targets) improved on both metrics. See "k-widening + prose small-to-big"
  in the eval history.
- Do not tighten `_looks_like_prose()`'s numeric check to require a financial-formatting marker
  (comma, `$`, `%`, decimal, parens) on a cell before counting it as numeric. Tested and reverted:
  it breaks JPMorgan pages 133/237, Known Issue #8's own originally-documented protected cases,
  whose only numeric content is a split year header (`"202"`/`"5"`) with no marker at all. See
  Known Issue #14.
- Known Issue #14's prose-detection fix is now applied to Apple, ExxonMobil, and JPMorgan Chase —
  not by a separate deliberate decision, but as a side effect of re-ingesting all 6 eval companies
  for fine-tuned embeddings on 2026-07-20 (the fix isn't company-gated, so any re-ingestion picks
  it up). Do not re-litigate this as still pending — see Known Issue #14's updated status and the
  "Fine-tuned embeddings" eval-history writeup, which both already account for it.
- Do not treat `v9_k20_prose_s2b` → `v6_finetuned_dense`/`v6_finetuned_hybrid` as a pure
  embedding-model isolation — it also carries Known Issue #14's fix landing on the 3 eval
  companies it previously hadn't reached (40 chunks total, see above). Small enough not to change
  the conclusions drawn from it, but do not cite it as a single-variable comparison without this
  caveat.
- Do not promote `FINETUNED_MODEL_PATH` to be the hardcoded default embedding model on the
  strength of `v6_finetuned_hybrid`'s aggregate context-metric gains alone. The per-company
  breakdown shows the gains concentrated on companies with no training analog (Apple, Walmart,
  Amazon), while JPMorgan and ExxonMobil — the two companies the training-company sector-matching
  was specifically built to help — barely moved or moved backwards. See "Fine-tuned embeddings" in
  the eval history before changing this.
- When a real eval run is interrupted by an infrastructure/billing failure (`BadRequestError`
  credit exhaustion, not a legitimate RAGAS NaN like "no statements generated" or a plain
  `TimeoutError`), do not pay for a full rerun. Identify the exact missing `(pair, metric)` set
  from the saved `per_question` records and re-score only those rows, reusing the already-recorded
  question/answer/contexts/ground_truth — see the coverage-recovery note under "Fine-tuned
  embeddings" for the worked example (9 of 48 pairs, not all 48).
