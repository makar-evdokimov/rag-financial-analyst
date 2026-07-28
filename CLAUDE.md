# rag-financial-analyst

## Project overview
Financial RAG system for querying SEC 10-K annual report filings. Supports single-company Q&A
and side-by-side multi-company comparison via a Streamlit UI.

**Status: v2 complete.** Evaluation harness, table-aware ingestion, hybrid retrieval, reranking,
small-to-big context expansion, and fine-tuned embeddings are all built and measured against a
RAGAS benchmark. AWS deployment (S3 + SageMaker + FastAPI) is the only open item.

The full experimental record — what was tried, what the eval numbers showed, and why each
default was chosen — lives in [`docs/engineering_notes.md`](docs/engineering_notes.md). This
file states the current design; that one explains how it got here. When the two ever disagree,
this file is correct and the notes file is history.

## Run commands
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

# Re-ingest all 6 eval companies (run after changing ingest.py)
python eval/ingest_all.py

# Generate QA pairs (skips companies already in qa_pairs.json)
python eval/generate_qa_pairs.py

# Smoke test: one pair per company, no RAGAS scoring (~10s, ~$0.01)
python eval/run_eval.py --smoke
python eval/run_eval.py --smoke --backend cli   # use claude -p instead of API

# Full eval with a custom run name
python eval/run_eval.py --output my_run
python eval/run_eval.py --output my_run --backend cli

# Isolate one retrieval leg (hold ingestion + backend fixed, vary only --mode)
python eval/run_eval.py --output my_run_dense  --mode dense
python eval/run_eval.py --output my_run_hybrid --mode hybrid   # default

# Fine-tuning pipeline
python finetuning/ingest_training_companies.py        # ingest the 6 training-only companies
python finetuning/generate_training_pairs.py          # GPL-style pair generation + cross-encoder filter
python finetuning/train_embeddings.py                 # MNR fine-tuning -> finetuning/models/financial-minilm/
FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/ingest_all.py
FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/run_eval.py --output my_run --mode hybrid
```

## Project structure
```
rag-financial-analyst/
├── app.py                      Streamlit entry point (upload + query UI)
├── rag/
│   ├── ingest.py               PDF -> chunks -> FAISS index
│   ├── retriever.py            Hybrid retrieval (dense + BM25 + RRF), reranking, small-to-big
│   └── chain.py                Prompt construction + LLM call (api or cli backend)
├── data/
│   ├── reports/                PDF files (tracked, so eval reproduces without re-downloading)
│   └── indexes/                FAISS indexes saved to disk (gitignored)
├── notebooks/demo.ipynb        Annotated walkthrough of the core pipeline
├── eval/
│   ├── generate_qa_pairs.py    Generate QA pairs from PDFs via claude -p
│   ├── ingest_all.py           Re-ingest all 6 eval companies in one shot
│   ├── run_eval.py             RAGAS metrics runner (--backend api|cli)
│   ├── qa_pairs.json           48 QA pairs, 8 per company x 6 companies
│   └── results/                Eval run outputs (gitignored)
├── finetuning/
│   ├── ingest_training_companies.py Ingest the 6 training-only companies (separate from eval)
│   ├── generate_training_pairs.py   GPL: Claude generates questions -> cross-encoder filters
│   ├── train_embeddings.py          MNR fine-tuning -> finetuning/models/financial-minilm/
│   └── models/                      Fine-tuned model checkpoint (gitignored)
├── docs/engineering_notes.md   Detailed build history and eval-run-by-eval-run findings
├── requirements.txt
└── README.md
```

## Tech stack
| Layer | Library | Detail |
|---|---|---|
| PDF parsing | pdfplumber | `find_tables()` for structured extraction; a ruled-line fallback for tables it misses; prose from the remaining page area |
| Chunking | langchain-text-splitters | `RecursiveCharacterTextSplitter` for prose; tables split at row boundaries above 800 chars |
| Embeddings | sentence-transformers | `all-MiniLM-L6-v2`, 384-dim, 256-token max, runs locally; optional GPL/MNR fine-tuned variant via `FINETUNED_MODEL_PATH` |
| Vector store | faiss-cpu | `IndexFlatL2`, saved as .faiss + .pkl; one index per company |
| LLM (pipeline) | claude-haiku-4-5-20251001 | Via Anthropic SDK or `claude -p`; selected by `CLAUDE_BACKEND` env var |
| LLM (RAGAS judge) | claude-sonnet-4-6 | Different model than the pipeline, to avoid circular self-evaluation |
| UI | streamlit | Single-file app with session state |

## Ingestion pipeline
```
PDF
→ pdfplumber find_tables(): extract table objects per page
    → for pages where find_tables() returns nothing, a ruled-line fallback clusters
      horizontal rules and extracts each banded region as a table (see engineering notes,
      "ruled-table recovery")
    → _serialize_table(): pipe-delimited rows
    → 60pt anchor band above the bbox, read at y_tolerance=1, prepended as title + column labels,
      then excluded from the prose pass (not merely copied) so it can't outrank its own table
    → a prose-classifier gate rejects find_tables() results that are actually paragraph text
      misdetected as a table (numeric-density check, not fraction-of-text-cells alone)
    → adjacent single-row table fragments on the same page are merged before serialization
    → one Document per table, content_type="table"
→ pdfplumber extract_text() on the page area outside table bboxes and anchor bands
    → for JPMorgan/Goldman Sachs (the two genuinely two-column filings in this corpus), each
      column is extracted separately and kept as its own Document, tagged is_two_column=True,
      to avoid splicing unrelated sentences from adjacent columns into one line
    → one Document per page (or per column), content_type="text"
→ chunk_documents():
    → tables: split at row boundaries when > 800 chars (_split_table_doc), repeating the
      detected header block and overlapping one row per fragment; each fragment carries
      parent_content (the full table text) for small-to-big expansion at query time
    → two-column prose: split the same way, each fragment carrying parent_content = its own
      column's full text
    → ordinary prose: RecursiveCharacterTextSplitter (chunk_size=500, overlap=50)
→ sentence-transformers encode all chunks → FAISS IndexFlatL2 → saved to disk
```

Each chunk carries metadata: `company`, `page` (1-indexed), `source` (filename), `content_type`,
`chunk_index`, and (where applicable) `parent_content`, `is_two_column`.

**Why the anchor band matters:** `find_tables()` draws the bbox below the column-label row, so
for a financial statement the year headers (`2025 2024 2023`) live only in the 60pt band above
it, never in the table object itself. Read at `y_tolerance=1` (not pdfplumber's default 3) —
otherwise a title and an adjacent units note a couple points apart interleave character by
character.

**Why tables are split at 800 chars:** the largest unsplit table in the corpus is 765 tokens;
`all-MiniLM-L6-v2` truncates at 256, so raising the limit to "fix" this drops the table out of
retrieval entirely instead of fixing anything. Splitting is mandatory, not a tuning knob.

## Query pipeline
```
User query
→ dense leg:   embed with all-MiniLM-L6-v2 → FAISS scores over the whole corpus
→ lexical leg: BM25Okapi scores over the same chunk list
→ weighted Reciprocal Rank Fusion of the two rankings (_RRF_K=60, 50/50 weights)
→ cross-encoder (ms-marco-MiniLM-L-6-v2) rescores the top rerank_pool=50 candidates
    (rerank=True is the default; pass rerank=False to disable)
→ top-ranked fragments are expanded to their full parent table or prose column and deduplicated
    by parent identity ("small-to-big" retrieval)
→ top-k (default 20) chunks + query → prompt (SYSTEM_PROMPT in chain.py) → Claude Haiku →
    grounded, cited answer
```

`retrieve()` takes `mode="hybrid" | "dense" | "bm25"` — hybrid is the default and the only mode
this project recommends for actual use; the single-leg modes exist to isolate one retriever for
measurement (`--mode` on the eval runner exposes them). **Do not drop either leg**: dense
retrieval alone scores close to 0% figure-coverage on JPMorgan (it ranks generic prose above a
correctly-formatted table — Known Issue #0 in the engineering notes), and BM25 alone cannot match
a synonym a filing didn't use verbatim ("net sales" vs. "revenue"). Hybrid beats both legs
individually on every measurement taken so far.

BM25 and FAISS scores are fused by **rank** (RRF), never combined as raw scores — they're on
incomparable scales (unbounded term-frequency sums vs. L2 distances). RRF weights are 50/50; a
sweep found the plateau flat enough that retuning against a proxy metric isn't worth doing again
(see engineering notes if this needs revisiting — retune only against the real eval harness).

## LLM backend selection

The answering model and the RAGAS judge are controlled by **separate** flags on `run_eval.py`,
because a shared flag makes it impossible to attribute a metric change to either one:

| Flag | Controls | Metrics it can move |
|---|---|---|
| `--answer-backend api\|cli` | the Haiku that answers each question | `faithfulness`, `answer_relevancy` |
| `--judge-backend api\|cli` | the Sonnet RAGAS judge | all four |
| `--backend api\|cli` | shorthand, sets both | all four (and confounds them) |

`context_precision`/`context_recall` are computed from question + contexts + ground_truth —
**the answer is never an input** — so only the judge backend can move them. This makes them the
most trustworthy signal for retrieval quality specifically; see the engineering notes for why
`faithfulness` in particular should not be read at face value on its own.

`rag/chain.py` auto-detects the backend the same way:
```python
_BACKEND = os.environ.get("CLAUDE_BACKEND",
    "api" if os.environ.get("ANTHROPIC_API_KEY") else "cli")
```

**🚨 Every `claude -p` call runs from a neutral cwd (`_CLI_CWD`), never the repo root.**
`claude -p` inherits the working directory and would otherwise load this project's own CLAUDE.md
— which means an eval judge grading a run could read this file's own metric commentary, and a
pipeline Haiku answering a user's question could be primed by this file's discussion of retrieval
failure modes toward producing exactly that failure. Both the judge and the answerer spawn from
an empty temp dir. **Never remove this.**

## Eval harness
48 QA pairs across 6 companies (Apple, Amazon, Meta, ExxonMobil, Walmart, JPMorgan Chase),
8 questions per company across categories: income_statement, balance_sheet, cash_flow,
segment_performance, expenses, ratios. Scored with [RAGAS](https://github.com/explodinggradients/ragas):

| Metric | What it measures | Answer is an input? |
|---|---|---|
| `faithfulness` | Are the answer's claims supported by the retrieved chunks? | yes |
| `answer_relevancy` | Does the answer address the question asked? | yes |
| `context_precision` | Are relevant chunks ranked near the top of the retrieved list? | no |
| `context_recall` | What fraction of ground-truth information is covered by retrieval? | no |

**Read `context_precision`/`context_recall` as the primary signal.** They can't be moved by the
answering model, only by retrieval and the judge. `faithfulness` specifically has a structural
bias toward hedging (a non-answer has almost no claims to check, so it scores near 1.0 almost by
construction) and has shown reproducibility noise on unchanged answers in this project's own
history — never read a faithfulness drop as "the answer got worse" without reading a few actual
answers first. Full mechanism and worked examples: engineering notes, "Reading faithfulness and
answer_relevancy swings."

**Current defaults, set from real eval runs, not guesses:** `mode="hybrid"`, `rerank=True`
(`rerank_pool=50`), `k=20`. Each was promoted only after a dedicated eval run showed a net
improvement on the context metrics — see engineering notes for the run-by-run history before
changing any of them back.

## Fine-tuning pipeline
Goal: close the dense leg's vocabulary gap (`all-MiniLM-L6-v2` scores generic topicality, not
answer-bearing content — JPMorgan and ExxonMobil are its weakest companies). Three-step GPL
pipeline: Claude generates figure-targeting questions per table chunk → a cross-encoder filters
low-quality (question, passage) pairs → `all-MiniLM-L6-v2` is fine-tuned with
`MultipleNegativesRankingLoss`.

**Training and eval companies are disjoint** (Microsoft, Netflix, Goldman Sachs, Chevron,
Johnson & Johnson, NVIDIA train; Apple, Amazon, Meta, ExxonMobil, Walmart, JPMorgan Chase are
eval-only) — training on eval companies would leak passage-level answers into the embedding and
inflate the eval score without demonstrating real generalization.

`load_embedding_model()` in `rag/ingest.py` (and the same-named function in `retriever.py`)
checks `FINETUNED_MODEL_PATH` first, falling back to base `all-MiniLM-L6-v2`. **Re-ingestion is
mandatory after switching models** — vectors from different models are not comparable. The
fine-tuned model is opt-in, not the default; see engineering notes for the results and why it
wasn't promoted.

## Coding conventions
- Type hints on all function signatures
- Docstrings on public functions: one-line summary + Args + Returns
- No `print()` in library code (`rag/` modules) — use `logging`
- LLM prompts (`SYSTEM_PROMPT`) live in `chain.py`, not scattered inline
- LLM calls go through `chain._call_claude()` or the eval backend functions — do not add raw
  `subprocess.run(["claude", ...])` calls outside these entry points
- `stdin` for all `claude -p` calls, not shell args — avoids Windows' 8K command-line limit

## What NOT to do
- Do not revert LLM calls to raw subprocess without going through `chain._call_claude()` or the
  eval backend abstractions.
- Do not replace FAISS with a managed vector DB, or `EnsembleRetriever` with the hand-rolled RRF
  — the index is raw `faiss` + `pickle`, not a langchain vectorstore, and the retriever's own RRF
  is ~15 lines; there's no gap it would close.
- Do not add LLM-based query rewriting to the retrieval pipeline. Tested: it helps vague queries
  and actively hurts specific financial ones, moving the query vector away from the right chunks.
- Do not drop the BM25 leg or make `mode="dense"` the default — dense-only scores near 0% figure
  coverage on JPMorgan. Do not drop the dense leg either — BM25 can't match synonyms. Hybrid
  beats both legs individually; see the engineering notes for the numbers.
- Do not tune RRF weights or `rerank_pool` against a cheap proxy metric and report the proxy
  number as if it were the eval result. Retune only against the real RAGAS harness.
- Do not add raw BM25 and FAISS scores together — they're on incomparable scales. Fuse ranks.
- Do not let the anchor band survive into the prose text — it must be excluded from prose
  extraction, not merely copied onto the table chunk, or every statement gets a decoy chunk of
  pure headings that outranks the table it names.
- Do not assume `find_tables()` returning `[]` means a page has no tabular content — several
  real financial statements in this corpus are ruled with horizontal lines only, which
  `find_tables()` can't parse without the fallback described above.
- Do not raise `_TABLE_EMBED_LIMIT` to avoid splitting tables — splitting is mandatory (see
  "Ingestion pipeline" above), not a workaround for a bug.
- `rerank=True`, `k=20`, and `mode="hybrid"` are the current defaults, each set from a real eval
  run. If a future run shows a large drop on one of the answer-facing metrics
  (`faithfulness`/`answer_relevancy`) after some other change, check whether it fits a pattern
  already documented in the engineering notes (hedge-vs-complete-answer bias, judge noise on an
  unchanged answer) before treating it as a fresh regression or reverting a default.
- Before citing any number from an old eval run, verify it against that run's own
  `eval/results/<run>.json` `metrics` field — this project has caught transcription errors in its
  own history by doing exactly that. A number in prose is a claim about a JSON file, not a fact
  in its own right.
