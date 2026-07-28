# RAG Financial Analyst

A retrieval-augmented generation system for querying SEC 10-K annual reports. Ask a question in
plain English about a company's filing — or several at once — and get a cited, grounded answer
sourced from the actual document text and tables.

Built as an end-to-end RAG engineering project: PDF ingestion, hybrid retrieval, reranking,
a RAGAS evaluation harness, and a fine-tuned embedding model, all measured and iterated against
real metrics rather than tuned by feel.

![App screenshot](docs/screenshot.png)

---

## What it does

- **Chat with a 10-K filing** — ask about revenue, expenses, ratios, segment performance, or risk
  factors and get an answer grounded in the filing, with page-level citations
- **Compare companies side by side** — query two ingested filings at once and get a structured,
  per-company comparison
- **Source transparency** — every answer links back to the exact retrieved passage or table it
  came from

## Architecture

**Ingestion** (once per PDF)

```
PDF
 └─ pdfplumber: structured tables via find_tables(), with a fallback pass for
    tables ruled only by horizontal lines (which find_tables() misses)
 └─ prose extracted from the remaining page area, with column-aware splitting
    for two-column filings
 └─ chunking: tables split at row boundaries with headers repeated per chunk;
    prose split with a recursive character splitter
 └─ sentence-transformers embeddings → FAISS index (one per company)
```

**Query** (per question)

```
question
 ├─ dense leg:   embed → FAISS similarity search
 └─ lexical leg: BM25 over the same chunks
 → fused by weighted Reciprocal Rank Fusion
 → cross-encoder reranks the fused candidates
 → top-ranked fragments are expanded back to their full parent table or
   prose section ("small-to-big" retrieval), so the model sees complete
   context instead of an isolated slice
 → passages + question → Claude → grounded, cited answer
```

Retrieval is hybrid by design: dense embeddings alone struggle to rank a well-formed financial
table above generic prose (they score topicality, not answer relevance), and BM25 alone misses
synonyms a 10-K won't use verbatim ("net sales" vs. "revenue"). Combining both, then reranking
and reconstructing full tables from matched fragments, took retrieval accuracy on this project's
benchmark from ~30% to ~70% (see [Evaluation](#evaluation) below).

## Tech stack

| Layer | Library | Notes |
|---|---|---|
| PDF parsing | `pdfplumber` | Table-aware extraction, plus a ruled-line fallback and two-column layout handling |
| Chunking | `langchain-text-splitters` | Row-aware for tables, recursive character splitting for prose |
| Embeddings | `sentence-transformers` | `all-MiniLM-L6-v2` base model, with an optional GPL/MNR fine-tuned variant (see [Fine-tuning](#fine-tuned-embeddings)) |
| Lexical retrieval | `rank-bm25` | Pure-Python BM25Okapi, fused with dense scores via RRF |
| Reranking | `sentence-transformers` (cross-encoder) | `ms-marco-MiniLM-L-6-v2` over the fused candidate pool |
| Vector store | `faiss-cpu` | `IndexFlatL2`, one index per company |
| LLM | `anthropic` | Claude Haiku for answers; Claude Sonnet as an independent RAGAS judge |
| Evaluation | `ragas` | Faithfulness, answer relevancy, context precision, context recall |
| UI | `streamlit` | Single-file app with upload, single-company, and comparison modes |

## Evaluation

Retrieval and generation quality are tracked with [RAGAS](https://github.com/explodinggradients/ragas)
against a 48-question benchmark spanning six companies (Apple, Amazon, Meta, ExxonMobil, Walmart,
JPMorgan Chase) across income statement, balance sheet, cash flow, segment performance, expense,
and ratio questions.

| Metric | What it measures |
|---|---|
| Faithfulness | Are the claims in the answer supported by the retrieved passages? |
| Answer relevancy | Does the answer actually address the question asked? |
| Context precision | Are the relevant chunks ranked near the top of what's retrieved? |
| Context recall | What fraction of the ground-truth information was retrieved at all? |

`context_precision`/`context_recall` are computed from the question, retrieved contexts, and
ground truth alone — the generated answer is never an input — so they're the most reliable signal
for retrieval quality specifically, independent of anything the LLM does with what it's given.

| Configuration | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| v1 — dense retrieval only, k=5 | 0.804 | 0.408 | 0.299 | 0.295 |
| Current default — hybrid + rerank + k=20 + small-to-big | 0.896 | 0.840 | 0.398 | 0.697 |
| + fine-tuned embeddings (hybrid) | 0.887 | 0.819 | **0.430** | **0.741** |

Each step in that progression — hybrid retrieval, table/chunk-boundary fixes, reranking, wider
top-k, small-to-big context expansion, fine-tuned embeddings — was measured independently against
this benchmark before being adopted, including cases where a change helped on one metric while
regressing another for identifiable reasons (e.g. reranking recovered retrieval accuracy that a
chunking fix had temporarily cost). The full experimental history is in
[`docs/engineering_notes.md`](docs/engineering_notes.md).

### Fine-tuned embeddings

`finetuning/` contains a Generative Pseudo-Labeling (GPL) pipeline: Claude generates
figure-targeting questions for table passages from six companies held out of the eval set
(chosen for sector overlap with the eval companies' weakest spots — Goldman Sachs for JPMorgan,
Chevron for ExxonMobil, etc.), a cross-encoder filters low-quality pairs, and the base embedding
model is fine-tuned with `MultipleNegativesRankingLoss`. Training and eval companies are kept
strictly separate to avoid passage-level leakage.

The fine-tuned model improves both context metrics in hybrid mode over the base model. It's
available via the `FINETUNED_MODEL_PATH` environment variable and is opt-in rather than the
default — the per-company gains don't cleanly track the specific vocabulary gaps it targeted,
which is worth understanding before relying on it (see the engineering notes).

## Project structure

```
rag-financial-analyst/
├── app.py                        Streamlit entry point
├── rag/
│   ├── ingest.py                 PDF → chunks → FAISS index
│   ├── retriever.py              Hybrid retrieval, reranking, small-to-big expansion
│   └── chain.py                  Prompt construction + LLM call
├── eval/
│   ├── qa_pairs.json             48-question RAGAS benchmark, 6 companies
│   ├── run_eval.py               RAGAS metrics runner
│   └── results/                  Per-run outputs (gitignored)
├── finetuning/
│   ├── generate_training_pairs.py   GPL question generation + cross-encoder filtering
│   └── train_embeddings.py          MultipleNegativesRankingLoss fine-tuning
├── notebooks/demo.ipynb          Annotated walkthrough of the core ingest → retrieve → answer pipeline
├── docs/engineering_notes.md     Detailed build history: what was tried, what the data showed
└── data/reports/                 Source 10-K PDFs
```

## Setup

```bash
git clone https://github.com/makar-evdokimov/rag-financial-analyst.git
cd rag-financial-analyst
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your-key-here
```

Then run the app:

```bash
streamlit run app.py
```

## Usage

1. **Upload a 10-K PDF** in the sidebar and give it a company name. Ingestion takes roughly
   30 seconds per document.
2. **Ask a question** in plain English — e.g. "What was operating cash flow in the most recent
   fiscal year?"
3. **Compare companies** by ingesting two or more filings, switching to comparison mode, and
   asking a question — you'll get a side-by-side answer.
4. **Check sources** — every answer's expandable source panel shows the exact passage and page
   number it's grounded in.

## Running the evaluation harness

```bash
# Re-ingest all six eval companies
python eval/ingest_all.py

# Quick smoke test — one question per company, no RAGAS scoring
python eval/run_eval.py --smoke

# Full benchmark run
python eval/run_eval.py --output my_run

# Isolate one retrieval leg (dense-only or lexical-only) against fixed ingestion
python eval/run_eval.py --output my_run_dense --mode dense
```

## Known limitations

- **Two-column financial filings** (JPMorgan, Goldman Sachs) need dedicated layout handling to
  avoid interleaving text from adjacent columns — implemented, but retrieval on these filings
  still trails the single-column majority of the benchmark.
- **Wider retrieval (k=20) trades some ranking precision for recall.** More of the right
  information reaches the model, but a few marginal chunks ride along with it.
- **Fine-tuned embeddings help in aggregate but not demonstrably for the specific vocabulary gaps
  they were built to close** — see the engineering notes for what the per-company breakdown shows.

## Author

Makar Evdokimov — [GitHub](https://github.com/makar-evdokimov) · [LinkedIn](https://linkedin.com/in/makar-evdokimov)
