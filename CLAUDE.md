# rag-financial-analyst

## Project overview
Financial RAG system for querying SEC 10-K annual report filings.
Supports single-company Q&A and side-by-side multi-company comparison.

Currently upgrading from **v1** (basic RAG, Streamlit demo) to **v2**:
- ✅ Evaluation harness (RAGAS benchmark, 48 QA pairs across 6 companies)
- ✅ Table-aware ingestion (pdfplumber `find_tables()` + pipe-delimited serialization)
- ✅ Retrieval depth increase (k=5 → k=8; fixes balance-sheet two-section misses)
- ✅ Dual LLM backend (Anthropic SDK `api` or `claude -p` subprocess `cli`)
- Hybrid retrieval (BM25 + FAISS via EnsembleRetriever) ← NEXT
- Fine-tuned financial embeddings (PyTorch, contrastive loss)
- AWS deployment (S3 for storage, SageMaker for fine-tuning)

## Run commands
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

# Re-ingest all 6 companies (run after changing ingest.py)
python eval/ingest_all.py

# Generate QA pairs (skips companies already in qa_pairs.json)
python eval/generate_qa_pairs.py

# Smoke test: one pair per company, no RAGAS scoring (~10s, ~$0.01)
python eval/run_eval.py --smoke
python eval/run_eval.py --smoke --backend cli   # use claude -p instead of API

# Full eval with custom run name
python eval/run_eval.py --output v2_k8
python eval/run_eval.py --output v2_k8 --backend cli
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
├── finetuning/                 ← (v2) PyTorch embedding fine-tuning scripts
├── requirements.txt
└── README.md
```

## Tech stack
| Layer | Library | Detail |
|---|---|---|
| PDF parsing | pdfplumber | `find_tables()` for structured extraction; prose from non-table areas |
| Chunking | langchain-text-splitters | RecursiveCharacterTextSplitter for prose; tables passed through unsplit |
| Embeddings | sentence-transformers | all-MiniLM-L6-v2, 384-dim, 256-token max, runs locally |
| Vector store | faiss-cpu | IndexFlatL2, saved as .faiss + .pkl; one index per company |
| LLM (pipeline) | claude-haiku-4-5-20251001 | Via Anthropic SDK or claude -p; selected by CLAUDE_BACKEND env var |
| LLM (RAGAS judge) | claude-sonnet-4-6 | Different model than pipeline to avoid circular self-evaluation |
| UI | streamlit | Single-file app with session state |

## Ingestion pipeline (v2)
```
PDF
→ pdfplumber find_tables(): extract table objects per page
    → _serialize_table(): pipe-delimited rows (header text prepended as semantic anchor)
    → one Document per table, content_type="table"
→ pdfplumber extract_text() on non-table page area
    → one Document per page, content_type="text"
→ chunk_documents():
    → tables: passed through as-is (never split — each table is one chunk)
    → prose: RecursiveCharacterTextSplitter (chunk_size=500, overlap=50)
→ sentence-transformers encode all chunks → FAISS IndexFlatL2 → saved to disk
```

Each chunk carries metadata: `company`, `page` (1-indexed), `source` (filename), `content_type`, `chunk_index`.

### Table serialization detail
`_serialize_table()` in `ingest.py` converts a pdfplumber table (list of lists) to pipe-delimited rows:
```
Revenue | 394,328 | 391,035 | 383,285
Operating income | 123,216 | 119,437 | 114,301
```
The 60pt text band directly above the table bounding box is prepended as a title line — this
"semantic anchor" keeps the table title co-located with its figures in the embedding, so a query
for "net sales by segment" retrieves the right table rather than nearby prose.

### Why tables are never split
all-MiniLM-L6-v2 has max_seq_length=256 tokens ≈ ~1,000 chars. The largest table chunk in the
corpus is 1,989 chars. Splitting at 2,000 chars would never trigger anyway, and splitting
mid-table would break row/column alignment. Tables are always stored as a single chunk.

**Latent issue**: table rows beyond ~1,000 chars are silently truncated during embedding — only
the top portion of large tables influences the retrieval vector. Addressed in v2 step 4
(fine-tuned model with longer context).

## Query pipeline (v2)
```
User query
→ embed with all-MiniLM-L6-v2
→ FAISS similarity search (k=8)
→ top-8 chunks + query → prompt (SYSTEM_PROMPT in chain.py) → Claude Haiku → grounded answer
```

**Why k=8:** 10-K balance sheets are often detected by pdfplumber as two separate table objects
(assets section + liabilities/equity section). With k=5, the equity section chunk typically ranks
6–8 after the income statement, equity statement, and assets chunks. k=8 ensures both sections
are present in the context window.

## LLM backend selection
Both `rag/chain.py` (app inference) and `eval/run_eval.py` (eval harness) support two backends:

| Backend | How selected | When to use |
|---|---|---|
| `api` | `CLAUDE_BACKEND=api` env var, or `ANTHROPIC_API_KEY` present | Production, eval runs — faster, deterministic rate limiting |
| `cli` | `CLAUDE_BACKEND=cli` env var, or no API key set | Local dev without billing, testing the subprocess path |

**`rag/chain.py` auto-detection** (used by `app.py`):
```python
# CLAUDE_BACKEND env var takes priority; fallback to key presence
_BACKEND = os.environ.get("CLAUDE_BACKEND",
    "api" if os.environ.get("ANTHROPIC_API_KEY") else "cli")
```

**`eval/run_eval.py` CLI flag:**
```bash
python eval/run_eval.py --backend api   # default
python eval/run_eval.py --backend cli   # uses claude -p for pipeline answers + RAGAS judge
```

**CLI rate limiting**: `ClaudeCLI` (the RAGAS judge wrapper) acquires a threading lock and sleeps
1.5s between subprocess calls. RAGAS runs with `max_workers=4`; without the lock, concurrent
`claude -p` processes exhaust Claude Code's per-session concurrency budget.

**RAGAS judge is always Sonnet 4.6, not Haiku** — using the same model that generates answers as
the judge would inflate faithfulness scores. Sonnet evaluates Haiku's output.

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

### Eval result history
| Run | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Notes |
|---|---|---|---|---|---|
| v1_baseline | 0.8354 | 0.8481 | 0.6352 | 0.6580 | pdfplumber page.extract_text() only |
| v2_tables_with_headers | 0.8750 | 0.7536 | 0.5540 | 0.5934 | header-per-row format confused LLM |
| v2_tables_v3 | 0.8819 | 0.8757 | 0.6603 | 0.6960 | plain pipe rows; beats baseline on all 4 |
| v2_k8 | pending | pending | pending | pending | k=5→8; targets balance-sheet regressions |

## ⚠️ Known issues — do NOT re-introduce these patterns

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
5. **Hybrid retrieval** — BM25 + FAISS EnsembleRetriever, re-run eval ← NEXT
6. **Fine-tune embeddings** — PyTorch contrastive loss on financial QA pairs,
   compare against all-MiniLM-L6-v2 baseline on eval harness
7. **AWS deployment** — S3 for PDFs/indexes, SageMaker Training Job for fine-tuning,
   FastAPI serving layer

## What NOT to do
- Do not revert LLM calls to raw subprocess without going through `chain._call_claude()` or
  the eval backend abstractions — both app and eval share the same backend-selection logic
- Do not replace FAISS with a managed vector DB until v2 retrieval improvements are validated
  on the eval harness first
- Do not add dependencies not in requirements.txt without checking whether they conflict with
  faiss-cpu or sentence-transformers
- Do not add LLM-based query rewriting to the retrieval pipeline (see Known Issue #2)
