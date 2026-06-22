# rag-financial-analyst

## Project overview
Financial RAG system for querying SEC 10-K annual report filings.
Supports single-company Q&A and side-by-side multi-company comparison.

Currently upgrading from **v1** (basic RAG, Streamlit demo) to **v2**:
- ✅ Evaluation harness (RAGAS benchmark, 48 QA pairs across 6 companies)
- Table-aware ingestion (fix pdfplumber table collapse) ← NEXT
- Hybrid retrieval (BM25 + FAISS via EnsembleRetriever)
- Fine-tuned financial embeddings (PyTorch, contrastive loss)
- AWS deployment (S3 for storage, SageMaker for fine-tuning)

## Run commands
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

# Generate QA pairs (skips companies already in qa_pairs.json)
python eval/generate_qa_pairs.py

# Run eval harness
python eval/run_eval.py
```

## Project structure
```
rag-financial-analyst/
├── app.py                  ← Streamlit entry point (upload + query UI)
├── rag/
│   ├── __init__.py
│   ├── ingest.py           ← PDF → chunks → FAISS index (pdfplumber + RecursiveCharacterTextSplitter)
│   ├── retriever.py        ← FAISS similarity search; single + comparison modes
│   └── chain.py            ← Prompt construction + claude -p subprocess call
├── data/
│   ├── reports/            ← PDF files (gitignored)
│   └── indexes/            ← FAISS indexes saved to disk (gitignored)
├── notebooks/
│   └── demo.ipynb          ← Pipeline walkthrough + empirical retrieval findings
├── eval/
│   ├── generate_qa_pairs.py ← generate QA pairs from PDFs via claude -p
│   ├── generate_ground_truth.py ← helper for manual ground truth creation
│   ├── run_eval.py         ← RAGAS metrics runner (faithfulness, relevancy, precision, recall)
│   ├── qa_pairs.json       ← 48 QA pairs, 8 per company × 6 companies
│   └── results/            ← eval run outputs (gitignored)
├── finetuning/             ← (v2) PyTorch embedding fine-tuning scripts
├── requirements.txt
└── README.md
```

## Tech stack
| Layer | Library | Detail |
|---|---|---|
| PDF parsing | pdfplumber | Page-by-page text extraction |
| Chunking | langchain-text-splitters | RecursiveCharacterTextSplitter |
| Embeddings | sentence-transformers | all-MiniLM-L6-v2, 384-dim, runs locally |
| Vector store | faiss-cpu | IndexFlatL2, saved as .faiss + .pkl |
| LLM | claude -p (CLI) | Subprocess call; no API key required in app code |
| UI | streamlit | Single-file app with session state |

## Ingestion pipeline (v1)
```
PDF → pdfplumber (page text) → RecursiveCharacterTextSplitter
→ sentence-transformers encode → FAISS IndexFlatL2 → saved to disk
```
Each chunk carries metadata: company name, page number, source filename.
Index is loaded from disk on retrieval; one index per company.

## Query pipeline (v1)
```
User query → embed with same model → FAISS similarity search (top-k)
→ retrieved chunks + query → prompt → Claude Haiku → grounded answer
```

## ⚠️ Known issues — do NOT re-introduce these patterns

**1. pdfplumber collapses table structure**
`page.extract_text()` flattens income statement / balance sheet tables
into a stream of concatenated headers and numbers. Embeddings of these
chunks are poor; financial figures become unretrievable or misaligned.
Tables must be handled separately (e.g. `extract_tables()` for
structured row serialization, or switch to SEC EDGAR HTM via BeautifulSoup).

**2. LLM query rewriting worsens retrieval for specific financial queries**
Tested and confirmed: rewriting "what was revenue in Q3?" into a more
natural form moves the query vector *away* from relevant chunks.
Do not add LLM-based query rewriting to the retrieval pipeline.
It helps for vague queries but hurts for specific financial ones.

**3. Natural language queries underperform keyword queries at the retrieval step**
"net sales 2025 2024" retrieves better than "what were the net sales
and how do they compare to the previous year?" — the former resembles
document language, the latter is conversational.
However, the full pipeline (retrieve + generate) handles natural language queries
well — the LLM bridges the gap. QA pairs in `eval/qa_pairs.json` are written
in natural language. Only apply this rule if evaluating the retrieval step in isolation.

**4. Semantic mismatch between query language and document terminology**
Apple's 10-K uses "net sales", not "revenue". Generic embeddings treat
these as only weakly related. This is a core motivation for fine-tuning.

## Coding conventions
- Type hints on all function signatures
- Docstrings on public functions: one-line summary + Args + Returns
- No `print()` in library code (`rag/` modules) — use `logging`
- LLM prompts live in `chain.py`, not scattered inline
- All LLM calls use `claude -p` via subprocess (stdin, not args — avoids Windows 8K cmd limit)
- `_MAX_CHARS = 500_000` in `generate_qa_pairs.py` — keeps 10-K text under ~125K tokens,
  leaving headroom for the prompt template and response within Claude's 200K context window

## v2 build sequence (current priority order)
1. ✅ **Eval harness** — RAGAS benchmark, 48 QA pairs across 6 companies
   (Apple, Amazon, Meta, ExxonMobil, Walmart, JPMorgan Chase),
   metrics: faithfulness, answer_relevancy, context_precision, context_recall
2. **Fix table ingestion** — structured table extraction, re-run eval ← NEXT
3. **Hybrid retrieval** — BM25 + FAISS EnsembleRetriever, re-run eval
4. **Fine-tune embeddings** — PyTorch contrastive loss on financial QA pairs,
   compare against all-MiniLM-L6-v2 baseline on eval harness
5. **AWS deployment** — S3 for PDFs/indexes, SageMaker Training Job for
   fine-tuning, FastAPI serving layer

## What NOT to do
- Do not swap away from `claude -p` for LLM calls without discussion — the entire pipeline (app + eval) depends on it
- Do not replace FAISS with a managed vector DB until v2 retrieval
  improvements are validated on the eval harness first
- Do not add dependencies not in requirements.txt without checking
  whether they conflict with faiss-cpu or sentence-transformers
