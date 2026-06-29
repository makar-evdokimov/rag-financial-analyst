# RAG Financial Analyst

A Streamlit application that lets you upload 10-K annual report filings, ask questions in plain English, and get grounded answers with source citations — across multiple companies simultaneously.

Built to demonstrate end-to-end RAG (Retrieval-Augmented Generation) pipeline engineering, from PDF ingestion to production-ready Streamlit UI.

**Status:** v1 is complete and working. v2 is in active development — see [roadmap](#v2-roadmap) below.

![App screenshot](docs/screenshot.png)
<!-- Replace with actual screenshot after first run -->

---

## What it does

- **Chat with 10-K filings** — ask any question about a company's annual report and get a cited, grounded answer
- **Compare companies side by side** — query multiple 10-K indexes simultaneously and get a structured comparative analysis
- **Source transparency** — every answer includes expandable source references showing the exact passage and page number it came from

---

## How it works

The pipeline has two phases:

**Ingestion (once per document)**
```
PDF → pdfplumber → pages → RecursiveCharacterTextSplitter → chunks
→ sentence-transformers (all-MiniLM-L6-v2) → embeddings
→ FAISS IndexFlatL2 → saved to disk (.faiss + .pkl)
```

**Query (every user question)**
```
User question → embed with same model → FAISS similarity search
→ top-k relevant chunks → prompt + context → Claude Haiku → grounded answer
```

Each chunk carries metadata (company, page number, source filename) preserved through the entire pipeline, enabling precise citations in every answer.

---

## Tech stack

| Layer | Library | Purpose |
|---|---|---|
| PDF parsing | `pdfplumber` | Page-by-page text extraction, handles financial tables better than PyPDF2 |
| Chunking | `langchain-text-splitters` | `RecursiveCharacterTextSplitter` — splits on paragraph breaks before character count |
| Embeddings | `sentence-transformers` | `all-MiniLM-L6-v2` — 384-dim vectors, runs locally, no API key needed |
| Vector store | `faiss-cpu` | `IndexFlatL2` — exact nearest-neighbor search |
| LLM | `anthropic` | Claude Haiku — fast, cheap, strong instruction following |
| UI | `streamlit` | Single-file web app with file upload and chat interface |

---

## Project structure

```
rag-financial-analyst/
├── app.py                  ← Streamlit entry point
├── rag/
│   ├── __init__.py
│   ├── ingest.py           ← PDF → chunks → FAISS index
│   ├── retriever.py        ← query → top-k chunks
│   └── chain.py            ← prompt + LLM call → grounded answer
├── eval/                   ← v2: RAGAS evaluation harness
│   ├── qa_pairs.json       ← benchmark QA dataset (63 questions, 6 companies)
│   ├── generate_ground_truth.py  ← retrieves chunks + writes prompts for external LLM
│   ├── run_eval.py         ← runs pipeline + scores with RAGAS metrics
│   └── results/            ← per-run JSON results (gitignored)
├── data/
│   ├── reports/            ← PDF files (gitignored)
│   └── indexes/            ← FAISS indexes (gitignored)
├── notebooks/
│   └── demo.ipynb          ← step-by-step pipeline walkthrough
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/makar-evdokimov/rag-financial-analyst.git
cd rag-financial-analyst
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up your API key
Create a `.env` file in the project root:
```
ANTHROPIC_API_KEY=your-key-here
```
Get your key at [console.anthropic.com](https://console.anthropic.com). The app uses Claude Haiku which costs around $0.23 per 100,000 queries.

### 4. Run the app
```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## Usage

1. **Upload a 10-K PDF** — use the sidebar to upload an annual report and enter the company name. Ingestion takes ~30 seconds per document. You can find 10-K PDFs on company investor relations pages (e.g. [investor.apple.com](https://investor.apple.com)).

2. **Ask a question** — type any question in the main input and click Ask. The app retrieves the most relevant passages and generates a cited answer.

3. **Compare companies** — ingest two or more companies, switch to "Compare companies" mode, and ask a question to get a side-by-side analysis.

4. **Inspect sources** — expand any Source reference below the answer to read the exact passage Claude based its statement on.

---

## Known limitations and future improvements

### 1. Semantic mismatch between query language and document terminology

Example: Querying "total revenue" may fail to retrieve the most relevant passage because Apple's 10-K uses "net sales" — a standard accounting term that general-purpose embedding models treat as only weakly related.

**Potential fixes:**
- Query expansion via LLM before retrieval
- Domain-specific embedding model (e.g. FinBERT)
- Hybrid BM25 + vector search via LangChain `EnsembleRetriever`

### 2. Table parsing degrades embedding quality

Key financial figures live in income statement and balance sheet tables. `pdfplumber`'s default text extraction collapses table structure into a stream of concatenated headers and numbers, producing chunks whose embeddings are less meaningful.

**Potential fixes:**
- Use `pdfplumber`'s `extract_tables()` for structured row serialization
- Parse SEC EDGAR HTM filings with `BeautifulSoup` instead of PDFs

### 3. Mid-sentence chunk boundaries

`RecursiveCharacterTextSplitter` occasionally splits mid-sentence, which looks rough in the source references panel.

**Potential fix:** increase `chunk_overlap` or use a sentence-boundary-aware splitter.

### Impact

Both table parsing and semantic mismatch primarily affect quantitative queries ("what was the revenue?"). Qualitative queries ("what are the main risk factors?", "how does management describe competition?") retrieve well because they target prose sections with preserved text structure.

---

## Experimental findings

**Query specificity matters for retrieval quality.** Testing revealed that retrieval-optimized queries (containing exact years and financial terminology) outperform natural language questions when used as FAISS search queries. The query "net sales 2025 2024" retrieves more relevant chunks than "what were the net sales and how do they compare to the previous year?" — because the former resembles document language while the latter is conversational.

**LLM query rewriting does not always help.** An LLM-based query rewriting step was tested but produced worse results for specific financial queries, as rewriting introduced abstraction that moved the query vector away from relevant chunks. Query rewriting is most valuable for vague queries and counterproductive for specific ones.

---

## Notebook walkthrough

`notebooks/demo.ipynb` contains a step-by-step walkthrough of the full pipeline with real output — PDF extraction, chunking statistics, FAISS index construction, and manual retrieval tests. Useful for understanding the engineering decisions made in each module.

---

## v2 Roadmap

The v1 limitations above are real and measurable. Rather than guess at fixes, v2 starts by building an evaluation harness to get hard numbers, then improves one thing at a time and re-measures.

### Step 1 — Evaluation harness (in progress)
A benchmark of ~63 question-answer pairs across six companies from different industries: **Apple, Amazon, Meta, ExxonMobil, Walmart, JPMorgan Chase**. Questions are designed to stress-test the known weak points — terminology mismatches, multi-page synthesis, figures buried in footnotes, and questions the system should decline to answer.

Scored with [RAGAS](https://github.com/explodinggradients/ragas) metrics:
| Metric | What it measures |
|---|---|
| Faithfulness | Does the answer stay within what the retrieved passages actually say? |
| Answer relevancy | Does the answer address the question? |
| Context precision | Are the retrieved chunks relevant to the question? |
| Context recall | Did retrieval find all the chunks needed to answer? |

### Step 2 — Hybrid retrieval
Add BM25 keyword search alongside the existing vector search, combined via LangChain's `EnsembleRetriever`. BM25 is strong on exact financial terms ("net sales", "proved reserves") that vector search can miss due to vocabulary mismatch.

### Step 3 — Domain-specific embeddings
Fine-tune an embedding model on financial QA pairs using contrastive loss (PyTorch). Goal: teach the model that "revenue" and "net sales" are the same thing in this context — something `all-MiniLM-L6-v2` doesn't know.

### Step 4 — AWS deployment
Move PDF storage to S3, run fine-tuning as a SageMaker Training Job, and add a FastAPI serving layer behind the Streamlit UI.

---

## Author

Makar Evdokimov — [GitHub](https://github.com/makar-evdokimov) · [LinkedIn](https://linkedin.com/in/makar-evdokimov)
