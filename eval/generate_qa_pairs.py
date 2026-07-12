"""
generate_qa_pairs.py — Generate QA pairs for RAGAS eval from full 10-K PDF text.

For each company, extracts the full document text and asks Claude to generate
question-answer pairs covering key financial categories. Outputs draft entries to
eval/qa_pairs.json for human review before running eval/run_eval.py.

Ground truth is derived from the full PDF — not from FAISS retrieval — so it is
independent of whatever the retrieval pipeline happens to find.

Usage:
    python eval/generate_qa_pairs.py
    python eval/generate_qa_pairs.py --company Apple
    python eval/generate_qa_pairs.py --reports-dir path/to/reports
"""

import argparse
import json
import logging
import subprocess
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.ingest import extract_text_from_pdf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# `claude -p` inherits the working directory and loads that project's CLAUDE.md into context.
# This generator writes the benchmark's ground truth. Run from the repo root, the model deriving
# "the correct answer" would also be holding this project's engineering notes on what its own
# retrieval can and cannot find — the ground truth must come from the PDF and nothing else.
_CLI_CWD = tempfile.mkdtemp(prefix="claude-qagen-")

EVAL_DIR = Path(__file__).parent
QA_PAIRS_PATH = EVAL_DIR / "qa_pairs.json"

# Company name (FAISS index stem) → PDF filename in data/reports/
COMPANY_PDF_MAP: dict[str, str] = {
    "Apple": "apple_10-k_2025.pdf",
    "Amazon": "amazon_10-k_2025.pdf",
    "Meta": "meta_10-k_2025.pdf",
    "ExxonMobil": "exxonmobil_10-k_2025.pdf",
    "Walmart": "walmart_10-k_2025.pdf",
    "JPMorgan Chase": "jpmorgan_10-k_2025.pdf",
}

CATEGORIES = [
    "revenue",
    "expenses",
    "segments",
    "cash_flow",
    "balance_sheet",
    "risks",
    "geographic",
]

# Safety cap: ~125K tokens at 4 chars/token, leaving ~75K headroom for prompt + response.
# Most 10-Ks are well under this; very long filings (Walmart, JPMorgan) will be clipped.
_MAX_CHARS = 500_000

_GENERATION_PROMPT = """\
You are a financial analyst building an evaluation dataset for a RAG system that \
answers questions about 10-K annual reports.

Given the full text of {company}'s 10-K filing below, generate exactly 8 \
question-answer pairs.

Cover these categories (at least one question per category, filling to 8 total):
{categories}

Also include 1 "hard" question that requires locating a specific figure from a \
table or a named line item (e.g. a specific segment's operating income, a balance \
sheet subtotal). Label it with the most relevant category above.

Rules:
- Every question must be answerable from this specific document — no general knowledge.
- Answers must include specific figures and fiscal year references; 2-4 sentences each.
- Write questions in natural language as a financial analyst would ask them.
- Do NOT reference page numbers or section headings in the question text.

Return ONLY a valid JSON array with no other text or markdown fences:
[
  {{"category": "revenue", "question": "...", "ground_truth": "..."}},
  ...
]

10-K text:
{text}\
"""


def _extract_full_text(pdf_path: Path, company: str) -> str:
    docs = extract_text_from_pdf(str(pdf_path), company)
    full_text = "\n\n".join(d.page_content for d in docs)
    if len(full_text) > _MAX_CHARS:
        logger.warning(
            "%s: extracted %d chars, truncating to %d (filing is very long)",
            company, len(full_text), _MAX_CHARS,
        )
        full_text = full_text[:_MAX_CHARS]
    return full_text


def _call_claude(company: str, text: str) -> list[dict]:
    prompt = _GENERATION_PROMPT.format(
        company=company,
        categories="\n".join(f"- {c}" for c in CATEGORIES),
        text=text,
    )
    try:
        result = subprocess.run(
            ["claude", "--model", "claude-sonnet-4-6", "-p"],
            input=prompt,
            capture_output=True,
            encoding="utf-8",
            check=True,
            cwd=_CLI_CWD,  # ground truth must come from the PDF, never from this repo's docs
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"claude -p failed (exit {e.returncode}):\n{e.stderr}"
        ) from e
    raw = result.stdout.strip()

    # Strip markdown code fences if the model wraps the JSON anyway
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    return json.loads(raw)


def generate_for_company(
    company: str,
    reports_dir: Path,
) -> list[dict]:
    """Extract full PDF text and generate QA pairs for one company.

    Args:
        company: Company name matching the FAISS index stem (e.g. "JPMorgan Chase").
        reports_dir: Directory containing the PDF files.

    Returns:
        List of QA pair dicts with keys: id, company, category, question, ground_truth.

    Raises:
        ValueError: If company is not in COMPANY_PDF_MAP.
        FileNotFoundError: If the PDF file is missing.
    """
    filename = COMPANY_PDF_MAP.get(company)
    if not filename:
        raise ValueError(
            f"No PDF mapping for '{company}'. "
            f"Valid companies: {list(COMPANY_PDF_MAP.keys())}"
        )

    pdf_path = reports_dir / filename
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"  Reading {filename}...")
    text = _extract_full_text(pdf_path, company)
    print(f"  Extracted {len(text):,} chars")

    print(f"  Generating QA pairs with Claude...")
    raw_pairs = _call_claude(company, text)

    prefix = company.lower().replace(" ", "_")
    pairs = []
    for i, pair in enumerate(raw_pairs, start=1):
        pairs.append({
            "id": f"{prefix}_{i:03d}",
            "company": company,
            "category": pair["category"],
            "question": pair["question"],
            "ground_truth": pair["ground_truth"],
        })

    print(f"  Generated {len(pairs)} pairs")
    return pairs


def run(companies: list[str], reports_dir: Path) -> None:
    """Generate QA pairs for all specified companies and write to qa_pairs.json.

    Skips companies that already have entries in qa_pairs.json so that
    manually-reviewed entries are never overwritten.

    Args:
        companies: Ordered list of company names to process.
        reports_dir: Directory containing the 10-K PDF files.
    """
    existing: list[dict] = []
    if QA_PAIRS_PATH.exists():
        with open(QA_PAIRS_PATH, encoding="utf-8") as f:
            existing = json.load(f)

    existing_companies = {p["company"] for p in existing}
    pending = [c for c in companies if c not in existing_companies]
    skipped = [c for c in companies if c in existing_companies]

    if skipped:
        print(f"Skipping (already in qa_pairs.json): {', '.join(skipped)}")

    if not pending:
        print("Nothing to do — all companies already have entries.")
        return

    print(f"Processing {len(pending)} {'company' if len(pending) == 1 else 'companies'}: {', '.join(pending)}\n")

    all_pairs = list(existing)
    failed = []
    for idx, company in enumerate(pending, start=1):
        print(f"[{idx}/{len(pending)}] {company}")
        try:
            pairs = generate_for_company(company, reports_dir)
            all_pairs.extend(pairs)
            # Write after each company so partial progress survives a later failure.
            with open(QA_PAIRS_PATH, "w", encoding="utf-8") as f:
                json.dump(all_pairs, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(all_pairs)} total pairs to {QA_PAIRS_PATH}")
        except Exception as exc:
            logger.error("Failed to generate pairs for %s: %s — skipping", company, exc)
            failed.append(company)
        print()

    if failed:
        print(f"Warning: failed companies (re-run to retry): {', '.join(failed)}")
    print("Next: verify each ground_truth against the actual 10-K, then run:")
    print("  python eval/run_eval.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate QA pairs from full 10-K PDF text via claude -p."
    )
    parser.add_argument(
        "--company",
        help="Generate for one company only. Must match a key in COMPANY_PDF_MAP.",
    )
    parser.add_argument(
        "--reports-dir",
        default="data/reports",
        help="Directory containing PDF files (default: data/reports)",
    )
    args = parser.parse_args()

    target_companies = [args.company] if args.company else list(COMPANY_PDF_MAP.keys())
    run(target_companies, Path(args.reports_dir))
