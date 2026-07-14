"""
ingest_training_companies.py — Rebuild FAISS indexes for the 6 fine-tuning training companies.

These companies are entirely separate from the eval set (Apple, Amazon, Meta, ExxonMobil,
Walmart, JPMorgan Chase). Using different companies for training vs eval gives a clean
generalization claim and eliminates passage-level contamination.

Usage:
    python finetuning/ingest_training_companies.py
    python finetuning/ingest_training_companies.py --company Microsoft
    python finetuning/ingest_training_companies.py --reports-dir path/to/reports
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.ingest import ingest_pdf, load_embedding_model

REPORTS_DIR = Path("data/reports")

TRAINING_COMPANY_PDF_MAP: dict[str, str] = {
    "Microsoft": "microsoft_10-k_2025.pdf",
    "Netflix": "netflix_10-k_2025.pdf",
    "Goldman Sachs": "goldman-10-k_2025.pdf",
    "Chevron": "chevron_10-k_2025.pdf",
    "Johnson & Johnson": "jnj_10-k_2025.pdf",
    "NVIDIA": "nvidia_10-k_2025.pdf",
}


def run(companies: list[str], reports_dir: Path) -> None:
    """Ingest training company PDFs into FAISS indexes.

    Args:
        companies: Company names to ingest.
        reports_dir: Directory containing the PDF files.
    """
    print("Loading embedding model...")
    model = load_embedding_model()

    for idx, company in enumerate(companies, start=1):
        pdf_path = reports_dir / TRAINING_COMPANY_PDF_MAP[company]
        if not pdf_path.exists():
            print(f"[{idx}/{len(companies)}] {company} — PDF not found at {pdf_path}, skipping")
            continue
        print(f"\n[{idx}/{len(companies)}] {company}")
        ingest_pdf(str(pdf_path), company, model)

    print("\nAll done. Training indexes written to data/indexes/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest training company 10-K PDFs into FAISS indexes."
    )
    parser.add_argument(
        "--company",
        help="Ingest one company only. Must match a key in TRAINING_COMPANY_PDF_MAP.",
    )
    parser.add_argument("--reports-dir", default="data/reports")
    args = parser.parse_args()

    targets = [args.company] if args.company else list(TRAINING_COMPANY_PDF_MAP.keys())
    run(targets, Path(args.reports_dir))
