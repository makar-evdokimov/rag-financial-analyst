"""
ingest_all.py — Rebuild FAISS indexes for all eval companies.

Usage:
    python eval/ingest_all.py
    python eval/ingest_all.py --company Apple
    python eval/ingest_all.py --reports-dir path/to/reports
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.ingest import ingest_pdf, load_embedding_model

REPORTS_DIR = Path("data/reports")

COMPANY_PDF_MAP: dict[str, str] = {
    "Apple": "apple_10-k_2025.pdf",
    "Amazon": "amazon_10-k_2025.pdf",
    "Meta": "meta_10-k_2025.pdf",
    "ExxonMobil": "exxonmobil_10-k_2025.pdf",
    "Walmart": "walmart_10-k_2025.pdf",
    "JPMorgan Chase": "jpmorgan_10-k_2025.pdf",
}


def run(companies: list[str], reports_dir: Path) -> None:
    print("Loading embedding model...")
    model = load_embedding_model()

    for idx, company in enumerate(companies, start=1):
        pdf_path = reports_dir / COMPANY_PDF_MAP[company]
        if not pdf_path.exists():
            print(f"[{idx}/{len(companies)}] {company} — PDF not found at {pdf_path}, skipping")
            continue
        print(f"\n[{idx}/{len(companies)}] {company}")
        ingest_pdf(str(pdf_path), company, model)

    print("\nAll done. Indexes written to data/indexes/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest 10-K PDFs into FAISS indexes.")
    parser.add_argument("--company", help="Ingest one company only.")
    parser.add_argument("--reports-dir", default="data/reports")
    args = parser.parse_args()

    targets = [args.company] if args.company else list(COMPANY_PDF_MAP.keys())
    run(targets, Path(args.reports_dir))
