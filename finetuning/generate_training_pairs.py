"""
generate_training_pairs.py — GPL-style synthetic training data for embedding fine-tuning.

For each table chunk in the training company indexes, generates 3–5 specific,
figure-targeting questions via Claude, then scores each (question, chunk) pair with a
cross-encoder to filter out vague or poorly-anchored questions before training.

Training companies are entirely separate from the eval set to give a clean generalization
claim. See finetuning/ingest_training_companies.py for the company list and ingestion.

Usage:
    python finetuning/generate_training_pairs.py
    python finetuning/generate_training_pairs.py --company Microsoft
    python finetuning/generate_training_pairs.py --threshold 0.2
    python finetuning/generate_training_pairs.py --index-dir data/indexes
"""

import argparse
import json
import logging
import pickle
import subprocess
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Must run from a neutral cwd — claude -p inherits the working directory and loads that
# project's CLAUDE.md. A question generator reading notes about what retrieval gets wrong
# would produce questions that exploit known failures rather than teach general alignment.
_CLI_CWD = tempfile.mkdtemp(prefix="claude-traindata-")

FINETUNING_DIR = Path(__file__).parent
OUTPUT_PATH = FINETUNING_DIR / "training_pairs.json"

TRAINING_COMPANIES: list[str] = [
    "Microsoft",
    "Netflix",
    "Goldman Sachs",
    "Chevron",
    "Johnson & Johnson",
    "NVIDIA",
]

_MIN_CHUNK_LEN = 200
_DEFAULT_THRESHOLD = 0.3
_N_QUESTIONS = 4
_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_GENERATION_PROMPT = """\
You are building a retrieval training dataset for a financial document search system.

Below is a passage from a 10-K annual report financial table. Generate exactly {n} \
questions that a financial analyst might ask whose answer is found ONLY in this passage.

Rules:
- Each question must target a specific figure, line item, or named metric visible in the passage
- Questions must be answerable from this passage alone, not from general knowledge
- Do NOT ask general topic questions ("What does this table show?" or "Describe the financials")
- Write each question in natural language as an analyst would ask it
- Vary phrasing and targeted figures — do not repeat the same question structure
- Include the fiscal year or period when asking about specific numbers

Return ONLY a valid JSON array of question strings, no other text or markdown fences:
["question 1", "question 2", ...]

Passage:
{passage}
"""


def _load_table_chunks(company: str, index_dir: Path) -> list:
    """Load and filter table chunks from a company's pkl index.

    Args:
        company: Company name matching the FAISS index stem.
        index_dir: Directory containing .pkl files.

    Returns:
        Filtered list of table Documents (content_type=table, length >= _MIN_CHUNK_LEN).

    Raises:
        FileNotFoundError: If the pkl file does not exist.
    """
    pkl_path = index_dir / f"{company}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Index not found for '{company}': {pkl_path}\n"
            "Run: python finetuning/ingest_training_companies.py"
        )
    with open(pkl_path, "rb") as f:
        chunks = pickle.load(f)
    return [
        c for c in chunks
        if c.metadata.get("content_type") == "table" and len(c.page_content) >= _MIN_CHUNK_LEN
    ]


def _deduplicate(chunks: list) -> list:
    """Return unique chunks by page_content hash.

    Args:
        chunks: List of Documents, possibly containing duplicates.

    Returns:
        Deduplicated list preserving first-seen order.
    """
    seen: set[int] = set()
    result = []
    for chunk in chunks:
        h = hash(chunk.page_content)
        if h not in seen:
            seen.add(h)
            result.append(chunk)
    return result


def _generate_questions(passage: str, n: int = _N_QUESTIONS) -> list[str]:
    """Call Claude to generate n figure-targeting questions for a passage.

    Args:
        passage: Table chunk text (header + pipe-delimited rows).
        n: Number of questions to request.

    Returns:
        List of question strings.

    Raises:
        RuntimeError: If the claude subprocess exits non-zero.
        json.JSONDecodeError: If the response is not valid JSON.
    """
    prompt = _GENERATION_PROMPT.format(n=n, passage=passage)
    try:
        result = subprocess.run(
            ["claude", "--model", "claude-haiku-4-5-20251001", "-p"],
            input=prompt,
            capture_output=True,
            encoding="utf-8",
            check=True,
            cwd=_CLI_CWD,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"claude -p failed (exit {e.returncode}):\n{e.stderr}") from e

    raw = result.stdout.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return json.loads(raw)


def generate_for_company(
    company: str,
    index_dir: Path,
    cross_encoder: CrossEncoder,
    threshold: float,
) -> list[dict]:
    """Generate and cross-encoder-score training pairs for one company.

    Args:
        company: Company name matching the FAISS index stem.
        index_dir: Directory containing .pkl files.
        cross_encoder: Loaded CrossEncoder for relevance scoring.
        threshold: Minimum cross-encoder score to keep a pair.

    Returns:
        List of pair dicts: question, passage, company, page, cross_encoder_score.
    """
    chunks = _load_table_chunks(company, index_dir)
    unique_chunks = _deduplicate(chunks)
    logger.info(
        "%s: %d table chunks → %d unique after dedup",
        company, len(chunks), len(unique_chunks),
    )

    pairs: list[dict] = []
    kept = 0
    for i, chunk in enumerate(unique_chunks, start=1):
        logger.info(
            "  [%d/%d] page %s, %d chars",
            i, len(unique_chunks), chunk.metadata.get("page", "?"), len(chunk.page_content),
        )
        try:
            questions = _generate_questions(chunk.page_content)
        except Exception as exc:
            logger.warning("  Skipping chunk (generation failed): %s", exc)
            continue

        if not questions:
            logger.warning("  Skipping chunk (no questions returned)")
            continue

        scores = cross_encoder.predict(
            [(q, chunk.page_content) for q in questions],
            show_progress_bar=False,
        )
        for question, score in zip(questions, scores):
            if float(score) >= threshold:
                pairs.append({
                    "question": question,
                    "passage": chunk.page_content,
                    "company": company,
                    "page": chunk.metadata.get("page"),
                    "cross_encoder_score": round(float(score), 4),
                })
                kept += 1

    logger.info(
        "%s: kept %d / %d pairs (threshold %.2f)",
        company, kept, len(unique_chunks) * _N_QUESTIONS, threshold,
    )
    return pairs


def run(companies: list[str], index_dir: Path, threshold: float) -> None:
    """Generate training pairs for all specified companies and write to training_pairs.json.

    Skips companies already present in training_pairs.json so partial runs can be resumed.

    Args:
        companies: Companies to process (must have indexes in index_dir).
        index_dir: Directory containing .pkl files from ingest_training_companies.py.
        threshold: Minimum cross-encoder relevance score to keep a (question, passage) pair.
    """
    logger.info("Loading cross-encoder: %s", _CROSS_ENCODER_MODEL)
    cross_encoder = CrossEncoder(_CROSS_ENCODER_MODEL)

    existing: list[dict] = []
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            existing = json.load(f)

    existing_companies = {p["company"] for p in existing}
    pending = [c for c in companies if c not in existing_companies]
    skipped = [c for c in companies if c in existing_companies]

    if skipped:
        logger.info("Skipping (already in training_pairs.json): %s", ", ".join(skipped))
    if not pending:
        logger.info("Nothing to do — all companies already processed.")
        return

    logger.info("Processing: %s", ", ".join(pending))

    all_pairs = list(existing)
    failed = []
    for idx, company in enumerate(pending, start=1):
        logger.info("\n[%d/%d] %s", idx, len(pending), company)
        try:
            pairs = generate_for_company(company, index_dir, cross_encoder, threshold)
            all_pairs.extend(pairs)
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(all_pairs, f, indent=2, ensure_ascii=False)
            logger.info("Saved %d total pairs so far → %s", len(all_pairs), OUTPUT_PATH)
        except Exception as exc:
            logger.error("Failed for %s: %s — skipping", company, exc)
            failed.append(company)

    if failed:
        logger.warning("Failed companies (re-run to retry): %s", ", ".join(failed))
    logger.info(
        "\nDone. %d total pairs written to %s\nNext: python finetuning/train_embeddings.py",
        len(all_pairs), OUTPUT_PATH,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate GPL-style training pairs for embedding fine-tuning."
    )
    parser.add_argument(
        "--company",
        help="Process one company only. Must match a key in TRAINING_COMPANIES.",
    )
    parser.add_argument(
        "--index-dir",
        default="data/indexes",
        help="Directory containing .pkl index files (default: data/indexes).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=_DEFAULT_THRESHOLD,
        help="Minimum cross-encoder score to keep a pair (default: 0.3). "
             "Lower if pair count is too small; raise if training loss does not decrease.",
    )
    args = parser.parse_args()

    targets = [args.company] if args.company else list(TRAINING_COMPANIES)
    run(targets, Path(args.index_dir), args.threshold)
