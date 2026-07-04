"""
generate_ground_truth.py — Generate prompts for external LLM ground truth creation.

For each entry in qa_pairs.json whose ground_truth is empty, retrieves the
most relevant chunks from the existing FAISS index and writes a ready-to-paste
prompt block to eval/ground_truth_prompts.txt.

Workflow:
    1. Populate eval/qa_pairs.json with questions, leaving ground_truth as "".
    2. python eval/generate_ground_truth.py
    3. Open eval/ground_truth_prompts.txt — one block per question.
    4. Paste each block into ChatGPT or Gemini, copy the answer.
    5. Fill in ground_truth in qa_pairs.json for that id.
    6. Repeat until all entries are filled, then run eval/run_eval.py.

Usage:
    python eval/generate_ground_truth.py
    python eval/generate_ground_truth.py --k 7   # retrieve more chunks per question
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.ingest import load_embedding_model
from rag.retriever import retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
QA_PAIRS_PATH = EVAL_DIR / "qa_pairs.json"
PROMPTS_OUTPUT_PATH = EVAL_DIR / "ground_truth_prompts.txt"

_PROMPT_TEMPLATE = (
    "Based on the following excerpts from {company}'s 10-K annual report, "
    "answer the question below precisely and concisely. Use only the information "
    "in the excerpts. Include specific figures and fiscal year references where present.\n\n"
    "Question: {question}\n\n"
    "{context}"
)


def _format_context(chunks) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        page = chunk.metadata.get("page", "?")
        parts.append(f"[Excerpt {i} | Page {page}]\n{chunk.page_content}")
    return "\n\n".join(parts)


def _load_pending(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        pairs = json.load(f)
    return [p for p in pairs if not str(p.get("ground_truth", "")).strip()]


def generate_prompts(k: int) -> None:
    """Retrieve chunks for each pending QA pair and write prompt blocks to disk.

    Args:
        k: Number of chunks to retrieve per question.
    """
    pending = _load_pending(QA_PAIRS_PATH)
    if not pending:
        logger.info("All entries in qa_pairs.json already have a ground_truth.")
        return

    logger.info("%d pairs are missing ground_truth", len(pending))
    model = load_embedding_model()
    blocks = []

    for pair in pending:
        company = pair["company"]
        question = pair["question"]
        logger.info("Retrieving chunks for [%s]...", pair["id"])

        try:
            chunks = retrieve(query=question, company_name=company, model=model, k=k)
        except FileNotFoundError:
            logger.warning(
                "No FAISS index for '%s' — ingest the PDF first. Skipping %s.",
                company, pair["id"],
            )
            continue

        prompt = _PROMPT_TEMPLATE.format(
            company=company,
            question=question,
            context=_format_context(chunks),
        )

        block = "\n".join([
            "=" * 72,
            f"ID:       {pair['id']}",
            f"Company:  {company}",
            f"Category: {pair['category']}",
            f"Question: {question}",
            "=" * 72,
            "",
            "PASTE INTO CHATGPT / GEMINI:",
            "-" * 40,
            prompt,
            "-" * 40,
            "",
            f">>> Fill in ground_truth for id '{pair['id']}' in qa_pairs.json <<<",
            "",
        ])
        blocks.append(block)

    if not blocks:
        logger.warning("No prompts generated — check that FAISS indexes exist in data/indexes/.")
        return

    PROMPTS_OUTPUT_PATH.write_text("\n".join(blocks), encoding="utf-8")
    logger.info("Wrote %d prompt blocks to %s", len(blocks), PROMPTS_OUTPUT_PATH)
    print(f"\nNext steps:")
    print(f"  1. Open {PROMPTS_OUTPUT_PATH}")
    print(f"  2. Paste each block into ChatGPT or Gemini")
    print(f"  3. Copy the answer into ground_truth in eval/qa_pairs.json")
    print(f"  4. Run: python eval/run_eval.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate external-LLM prompts for ground truth creation."
    )
    parser.add_argument(
        "--k", type=int, default=8,
        help="Chunks to retrieve per question (default: 8)",
    )
    args = parser.parse_args()
    generate_prompts(k=args.k)
