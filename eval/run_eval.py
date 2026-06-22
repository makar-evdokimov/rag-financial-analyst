"""
run_eval.py — RAGAS evaluation harness for the RAG Financial Analyst.

Loads QA pairs from eval/qa_pairs.json, runs each through the full RAG
pipeline (retrieve + answer), then scores with RAGAS metrics. Results are
written to eval/results/<run_name>.json.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --output v2_tables
"""

import argparse
import json
import logging
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, List, Optional

# Ensure project root is on sys.path when script is invoked directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)


class ClaudeCLI(BaseChatModel):
    """LangChain chat model backed by `claude -p` subprocess calls."""

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        parts = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                parts.append(f"[System]\n{msg.content}")
            else:
                parts.append(str(msg.content))
        prompt = "\n\n".join(parts)
        proc = subprocess.run(
            ["claude", "-p"],
            input=prompt,
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=proc.stdout.strip()))]
        )

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

from rag.chain import answer_question
from rag.ingest import load_embedding_model
from rag.retriever import retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
QA_PAIRS_PATH = EVAL_DIR / "qa_pairs.json"
RESULTS_DIR = EVAL_DIR / "results"

METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
RAGAS_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def load_qa_pairs(path: Path) -> list[dict]:
    """Load QA pairs from JSON.

    Args:
        path: Path to qa_pairs.json.

    Returns:
        List of dicts with keys: id, company, category, question, ground_truth.
    """
    with open(path) as f:
        return json.load(f)


def run_rag_pipeline(pairs: list[dict], model) -> list[dict]:
    """Run each QA pair through retrieve + answer_question.

    Skips pairs whose company index is missing on disk (logs a warning).

    Args:
        pairs: QA pairs from load_qa_pairs().
        model: Loaded SentenceTransformer instance.

    Returns:
        List of result dicts ready for RAGAS, each containing:
        id, company, category, question, answer, contexts, ground_truths.
    """
    rows = []
    for pair in pairs:
        company = pair["company"]
        question = pair["question"]
        logger.info("Running [%s] %s...", pair["id"], question[:70])
        try:
            chunks = retrieve(query=question, company_name=company, model=model, k=5)
            answer = answer_question(query=question, chunks=chunks)
            rows.append({
                "id": pair["id"],
                "company": company,
                "category": pair["category"],
                "question": question,
                "answer": answer,
                "contexts": [doc.page_content for doc in chunks],
                "ground_truths": [pair["ground_truth"]],
            })
        except FileNotFoundError:
            logger.warning("No FAISS index for '%s' — skipping %s", company, pair["id"])
    return rows


def build_ragas_dataset(rows: list[dict]) -> Dataset:
    """Convert result rows into the HuggingFace Dataset format RAGAS expects.

    Args:
        rows: Output of run_rag_pipeline().

    Returns:
        Dataset with columns: question, answer, contexts, ground_truths.
    """
    return Dataset.from_dict({
        "question":     [r["question"] for r in rows],
        "answer":       [r["answer"] for r in rows],
        "contexts":     [r["contexts"] for r in rows],
        "ground_truths":[r["ground_truths"] for r in rows],
    })


def run_eval(output_name: str | None = None) -> None:
    """Run the full eval pipeline and write results to eval/results/.

    Args:
        output_name: Custom name for the output file. Defaults to
                     'v1_baseline_YYYY-MM-DD'.
    """
    pairs = load_qa_pairs(QA_PAIRS_PATH)
    if not pairs:
        logger.error("qa_pairs.json is empty — populate it before running eval.")
        return

    logger.info("Loaded %d QA pairs", len(pairs))

    model = load_embedding_model()
    rows = run_rag_pipeline(pairs, model)

    if not rows:
        logger.error("No results produced — ensure FAISS indexes exist in data/indexes/")
        return

    dataset = build_ragas_dataset(rows)

    judge_llm = LangchainLLMWrapper(ClaudeCLI())

    logger.info("Scoring %d pairs with RAGAS...", len(rows))
    result = evaluate(dataset=dataset, metrics=RAGAS_METRICS, llm=judge_llm)

    scores_df = result.to_pandas()
    aggregate = {m: round(float(scores_df[m].mean()), 4) for m in METRIC_NAMES}

    per_question = [
        {
            "id": rows[i]["id"],
            "company": rows[i]["company"],
            "category": rows[i]["category"],
            **{m: round(float(scores_df.iloc[i][m]), 4) for m in METRIC_NAMES},
        }
        for i in range(len(rows))
    ]

    run_name = output_name or f"v1_baseline_{date.today().isoformat()}"
    output = {
        "run_name": run_name,
        "run_date": date.today().isoformat(),
        "n_pairs": len(rows),
        "metrics": aggregate,
        "per_question": per_question,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{run_name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Results saved to %s", out_path)
    print("\n=== RAGAS Results ===")
    for metric, score in aggregate.items():
        print(f"  {metric:<25} {score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS eval on the financial RAG pipeline.")
    parser.add_argument("--output", help="Custom run name (default: v1_baseline_YYYY-MM-DD)")
    args = parser.parse_args()
    run_eval(output_name=args.output)
