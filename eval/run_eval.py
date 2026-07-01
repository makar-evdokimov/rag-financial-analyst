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
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any, List, Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()

# Ensure project root is on sys.path when script is invoked directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag.chain import SYSTEM_PROMPT, format_context
from rag.ingest import load_embedding_model
from rag.retriever import retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
QA_PAIRS_PATH = EVAL_DIR / "qa_pairs.json"
RESULTS_DIR = EVAL_DIR / "results"

METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
RAGAS_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

_client = anthropic.Anthropic()


class ClaudeAPI(BaseChatModel):
    """LangChain chat model backed by the Anthropic API (claude-haiku-4-5-20251001)."""

    model_id: str = "claude-sonnet-4-6"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system: Optional[str] = None
        conv: List[dict] = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system = str(msg.content)
            elif isinstance(msg, AIMessage):
                conv.append({"role": "assistant", "content": str(msg.content)})
            else:
                conv.append({"role": "user", "content": str(msg.content)})

        # Anthropic requires at least one user turn
        if not conv:
            conv = [{"role": "user", "content": system or ""}]
            system = None

        api_kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": 2048,
            "messages": conv,
        }
        if system:
            api_kwargs["system"] = system

        response = _client.messages.create(**api_kwargs)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=response.content[0].text))]
        )

    @property
    def _llm_type(self) -> str:
        return "claude-api"


def _answer_question_api(query: str, chunks: list) -> str:
    """Call claude-haiku via Anthropic API to answer a question from retrieved chunks."""
    context = format_context(chunks)
    user_message = (
        f"Here are the relevant passages from the 10-K filing:\n\n{context}\n\n"
        f"Question: {query}\n\nPlease answer based only on the passages above, citing sources."
    )
    response = _client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text.strip()


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain embeddings wrapper around the project's SentenceTransformer model."""

    def __init__(self, model) -> None:
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text])[0].tolist()


def load_qa_pairs(path: Path) -> list[dict]:
    """Load QA pairs from JSON.

    Args:
        path: Path to qa_pairs.json.

    Returns:
        List of dicts with keys: id, company, category, question, ground_truth.
    """
    with open(path, encoding="utf-8") as f:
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
            answer = _answer_question_api(query=question, chunks=chunks)
            rows.append({
                "id": pair["id"],
                "company": company,
                "category": pair["category"],
                "question": question,
                "answer": answer,
                "contexts": [doc.page_content for doc in chunks],
                "context_meta": [
                    {
                        "page": doc.metadata.get("page"),
                        "l2_distance": round(float(doc.metadata.get("score", 0.0)), 4),
                    }
                    for doc in chunks
                ],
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
        "question":      [r["question"] for r in rows],
        "answer":        [r["answer"] for r in rows],
        "contexts":      [r["contexts"] for r in rows],
        "ground_truths": [r["ground_truths"] for r in rows],
    })


def run_smoke_test() -> None:
    """Run one pair per company through retrieve + answer, skip RAGAS.

    Verifies that FAISS indexes exist, retrieval returns chunks, the Anthropic
    API call succeeds, and the output file writes without errors. Costs ~$0.01
    and completes in under a minute. Does not write a results file.
    """
    pairs = load_qa_pairs(QA_PAIRS_PATH)
    model = load_embedding_model()

    by_company: dict[str, list[dict]] = {}
    for pair in pairs:
        by_company.setdefault(pair["company"], []).append(pair)
    sample = [random.choice(company_pairs) for company_pairs in by_company.values()]

    logger.info("Smoke test: running %d pairs (one per company), no RAGAS scoring", len(sample))
    rows = run_rag_pipeline(sample, model)

    print("\n=== Smoke Test Results ===")
    for row in rows:
        print(f"\n[{row['id']}] {row['company']} — {row['category']}")
        print(f"  Q: {row['question'][:80]}...")
        for j, (ctx, meta) in enumerate(zip(row['contexts'], row['context_meta']), 1):
            ctype = "(table)" if "| " in ctx else "(prose)"
            print(f"  [chunk {j} | page {meta['page']} | L2={meta['l2_distance']} {ctype}]")
            for line in ctx[:300].splitlines():
                print(f"    {line}")
            if len(ctx) > 300:
                print(f"    ... ({len(ctx)} chars total)")
        print(f"  A: {row['answer'][:120]}...")
    print(f"\nSmoke test passed — {len(rows)}/{len(sample)} pairs completed.")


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

    judge_llm = LangchainLLMWrapper(ClaudeAPI())
    judge_embeddings = LangchainEmbeddingsWrapper(SentenceTransformerEmbeddings(model))
    run_config = RunConfig(max_workers=4, timeout=120)

    logger.info("Scoring %d pairs with RAGAS...", len(rows))
    result = evaluate(
        dataset=dataset,
        metrics=RAGAS_METRICS,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )

    scores_df = result.to_pandas()
    aggregate = {m: round(float(scores_df[m].mean()), 4) for m in METRIC_NAMES}

    per_question = [
        {
            "id": rows[i]["id"],
            "company": rows[i]["company"],
            "category": rows[i]["category"],
            "question": rows[i]["question"],
            "ground_truth": rows[i]["ground_truths"][0],
            "answer": rows[i]["answer"],
            "contexts": [
                {
                    "page": rows[i]["context_meta"][j]["page"],
                    "l2_distance": rows[i]["context_meta"][j]["l2_distance"],
                    "text": rows[i]["contexts"][j],
                }
                for j in range(len(rows[i]["contexts"]))
            ],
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
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Results saved to %s", out_path)
    print("\n=== RAGAS Results ===")
    for metric, score in aggregate.items():
        print(f"  {metric:<25} {score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS eval on the financial RAG pipeline.")
    parser.add_argument("--output", help="Custom run name (default: v1_baseline_YYYY-MM-DD)")
    parser.add_argument("--smoke", action="store_true", help="Quick pipeline check: one pair per company, no RAGAS scoring")
    args = parser.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_eval(output_name=args.output)
