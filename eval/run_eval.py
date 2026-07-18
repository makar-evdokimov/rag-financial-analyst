"""
run_eval.py — RAGAS evaluation harness for the RAG Financial Analyst.

Loads QA pairs from eval/qa_pairs.json, runs each through the full RAG
pipeline (retrieve + answer), then scores with RAGAS metrics. Results are
written to eval/results/<run_name>.json.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --output v2_tables
    python eval/run_eval.py --backend cli          # use claude -p subprocess
    python eval/run_eval.py --smoke --backend cli  # smoke test via CLI
"""

import argparse
import json
import logging
import math
import random
import subprocess
import sys
import tempfile
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, List, Optional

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
from rag.retriever import retrieve, RETRIEVAL_MODES, _RERANK_POOL_DEFAULT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
QA_PAIRS_PATH = EVAL_DIR / "qa_pairs.json"
RESULTS_DIR = EVAL_DIR / "results"

METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
RAGAS_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

# Lazy API client — only instantiated when --backend api is requested.
_api_client: Optional[anthropic.Anthropic] = None

# Threading lock for CLI backend — prevents concurrent claude -p spawns from hitting
# Claude Code's per-session concurrency limit during RAGAS multi-threaded scoring.
_cli_lock = threading.Lock()

# `claude -p` inherits the working directory and loads that project's CLAUDE.md into context.
# EVERY `claude -p` call in this file must therefore run from a neutral directory — both the
# RAGAS judge and the Haiku that answers the questions.
#
# The judge, run from the repo root, could recite this project's own Known Issues and eval
# scores, including the value of the metric it was being asked to compute. A judge deciding
# whether a retrieved chunk contains a figure, while holding docs asserting the chunks lack the
# figures, is not scoring the run; it is reading the answer key.
#
# The answerer is worse in one respect. CLAUDE.md says "the retrieved chunks genuinely lack the
# figures" and counts how many answers carry a "not available" disclaimer. A model primed with
# that is being told to produce the very failure the eval is trying to measure — a
# self-fulfilling prophecy in the exact mode under test.
#
# Neither the scoring of a run nor the answers it grades may depend on what the repo says
# about that run.
_CLI_CWD = tempfile.mkdtemp(prefix="claude-cli-eval-")


def _get_api_client() -> anthropic.Anthropic:
    global _api_client
    if _api_client is None:
        _api_client = anthropic.Anthropic()
    return _api_client


# ---------------------------------------------------------------------------
# LangChain judge wrappers (used by RAGAS)
# ---------------------------------------------------------------------------

class ClaudeAPI(BaseChatModel):
    """LangChain chat model backed by the Anthropic SDK (claude-sonnet-4-6 as RAGAS judge)."""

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

        response = _get_api_client().messages.create(**api_kwargs)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=response.content[0].text))]
        )

    @property
    def _llm_type(self) -> str:
        return "claude-api"


# A judge call that raises becomes a NaN score, so a subprocess that merely ran slow silently
# removes a pair from the aggregate. Observed judge calls run 20-45s but tail past 120s under
# load, which is what left v3_hybrid's faithfulness covering only 46/48 pairs. Give the call
# real headroom and retry a failure once, rather than discarding the pair.
# Stays under RAGAS's own RunConfig(timeout=600) for the cli backend.
_JUDGE_TIMEOUT = 300
_JUDGE_ATTEMPTS = 2


class ClaudeCLI(BaseChatModel):
    """LangChain chat model backed by claude -p subprocess (claude-sonnet-4-6 as RAGAS judge).

    Uses a threading lock with a short sleep to prevent concurrent claude -p processes
    from exhausting Claude Code's per-session concurrency budget during RAGAS scoring.
    """

    model_id: str = "claude-sonnet-4-6"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system: Optional[str] = None
        turns: List[tuple[str, str]] = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system = str(msg.content)
            elif isinstance(msg, AIMessage):
                turns.append(("Assistant", str(msg.content)))
            else:
                turns.append(("Human", str(msg.content)))

        # `claude -p` takes one prompt on stdin, so a system message must go to the
        # --system-prompt flag rather than being concatenated into the user turn — otherwise
        # the two backends condition the judge differently on the same input. Likewise, a
        # multi-turn exchange has to be labelled or the turn boundaries vanish.
        #
        # RAGAS 0.1 in fact sends exactly one HumanMessage per call (verified: 12/12 calls,
        # no SystemMessage, no AIMessage — its few-shot examples are inlined as text), so both
        # branches below are latent today and the single-turn path is byte-identical to the
        # API path. They exist so the backends cannot silently diverge if that changes.
        if len(turns) == 1 and turns[0][0] == "Human":
            full_input = turns[0][1]
        else:
            full_input = "\n\n".join(f"{role}: {content}" for role, content in turns)

        cmd = ["claude", "--model", self.model_id]
        if system:
            cmd += ["--system-prompt", system]
        cmd.append("-p")

        last_error: Exception | None = None
        for attempt in range(1, _JUDGE_ATTEMPTS + 1):
            # Sleep before acquiring the lock so other threads aren't blocked during the
            # wait. The lock itself only guards the subprocess launch.
            time.sleep(1.5)
            try:
                with _cli_lock:
                    result = subprocess.run(
                        cmd,
                        input=full_input,
                        capture_output=True,
                        encoding="utf-8",
                        check=True,
                        timeout=_JUDGE_TIMEOUT,
                        cwd=_CLI_CWD,  # keep this project's CLAUDE.md out of the judge's context
                    )
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=result.stdout.strip()))]
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                last_error = exc
                logger.warning(
                    "Judge call failed (attempt %d/%d): %s",
                    attempt, _JUDGE_ATTEMPTS, type(exc).__name__,
                )

        # Out of attempts. Raising yields a NaN, which n_scored will surface as reduced
        # coverage — a visible gap, never a silently shrunken denominator.
        raise RuntimeError(
            f"claude -p judge failed after {_JUDGE_ATTEMPTS} attempts"
        ) from last_error

    @property
    def _llm_type(self) -> str:
        return "claude-cli"


# ---------------------------------------------------------------------------
# Pipeline answer functions
# ---------------------------------------------------------------------------

def _answer_question_api(query: str, chunks: list) -> str:
    """Call claude-haiku via Anthropic SDK to answer a question from retrieved chunks."""
    context = format_context(chunks)
    user_message = (
        f"Here are the relevant passages from the 10-K filing:\n\n{context}\n\n"
        f"Question: {query}\n\nPlease answer based only on the passages above, citing sources."
    )
    response = _get_api_client().messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text.strip()


def _answer_question_cli(query: str, chunks: list) -> str:
    """Call claude-haiku via claude -p subprocess to answer a question from retrieved chunks."""
    context = format_context(chunks)
    user_message = (
        f"Here are the relevant passages from the 10-K filing:\n\n{context}\n\n"
        f"Question: {query}\n\nPlease answer based only on the passages above, citing sources."
    )
    result = subprocess.run(
        ["claude", "--model", "claude-haiku-4-5-20251001",
         "--system-prompt", SYSTEM_PROMPT, "-p"],
        input=user_message,
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=_JUDGE_TIMEOUT,
        cwd=_CLI_CWD,  # the answerer must not read this project's docs either — see _CLI_CWD
    )
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Embeddings wrapper
# ---------------------------------------------------------------------------

class SentenceTransformerEmbeddings(Embeddings):
    """LangChain embeddings wrapper around the project's SentenceTransformer model."""

    def __init__(self, model) -> None:
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text])[0].tolist()


# ---------------------------------------------------------------------------
# Core pipeline helpers
# ---------------------------------------------------------------------------

def load_qa_pairs(path: Path) -> list[dict]:
    """Load QA pairs from JSON.

    Args:
        path: Path to qa_pairs.json.

    Returns:
        List of dicts with keys: id, company, category, question, ground_truth.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_rag_pipeline(
    pairs: list[dict],
    model,
    answer_fn: Callable[[str, list], str],
    mode: str = "hybrid",
    rerank: bool = True,
    rerank_pool: int = _RERANK_POOL_DEFAULT,
    k: int = 20,
) -> list[dict]:
    """Run each QA pair through retrieve + answer_fn.

    Skips pairs whose company index is missing on disk (logs a warning).

    Args:
        pairs: QA pairs from load_qa_pairs().
        model: Loaded SentenceTransformer instance.
        answer_fn: Callable (query, chunks) -> answer string. Pass
                   _answer_question_api or _answer_question_cli.
        mode: Retrieval mode — "hybrid", "dense", or "bm25". Holding the ingestion and
              the backend fixed and varying only this isolates the retriever's effect.
        rerank: Passed through to retrieve() — cross-encoder rerank of the top
                rerank_pool candidates before truncating to k. Default True.
        rerank_pool: Passed through to retrieve(). Ignored if rerank=False.
        k: Number of chunks retrieved per query. Default 20, matching retrieve()'s own
           default (promoted from 8 after `v9_k20_prose_s2b` — see the eval history).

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
            chunks = retrieve(
                query=question, company_name=company, model=model, k=k, mode=mode,
                rerank=rerank, rerank_pool=rerank_pool,
            )
            answer = answer_fn(question, chunks)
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
        except subprocess.CalledProcessError as exc:
            logger.error("claude -p failed for %s (exit %d) — skipping", pair["id"], exc.returncode)
        except subprocess.TimeoutExpired:
            logger.error("claude -p timed out for %s — skipping", pair["id"])
        except anthropic.APIError as exc:
            logger.error("Anthropic API error for %s: %s — skipping", pair["id"], exc)
        except Exception as exc:
            logger.error("Unexpected error for %s: %s — skipping", pair["id"], exc)
    return rows


def _finite(value: Any) -> Optional[float]:
    """Round a RAGAS score to 4dp, mapping NaN to None.

    A RAGAS job that times out or errors yields NaN. json.dump() writes bare NaN,
    which is invalid JSON, so failed scores are recorded as null instead.

    Args:
        value: Raw score from the RAGAS results DataFrame.

    Returns:
        Rounded score, or None if the job failed to produce one.
    """
    score = float(value)
    return None if math.isnan(score) else round(score, 4)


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


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run_smoke_test(backend: str = "api") -> None:
    """Run one pair per company through retrieve + answer, skip RAGAS.

    Args:
        backend: 'api' uses Anthropic SDK; 'cli' uses claude -p subprocess.
    """
    pairs = load_qa_pairs(QA_PAIRS_PATH)
    model = load_embedding_model()

    by_company: dict[str, list[dict]] = {}
    for pair in pairs:
        by_company.setdefault(pair["company"], []).append(pair)
    sample = [random.choice(company_pairs) for company_pairs in by_company.values()]

    answer_fn = _answer_question_api if backend == "api" else _answer_question_cli
    logger.info(
        "Smoke test: running %d pairs (one per company), no RAGAS scoring [backend=%s]",
        len(sample), backend,
    )
    rows = run_rag_pipeline(sample, model, answer_fn=answer_fn)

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


def run_eval(
    output_name: str | None = None,
    answer_backend: str = "api",
    judge_backend: str = "api",
    mode: str = "hybrid",
    rerank: bool = True,
    rerank_pool: int = _RERANK_POOL_DEFAULT,
    k: int = 20,
) -> None:
    """Run the full eval pipeline and write results to eval/results/.

    The answering model and the scoring judge are selected independently. They used to share a
    single --backend flag, which made them impossible to compare: swapping backends swapped the
    Haiku that writes the answers AND the Sonnet that grades them, so any change in
    `faithfulness` or `answer_relevancy` could not be attributed to either. Note that
    `context_precision` and `context_recall` take the answer as no input at all, so only the
    judge can move them.

    Args:
        output_name: Custom name for the output file. Defaults to
                     'v1_baseline_YYYY-MM-DD'.
        answer_backend: 'api' or 'cli' — how the pipeline's Haiku answers are generated.
        judge_backend: 'api' or 'cli' — how the RAGAS Sonnet judge is called.
        mode: Retrieval mode — 'hybrid' (default), 'dense', or 'bm25'.
        rerank: Cross-encoder rerank of the top rerank_pool hybrid candidates before
                truncating to k. Default True.
        rerank_pool: Candidate pool size for reranking. Ignored if rerank=False.
        k: Number of chunks retrieved per query. Default 20, matching retrieve()'s own
           default (promoted from 8 after `v9_k20_prose_s2b` — see the eval history).
    """
    pairs = load_qa_pairs(QA_PAIRS_PATH)
    if not pairs:
        logger.error("qa_pairs.json is empty — populate it before running eval.")
        return

    logger.info(
        "Loaded %d QA pairs [answer=%s, judge=%s, mode=%s, rerank=%s, k=%s]",
        len(pairs), answer_backend, judge_backend, mode, rerank, k,
    )

    model = load_embedding_model()
    answer_fn = _answer_question_api if answer_backend == "api" else _answer_question_cli
    rows = run_rag_pipeline(
        pairs, model, answer_fn=answer_fn, mode=mode, rerank=rerank,
        rerank_pool=rerank_pool, k=k,
    )

    if not rows:
        logger.error("No results produced — ensure FAISS indexes exist in data/indexes/")
        return

    dataset = build_ragas_dataset(rows)

    judge_cls = ClaudeAPI if judge_backend == "api" else ClaudeCLI
    judge_llm = LangchainLLMWrapper(judge_cls())
    judge_embeddings = LangchainEmbeddingsWrapper(SentenceTransformerEmbeddings(model))
    # Scoring concurrency follows the JUDGE, not the answerer — it is the judge that RAGAS
    # calls in parallel. ClaudeCLI serializes every subprocess behind _cli_lock, so extra
    # workers only queue and burn their wall-clock timeout waiting for it. Score single-threaded.
    if judge_backend == "cli":
        run_config = RunConfig(max_workers=1, timeout=600)
    else:
        run_config = RunConfig(max_workers=4, timeout=180)

    logger.info("Scoring %d pairs with RAGAS [judge=%s]...", len(rows), judge_cls.__name__)
    result = evaluate(
        dataset=dataset,
        metrics=RAGAS_METRICS,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )

    scores_df = result.to_pandas()

    # pandas .mean() skips NaN, so a run where judge calls failed would report an average
    # over the surviving subset as if it covered every pair. Record coverage explicitly.
    scored_counts = {m: int(scores_df[m].notna().sum()) for m in METRIC_NAMES}
    aggregate = {
        m: (round(float(scores_df[m].mean()), 4) if scored_counts[m] else None)
        for m in METRIC_NAMES
    }

    for metric, scored in scored_counts.items():
        if scored < len(rows):
            logger.warning(
                "Metric '%s' scored only %d/%d pairs — aggregate covers a subset, "
                "not comparable to fully-scored runs.",
                metric, scored, len(rows),
            )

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
            **{m: _finite(scores_df.iloc[i][m]) for m in METRIC_NAMES},
        }
        for i in range(len(rows))
    ]

    run_name = output_name or f"v1_baseline_{date.today().isoformat()}"
    output = {
        "run_name": run_name,
        "run_date": date.today().isoformat(),
        "n_pairs": len(rows),
        "n_scored": scored_counts,
        "answer_backend": answer_backend,
        "judge_backend": judge_backend,
        "retrieval_mode": mode,
        "rerank": rerank,
        "rerank_pool": rerank_pool if rerank else None,
        "k": k,
        "metrics": aggregate,
        "per_question": per_question,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{run_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, allow_nan=False)

    logger.info("Results saved to %s", out_path)
    print("\n=== RAGAS Results ===")
    for metric, score in aggregate.items():
        scored = scored_counts[metric]
        value = f"{score:.4f}" if score is not None else "  n/a "
        coverage = "" if scored == len(rows) else f"  ({scored}/{len(rows)} pairs scored)"
        print(f"  {metric:<25} {value}{coverage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS eval on the financial RAG pipeline.")
    parser.add_argument("--output", help="Custom run name (default: v1_baseline_YYYY-MM-DD)")
    parser.add_argument(
        "--smoke", action="store_true",
        help="Quick pipeline check: one pair per company, no RAGAS scoring",
    )
    parser.add_argument(
        "--backend", choices=["api", "cli"], default="api",
        help="Shorthand: sets BOTH --answer-backend and --judge-backend. "
             "'api' uses the Anthropic SDK (default), 'cli' uses claude -p subprocess",
    )
    parser.add_argument(
        "--answer-backend", choices=["api", "cli"], default=None,
        help="How the pipeline's Haiku answers are generated. Overrides --backend. "
             "Affects faithfulness and answer_relevancy only — the context metrics do not "
             "take the answer as input",
    )
    parser.add_argument(
        "--judge-backend", choices=["api", "cli"], default=None,
        help="How the RAGAS Sonnet judge is called. Overrides --backend. Affects every metric. "
             "Set this alone to isolate the judge from the answering model",
    )
    parser.add_argument(
        "--mode", choices=list(RETRIEVAL_MODES), default="hybrid",
        help="Retrieval mode: 'hybrid' (default) fuses BM25 + FAISS; 'dense' and 'bm25' "
             "run a single leg, for measuring each separately",
    )
    parser.add_argument(
        "--no-rerank", dest="rerank", action="store_false",
        help="Disable cross-encoder reranking (default: enabled). Reranking rescores the "
             "top --rerank-pool candidates before truncating to k — improves ranking "
             "(context_precision), not coverage (context_recall). See the pool-size sweep "
             "in rag/retriever.py's _RERANK_POOL_DEFAULT comment.",
    )
    parser.set_defaults(rerank=True)
    parser.add_argument(
        "--rerank-pool", type=int, default=_RERANK_POOL_DEFAULT,
        help=f"Candidate pool size for reranking. Default {_RERANK_POOL_DEFAULT} — the knee "
             "of the recall plateau on the JPMorgan sweep; going all the way to the full "
             "corpus scored the same as N~300 for far more cross-encoder calls.",
    )
    parser.add_argument(
        "--k", type=int, default=20,
        help="Number of chunks retrieved per query, passed through to retrieve(). Default "
             "20 (promoted from 8 by v9_k20_prose_s2b — see the eval history).",
    )
    args = parser.parse_args()

    # --backend is the shorthand; the specific flags win when given. Keeping them separable is
    # the whole point: with one flag, an api-vs-cli run swapped the answering Haiku and the
    # grading Sonnet at the same time, so neither could be attributed.
    answer_backend = args.answer_backend or args.backend
    judge_backend = args.judge_backend or args.backend

    if args.smoke:
        run_smoke_test(backend=answer_backend)
    else:
        run_eval(
            output_name=args.output,
            answer_backend=answer_backend,
            judge_backend=judge_backend,
            mode=args.mode,
            rerank=args.rerank,
            rerank_pool=args.rerank_pool,
            k=args.k,
        )
