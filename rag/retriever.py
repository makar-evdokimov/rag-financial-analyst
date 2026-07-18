import re
import numpy as np
import faiss
import pickle
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from langchain_core.documents import Document
from rag.ingest import load_index, load_embedding_model

# Module-level cache so indexes are only read from disk once per process.
# Key: (company_name, index_dir) — both matter since the same company can
# live in different directories during testing.
# Value: (faiss.Index, list[Document], BM25Okapi)
_index_cache: dict[tuple[str, str], tuple] = {}

# Cross-encoder reranker, loaded once per process. Same model already vendored for the
# GPL training-pair filter (finetuning/generate_training_pairs.py) — no new dependency.
_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cross_encoder_cache: CrossEncoder | None = None

# Candidate pool size for reranking. Swept N=1..3556 on the JPMorgan eval slice (the
# company the two-column fix regressed on): recall (top-8 figure coverage) plateaus at
# N~50, precision (rank-weighted AP@8) plateaus at N~300, and going all the way to the
# full corpus scores identically to N~300 for far more cross-encoder calls. 50 sits right
# at the recall knee and captures nearly all of the precision gain too — do not raise this
# without re-checking that sweep; it does not buy more on this proxy.
_RERANK_POOL_DEFAULT = 50

RETRIEVAL_MODES = ("dense", "bm25", "hybrid")

# Reciprocal Rank Fusion constant, from Cormack et al. (2009) and the value
# langchain's EnsembleRetriever uses. Fusing *ranks* rather than raw scores is what
# makes combining the two retrievers sound at all: BM25 emits unbounded term-frequency
# sums while FAISS emits L2 distances, and the two are not on a comparable scale.
_RRF_K = 60

# Weight per retriever in hybrid mode. Equal by default — tune on the eval harness,
# never on a single query. The two fail in opposite directions and both are load-bearing:
#   dense misses tables    (Known Issue #0 — pipe-delimited rows lose to prose)
#   BM25 misses synonyms   (Known Issue #4 — "net sales" and "revenue" share no tokens)
_DENSE_WEIGHT = 0.5
_BM25_WEIGHT = 0.5

# Keep the characters financial figures are made of, so "111,482" and "(90,711)"
# survive as single tokens instead of shattering into bare digits.
_TOKEN = re.compile(r"[a-z0-9][a-z0-9,.()%-]*")


def _tokenize(text: str) -> list[str]:
    """Split text into BM25 tokens, preserving financial figure formatting.

    Args:
        text: Raw chunk or query text.

    Returns:
        Lowercased list of tokens.
    """
    return _TOKEN.findall(text.lower())


def _load_cached(company_name: str, index_dir: str) -> tuple:
    """Load a company's FAISS index, chunks, and BM25 index, caching the result.

    The BM25 index is built from the same chunk list the FAISS index was built from,
    so positions in both rankings refer to the same documents.

    Args:
        company_name: Which company's index to load.
        index_dir: Directory where .faiss and .pkl files are stored.

    Returns:
        Tuple of (faiss.Index, list[Document], BM25Okapi).
    """
    cache_key = (company_name, index_dir)
    if cache_key not in _index_cache:
        index, chunks = load_index(company_name, index_dir)
        bm25 = BM25Okapi([_tokenize(c.page_content) for c in chunks])
        _index_cache[cache_key] = (index, chunks, bm25)
    return _index_cache[cache_key]


def _rank_order(scores: np.ndarray) -> np.ndarray:
    """Return document indices ordered best-first by score (descending)."""
    return np.argsort(-scores, kind="stable")


def _load_cross_encoder() -> CrossEncoder:
    """Load and cache the cross-encoder reranker, once per process.

    Returns:
        Shared CrossEncoder instance.
    """
    global _cross_encoder_cache
    if _cross_encoder_cache is None:
        _cross_encoder_cache = CrossEncoder(_CROSS_ENCODER_MODEL)
    return _cross_encoder_cache


def _rerank_order(
        query: str,
        order: np.ndarray,
        chunks: list[Document],
        pool_size: int,
) -> np.ndarray:
    """Rerank the top `pool_size` candidates of a ranking with a cross-encoder.

    Only the leading slice is rescored — the cross-encoder judges pairwise relevance,
    not coverage, so it can reorder what's already in the pool but never pull in a
    chunk the base ranking missed entirely. Candidates beyond `pool_size` are kept in
    their original relative order and appended, so the caller still has a full-length
    ranking to fall back on if small-to-big parent-dedup needs to look past the pool.

    Args:
        query: User's natural language question.
        order: Base ranking (e.g. from hybrid RRF), best first.
        chunks: Full chunk list the ranking indexes into.
        pool_size: Number of top candidates to rescore.

    Returns:
        Array of document indices, best first.
    """
    cross_encoder = _load_cross_encoder()
    pool = order[:pool_size]
    pairs = [(query, chunks[int(i)].page_content) for i in pool]
    ce_scores = cross_encoder.predict(pairs)
    reranked_pool = pool[np.argsort(-ce_scores, kind="stable")]
    return np.concatenate([reranked_pool, order[pool_size:]])


def _dense_scores(query: str, model: SentenceTransformer, index: faiss.Index) -> np.ndarray:
    """Score every chunk against the query by cosine similarity.

    The index is IndexFlatL2 over normalized vectors, so searching the whole corpus and
    negating the L2 distance gives the same ordering as cosine. Full-corpus scoring (rather
    than index.search(k=k)) is what lets the dense ranking be fused with the BM25 ranking.

    Args:
        query: User's natural language question.
        model: SentenceTransformer instance — must match the ingestion model.
        index: The company's FAISS index.

    Returns:
        Array of scores, indexed by document position. Higher is more similar.
    """
    query_vector = np.array(model.encode([query])).astype("float32")
    distances, indices = index.search(query_vector, k=index.ntotal)

    scores = np.zeros(index.ntotal, dtype="float64")
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1:
            scores[idx] = -float(dist)
    return scores


def retrieve(
        query: str,
        company_name: str,
        model: SentenceTransformer,
        k: int = 20,
        index_dir: str = "data/indexes",
        mode: str = "hybrid",
        rerank: bool = True,
        rerank_pool: int = _RERANK_POOL_DEFAULT,
) -> list[Document]:
    """Retrieve the top-k most relevant chunks for a query.

    In hybrid mode (the default) a dense FAISS ranking and a BM25 lexical ranking are
    fused by weighted Reciprocal Rank Fusion. Dense retrieval alone cannot surface a
    financial statement table against a natural-language question — the embedding model
    scores generic prose above pipe-delimited figures, so the row holding the answer
    ranks in the 80s while boilerplate fills the top-8 (Known Issue #0). BM25 matches
    the exact terms a statement row is made of and pulls it back into the window.

    Args:
        query: User's natural language question.
        company_name: Which company's index to search.
        model: SentenceTransformer instance — must match the ingestion model.
        k: Number of chunks to retrieve. Default 20 (was 8 until `v9_k20_prose_s2b`,
              2026-07-18). A proxy sweep followed by a real RAGAS run confirmed the
              wider window: context_recall +0.1153 aggregate, JPMorgan +0.3256 alone
              (the only run where JPMorgan improved on both context_precision and
              context_recall at once), at a cost of −0.0279 aggregate context_precision
              and roughly 1.7x retrieve+answer latency (measured JPMorgan-for-JPMorgan
              against the k=8 run: ~3.9s/question → ~6.5s/question) from the larger
              per-question context. See "k-widening + prose small-to-big" in the eval
              history for the full writeup and per-company breakdown.
        index_dir: Directory where .faiss and .pkl files are stored.
        mode: One of "hybrid" (default), "dense", or "bm25". The single-retriever modes
              exist to measure each leg separately on the eval harness.
        rerank: If True (default), rescore the top `rerank_pool` candidates with a
              cross-encoder before truncating to k. A reranker can only reorder what the
              base ranking already surfaced — it improves precision (ranking quality),
              not recall (whether the answer-bearing chunk is in the pool at all).
              Promoted to the default after `v8_hybrid_rerank`: recovers most of the
              JPMorgan two-column-fix regression on context_precision/recall; the
              accompanying faithfulness drop on Amazon/ExxonMobil was traced by direct
              inspection to a judge artifact (hedging-vs-informativeness bias, plus
              judge-flip noise on unchanged answers), not a real quality regression —
              see "Reranking" in the eval history.
        rerank_pool: Candidate pool size for reranking. Ignored if rerank=False.

    Returns:
        List of up to k Documents, ordered by relevance (best first). Each is a copy;
        the cached Documents are never mutated.

    Raises:
        ValueError: If mode is not one of RETRIEVAL_MODES.
    """
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {mode!r}")

    index, chunks, bm25 = _load_cached(company_name, index_dir)

    if mode == "dense":
        scores = _dense_scores(query, model, index)
    elif mode == "bm25":
        scores = np.asarray(bm25.get_scores(_tokenize(query)), dtype="float64")
    else:
        dense_order = _rank_order(_dense_scores(query, model, index))
        bm25_order = _rank_order(
            np.asarray(bm25.get_scores(_tokenize(query)), dtype="float64")
        )
        scores = np.zeros(len(chunks), dtype="float64")
        for order, weight in ((dense_order, _DENSE_WEIGHT), (bm25_order, _BM25_WEIGHT)):
            for rank, idx in enumerate(order, start=1):
                scores[idx] += weight / (_RRF_K + rank)

    order = _rank_order(scores)
    if rerank:
        order = _rerank_order(query, order, chunks, rerank_pool)

    seen_parents: set[int] = set()
    results: list[Document] = []

    for idx in order:
        if len(results) == k:
            break
        doc = chunks[int(idx)]
        parent_content: str | None = doc.metadata.get("parent_content")

        if parent_content:
            parent_id = hash(parent_content)
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            # Return the full parent table; strip parent_content from metadata so
            # it isn't sent twice (it's already in page_content after expansion).
            meta = {key: v for key, v in doc.metadata.items() if key != "parent_content"}
            results.append(Document(
                page_content=parent_content,
                metadata={**meta, "score": float(scores[idx])},
            ))
        else:
            # Prose chunks and unsplit tables pass through unchanged.
            # Copy rather than annotate in place — chunks are cached and shared
            # across queries, so mutating them leaks one query's score into the next.
            results.append(Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "score": float(scores[idx])},
            ))

    return results

def retrieve_comparison(
    query: str,
    company_names: list[str],
    model: SentenceTransformer,
    k: int = 3,
    index_dir: str = "data/indexes",
    mode: str = "hybrid",
    rerank: bool = True,
    rerank_pool: int = _RERANK_POOL_DEFAULT,
) -> dict[str, list[Document]]:
    """Retrieve relevant chunks from multiple company indexes simultaneously.

    Queries each company's index independently and returns results grouped by company.
    Used for side-by-side comparison in the UI.

    Args:
        query: User's natural language question.
        company_names: List of company identifiers to query.
        model: SentenceTransformer instance - must match ingestion model.
        k: Chunks to retrieve per company. Default 3.
        index_dir: Directory where index files are stored.
        mode: Retrieval mode, passed through to retrieve(). Default "hybrid".
        rerank: Passed through to retrieve(). Default True.
        rerank_pool: Passed through to retrieve(). Default _RERANK_POOL_DEFAULT.

    Returns:
        Dict mapping company name to its list of retrieved Documents.
        Example: {"Amazon": [...], "Apple": [...]}
    """

    results = {}

    for company in company_names:
        results[company] = retrieve(
            query=query,
            company_name=company,
            model=model,
            k=k,
            index_dir=index_dir,
            mode=mode,
            rerank=rerank,
            rerank_pool=rerank_pool,
        )

    return results

def format_retrieved_chunks(chunks: list[Document]) -> str:
    """Format retrieved chunks as a readable string for debugging or display.
    
    Args:
        chunks: Retrieved Document objects from retrieve().

    Returns:
        Formatted string showing rank, metadata, score, and text preview.
    """
    output = []

    for i, chunk in enumerate(chunks, start=1):
        output.append(
            f"[{i}] Company: {chunk.metadata.get('company', 'N/A')} | "
            f"Page: {chunk.metadata.get('page', 'N/A')} | "
            f"Score: {chunk.metadata.get('score', 0):.4f}\n"
            f"{chunk.page_content[:300]}\n"
        )

    return "\n".join(output)