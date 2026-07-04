import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from rag.ingest import load_index, load_embedding_model

# Module-level cache so indexes are only read from disk once per process.
# Key: (company_name, index_dir) — both matter since the same company can
# live in different directories during testing.
_index_cache: dict[tuple[str, str], tuple] = {}


def retrieve(
        query: str,
        company_name: str,
        model: SentenceTransformer,
        k: int = 8,
        index_dir: str = "data/indexes"
) -> list[Document]:
    """Retrieve the top-k most relevant chunks for a query

    Embeds the query using the same model used at ingestion time,
    searches the company's FAISS index, and returns the corresponding Document objects with metadata intact for citation.

    Args:
        query: User's natural language question.
        company_name: Which company's index to search.
        model: SentenceTransformer instance - must match ingestion model.
        k: Number of chunks to retrieve. Default 8.
        index_dir: Directory where .faiss and .pkl files are stored.

    Returns:
        List of up to k Documents, ordered by relevance (closest first).
    """

    cache_key = (company_name, index_dir)
    if cache_key not in _index_cache:
        _index_cache[cache_key] = load_index(company_name, index_dir)
    index, chunks = _index_cache[cache_key]

    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    distances, indices = index.search(query_vector, k=k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue  # FAISS placeholder when k > index.ntotal
        doc = chunks[idx]
        doc.metadata["score"] = float(dist)
        results.append(doc)

    return results

def retrieve_comparison(
    query: str,
    company_names: list[str],
    model: SentenceTransformer,
    k: int = 3,
    index_dir: str = "data/indexes"
) -> dict[str, list[Document]]:
    """Retrieve relevant chunks from multiple company indexes simultaneously.

    Queries each company's FAISS index independently and returns results grouped by company. Used for side-by-side comparison in the UI.

    Args:
        query: User's natural language question.
        company_names: List of company identifiers to query.
        model: SentenceTransformer instance - must match ingestion model.
        k: Chunks to retrieve per company. Default 3.
        index_dir: Directory where index files are stored.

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
            index_dir=index_dir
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