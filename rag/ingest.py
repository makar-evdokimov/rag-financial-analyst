"""
ingest.py — PDF ingestion pipeline for the RAG Financial Analyst.

Converts raw 10-K PDF files into a searchable FAISS vector index.
Each PDF is parsed page by page, split into overlapping text chunks,
embedded using a sentence-transformer model, and stored as a FAISS
index alongside a pickle file containing the original chunk metadata.

Typical usage:
    model = load_embedding_model()
    ingest_pdf("data/reports/apple_10k.pdf", "Apple", model)

Output files (saved to data/indexes/):
    <company>.faiss  — FAISS index containing all embedding vectors
    <company>.pkl    — parallel list of LangChain Document objects
                       (chunk text + metadata: company, page, source)
"""

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
"""Sentence-transformer model used for embedding chunks.
Must match the model used at query time in retriever.py."""

def load_embedding_model() -> SentenceTransformer:
    """Load the sentence-transformer embedding model.

    Returns:
        SentenceTransformer: Model instance producing 384-dimensional vectors.

    Note:
        The same model instance should be reused across ingest and retrieval
        to ensure vectors live in the same geometric space.
    """
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def _serialize_table(table: list[list]) -> str:
    """Convert a pdfplumber table (list of lists) to row-per-line text.

    The first row is treated as column headers and prepended to each
    subsequent row's values so the embedding captures column context.
    Example output line: "2025: $416,161 | 2024: $391,035 | 2023: $383,285"

    Args:
        table: Raw table from pdfplumber table.extract() — list of rows,
               each row a list of cell strings or None.

    Returns:
        Newline-separated string, one data row per line. Empty string if
        the table has fewer than two non-empty rows.
    """
    if not table:
        return ""

    rows = [
        [str(cell).strip() if cell is not None else "" for cell in row]
        for row in table
    ]
    rows = [row for row in rows if any(cell for cell in row)]

    if not rows:
        return ""

    lines = []
    for row in rows:
        parts = [c for c in row if c]
        if parts:
            lines.append(" | ".join(parts))

    return "\n".join(lines)


def extract_text_from_pdf(pdf_path: str, company_name: str) -> list[Document]:
    """Extract text and tables from each page of a PDF as LangChain Documents.

    Each page produces up to N+1 Documents: one per detected table (serialized
    as structured row text) plus one for the remaining prose. Tables are
    extracted with pdfplumber's find_tables() and serialized row-by-row with
    column headers attached, so financial figures remain aligned with their
    labels rather than collapsing into a flat stream of numbers.

    Prose is extracted from the page area outside all table bounding boxes,
    preventing double-counting of content that appears in both.

    Args:
        pdf_path: Absolute or relative path to the PDF file.
        company_name: Human-readable company name used as a metadata tag
                      and as the FAISS index filename.

    Returns:
        List of Documents. Each Document has:
            - page_content: serialized table text or prose text
            - metadata: {company, page (1-indexed), source (filename),
                         content_type ("table" | "text")}
    """
    documents = []
    source = os.path.basename(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            base_meta = {
                "company": company_name,
                "page": page_num,
                "source": source,
            }

            table_objs = page.find_tables()

            for table_obj in table_objs:
                table_text = _serialize_table(table_obj.extract())
                if not table_text or len(table_text.strip()) <= 50:
                    continue

                # Grab text immediately above the table (within 60 pts) as a
                # title prefix so the embedding has a semantic anchor alongside
                # the structured data — without it, title and figures end up in
                # separate chunks and neither retrieves well on its own.
                x0, top, x1, _ = table_obj.bbox
                header_band = page.crop((x0, max(0, top - 60), x1, top))
                header_text = header_band.extract_text()
                if header_text and header_text.strip():
                    table_text = header_text.strip() + "\n" + table_text

                documents.append(Document(
                    page_content=table_text,
                    metadata={**base_meta, "content_type": "table"},
                ))

            if table_objs:
                bboxes = [t.bbox for t in table_objs]

                def not_in_any_table(obj, _bboxes=bboxes):
                    for bbox in _bboxes:
                        if (obj.get("x0", 0) >= bbox[0] - 1 and
                                obj.get("x1", 0) <= bbox[2] + 1 and
                                obj.get("top", 0) >= bbox[1] - 1 and
                                obj.get("bottom", 0) <= bbox[3] + 1):
                            return False
                    return True

                text = page.filter(not_in_any_table).extract_text()
            else:
                text = page.extract_text()

            if text and len(text.strip()) > 100:
                documents.append(Document(
                    page_content=text,
                    metadata={**base_meta, "content_type": "text"},
                ))

    return documents

def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split page-level Documents into smaller overlapping chunks.

    Uses RecursiveCharacterTextSplitter, which splits on paragraph breaks,
    then line breaks, then words — preserving natural text boundaries.
    Overlap prevents sentences that straddle chunk boundaries from losing
    context in both halves.

    Args:
        documents: Page-level Documents from extract_text_from_pdf().

    Returns:
        List of chunk-level Documents. Each chunk inherits the parent
        page's metadata and adds a chunk_index field.

    Note:
        chunk_size=500 and chunk_overlap=50 are set for typical 10-K prose.
        Tables are never split — each extracted table object is kept as a single chunk
        so that financial figures and their row labels stay co-located in one embedding.
    """
    prose_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )

    chunks = []

    for doc in documents:
        if doc.metadata.get("content_type") == "table":
            chunks.append(Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "chunk_index": 0},
            ))
        else:
            for i, split in enumerate(prose_splitter.split_text(doc.page_content)):
                chunks.append(Document(
                    page_content=split,
                    metadata={**doc.metadata, "chunk_index": i},
                ))

    return chunks

def build_faiss_index(chunks: list[Document], model: SentenceTransformer) -> tuple[faiss.Index, list[Document]]:
    """Embed chunks and build a FAISS flat L2 index.

    Each chunk is embedded into a 384-dimensional vector. All vectors
    are added to a single IndexFlatL2 index — exact nearest-neighbor
    search, suitable for collections up to ~100k vectors.

    Args:
        chunks: Chunk-level Documents to embed and index.
        model: SentenceTransformer instance (must match retriever.py).

    Returns:
        Tuple of:
            - faiss.Index: Index containing all embedding vectors.
            - list[Document]: The same chunks in the same order.
              Position i in chunks always corresponds to vector i in index.

    Note:
        IndexFlatL2 performs exact search. For larger corpora consider
        IndexIVFFlat (approximate, faster) or IndexHNSW (graph-based).
    """
    texts = [chunk.page_content for chunk in chunks]

    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1] # 384 for MiniLM
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, chunks

def save_index(index, chunks: list[Document], company_name: str, output_dir: str = "data/indexes") -> None:
    """Persist FAISS index and chunk metadata to disk.

    Saves two files that must always be used together:
        <company>.faiss — the raw embedding vectors (FAISS binary format)
        <company>.pkl   — the Document objects parallel to those vectors

    Args:
        index: FAISS index to save.
        chunks: Document list parallel to the index vectors.
        company_name: Used as the filename stem (e.g. "Apple").
        output_dir: Directory for output files. Created if absent.
    """
    os.makedirs(output_dir, exist_ok=True)

    faiss.write_index(index, f"{output_dir}/{company_name}.faiss")

    with open(f"{output_dir}/{company_name}.pkl","wb") as f:
        pickle.dump(chunks, f)

def load_index(company_name: str, output_dir: str = "data/indexes") -> tuple[faiss.Index, list[Document]]:
    """Load a previously saved FAISS index and its chunk metadata.

    Args:
        company_name: Filename stem used when saving (e.g. "Apple").
        output_dir: Directory where index files are stored.

    Returns:
        Tuple of (faiss.Index, list[Document]) — same structure as
        build_faiss_index() output.

    Raises:
        FileNotFoundError: If either .faiss or .pkl file is missing.
    """
    index = faiss.read_index(f"{output_dir}/{company_name}.faiss")

    with open(f"{output_dir}/{company_name}.pkl", "rb") as f:
        chunks = pickle.load(f)

        return index, chunks

def ingest_pdf(
    pdf_path: str, company_name: str, model: SentenceTransformer
) -> tuple[faiss.Index, list[Document]]:
    """Full ingestion pipeline: PDF → FAISS index saved to disk.

    Orchestrates extract → chunk → embed → index → save.
    This is the only function app.py needs to call.

    Args:
        pdf_path: Path to the 10-K PDF file.
        company_name: Company identifier used for metadata and filenames.
        model: Loaded SentenceTransformer instance.

    Returns:
        Tuple of (faiss.Index, list[Document]) for immediate use,
        also persisted to data/indexes/.
    """
    print(f"Ingesting {company_name}...")

    documents = extract_text_from_pdf(pdf_path, company_name)
    print(f"    Extracted {len(documents)} pages")

    chunks = chunk_documents(documents)
    print(f"    Created {len(chunks)} chunks")

    index, chunks = build_faiss_index(chunks, model)
    print(f"    Built FAISS index with {index.ntotal} vectors")

    save_index(index, chunks, company_name)
    print(f"   Saved index for {company_name}")

    return index, chunks

