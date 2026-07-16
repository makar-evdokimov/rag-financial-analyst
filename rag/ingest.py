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

import os
import pickle
import re

import faiss
import numpy as np
import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
"""Sentence-transformer model used for embedding chunks.
Must match the model used at query time in retriever.py."""

def load_embedding_model() -> SentenceTransformer:
    """Load the sentence-transformer embedding model.

    Checks FINETUNED_MODEL_PATH first; falls back to EMBEDDING_MODEL_NAME. Set the env var
    to swap in the fine-tuned model for both ingestion and retrieval without code changes:
        FINETUNED_MODEL_PATH=finetuning/models/financial-minilm python eval/ingest_all.py

    Returns:
        SentenceTransformer: Model instance producing 384-dimensional vectors.

    Note:
        The same model instance must be used for ingestion and retrieval — vectors produced
        by different models are not comparable.
    """
    path = os.environ.get("FINETUNED_MODEL_PATH")
    if path:
        return SentenceTransformer(path)
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def _serialize_table(table: list[list]) -> str:
    """Convert a pdfplumber table (list of lists) to row-per-line text.

    Each row becomes one pipe-delimited line, empty cells dropped.
    Example output line: "Revenue | 394,328 | 391,035 | 383,285"

    Column labels are deliberately NOT repeated onto each row: doing so was
    tested (v2_tables_with_headers) and made the serialized table unreadable as
    financial data, causing the LLM to report figures as unavailable even when
    the right chunk was retrieved. Column context is instead supplied once, by
    the header block that _split_table_doc repeats on every fragment.

    Args:
        table: Raw table from pdfplumber table.extract() — list of rows,
               each row a list of cell strings or None.

    Returns:
        Newline-separated string, one data row per line. Empty string if
        the table has no non-empty rows.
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


# pdfplumber groups characters into lines by baseline, merging any two runs whose
# baselines fall within y_tolerance (default 3pt) and sorting the result by x. A
# table title and the "(In millions)" note beside it sit ~2pt apart, so the default
# interleaves them character by character:
#   "CONSOLIDATED ST(AInT mEMilliEoNnsT)S OF CASH FLOWS"
# The title is the strongest semantic signal a table chunk has — a query for a cash
# flow figure scores against it more than against the rows — so a corrupted title
# corrupts the whole chunk's vector. A tighter tolerance keeps the runs apart.
_ANCHOR_Y_TOLERANCE = 1

# Height of the band above a table's bounding box that is treated as its heading.
_ANCHOR_BAND_HEIGHT = 60

# Financial figures carry thousands separators ("111,482") or are parenthesised
# negatives ("(794)"). Column labels ("September 27,", "2025 2024 2023") carry
# neither. This is what separates a table's header block from its data rows.
_DATA_FIGURE = re.compile(r"\d{1,3}(?:,\d{3})+|\(\d")

# A ruled region (see _detect_ruled_regions) needs at least this many horizontal
# rules sharing the same x-span — a couple of decorative rules elsewhere on a
# page shouldn't trigger the fallback.
_RULED_MIN_LINES = 4
# A horizontal rule must span at least this fraction of the page width to count
# — short underlines (e.g. beneath a single heading) aren't statement rules.
# Statements can appear side by side (a balance sheet next to an income
# statement, each ruled across its own half of the page), so this is a floor
# on one region's width, not a requirement that a rule cross the whole page.
_RULED_MIN_WIDTH_FRAC = 0.25
# Lines are grouped into the same region when their x0/x1 agree within this
# many points, so repeated rules at the same margins are treated as one table.
_RULED_X_CLUSTER_TOL = 5
# find_tables() already handles genuinely gridded tables; more than this many
# vertical rules means the page isn't the horizontal-only-rule case this targets.
_RULED_MAX_VERTICAL = 1
_RULED_MIN_VLINE_HEIGHT = 20


def _detect_ruled_regions(
    page: "pdfplumber.page.Page",
) -> list[tuple[float, float, list[float]]] | None:
    """Detect horizontal-rules-only financial statement layout(s) on a page.

    find_tables()'s default strategy infers columns from vertical lines. Some
    statements (observed on JPMorgan's Consolidated Balance Sheet, and on
    supplementary schedules presenting two statements side by side) are ruled
    with horizontal lines only — column alignment is whitespace, not a grid —
    so find_tables() returns nothing and the statement falls through to prose
    extraction instead. Horizontal rules are clustered by x-span so side-by-side
    statements are kept as separate regions rather than merged into one.

    Args:
        page: A pdfplumber Page.

    Returns:
        List of (x0, x1, sorted_y_positions) per qualifying region, or None if
        the page has no such region (or has enough vertical ruling that
        find_tables() is the right tool for it).
    """
    n_vertical = sum(
        1
        for line in page.lines
        if abs(line["x0"] - line["x1"]) < 0.5
        and (line["bottom"] - line["top"]) >= _RULED_MIN_VLINE_HEIGHT
    )
    if n_vertical > _RULED_MAX_VERTICAL:
        return None

    width = page.width
    candidates = [
        line
        for line in page.lines
        if abs(line["top"] - line["bottom"]) < 0.5
        and (line["x1"] - line["x0"]) >= _RULED_MIN_WIDTH_FRAC * width
    ]
    if not candidates:
        return None

    clusters: list[dict] = []
    for line in candidates:
        x0, x1, y = line["x0"], line["x1"], round(line["top"], 1)
        for c in clusters:
            if abs(c["x0"] - x0) <= _RULED_X_CLUSTER_TOL and abs(c["x1"] - x1) <= _RULED_X_CLUSTER_TOL:
                c["ys"].add(y)
                break
        else:
            clusters.append({"x0": x0, "x1": x1, "ys": {y}})

    regions = [
        (c["x0"], c["x1"], sorted(c["ys"])) for c in clusters if len(c["ys"]) >= _RULED_MIN_LINES
    ]
    return regions or None


def _extract_ruled_table(
    page: "pdfplumber.page.Page", x0: float, x1: float, y_positions: list[float]
) -> tuple[str, tuple[float, float, float, float]] | None:
    """Serialize a ruled statement by extracting plain text row-band by row-band.

    Crops the region between each consecutive pair of horizontal rules (within
    this region's own x-span, so a side-by-side neighbor isn't pulled in) and
    calls plain extract_text() on it — sidestepping cell/column detection
    entirely, since that's exactly what fails on these pages. Within one row
    band there is no cross-row interleaving to garble (unlike the two-column
    case), so this reproduces label-and-figure lines cleanly.

    Args:
        page: A pdfplumber Page.
        x0: Left edge of this region.
        x1: Right edge of this region.
        y_positions: Horizontal-rule y-positions from _detect_ruled_regions.

    Returns:
        (serialized_text, bbox) where bbox covers the full ruled region for
        exclusion from the page's prose pass, or None if no usable financial
        data was found (guards against decorative rules with no real table).
    """
    band_lines = []
    for y0, y1 in zip(y_positions, y_positions[1:]):
        if y1 - y0 < 3:
            continue
        # Default y_tolerance (3) merges two nearby text runs character-by-character
        # (see the anchor-band note above _ANCHOR_Y_TOLERANCE) — some row bands here
        # hold sub-columns of their own (e.g. an exhibit index's description and its
        # incorporated-by-reference note), so the same tight tolerance is needed here.
        band_text = page.crop((x0, y0, x1, y1)).extract_text(y_tolerance=_ANCHOR_Y_TOLERANCE)
        if band_text and band_text.strip():
            band_lines.append(band_text.strip())

    if not band_lines:
        return None

    combined = "\n".join(band_lines)
    if len(combined) <= 50 or not _DATA_FIGURE.search(combined):
        return None

    bbox = (x0, y_positions[0], x1, y_positions[-1])
    return combined, bbox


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
            # Regions now owned by a table Document. A table too small to serialize
            # claims nothing, so its text still reaches the prose rather than being
            # excluded from both and dropped from the corpus entirely.
            claimed = []

            # find_tables()'s default strategy needs vertical lines to infer columns.
            # Some statements are ruled with horizontal lines only (no grid), so it
            # finds nothing at all and the statement falls through to prose — where
            # a two-column page (see the column-garbling issue elsewhere) can also
            # interleave it into nonsense. Only attempted when find_tables() found
            # nothing, so pages it already handles are untouched.
            if not table_objs:
                ruled_regions = _detect_ruled_regions(page)
                if ruled_regions:
                    for rx0, rx1, rys in ruled_regions:
                        ruled_result = _extract_ruled_table(page, rx0, rx1, rys)
                        if ruled_result:
                            ruled_text, ruled_bbox = ruled_result
                            documents.append(Document(
                                page_content=ruled_text,
                                metadata={**base_meta, "content_type": "table"},
                            ))
                            claimed.append(ruled_bbox)

            for table_obj in table_objs:
                table_text = _serialize_table(table_obj.extract())
                if not table_text or len(table_text.strip()) <= 50:
                    continue

                # Grab text immediately above the table (within 60 pts) as a
                # title prefix so the embedding has a semantic anchor alongside
                # the structured data — without it, title and figures end up in
                # separate chunks and neither retrieves well on its own.
                # find_tables() draws the bounding box below the column-label row,
                # so this band is also where a statement's year headers come from.
                x0, top, x1, _ = table_obj.bbox
                band = (x0, max(0, top - _ANCHOR_BAND_HEIGHT), x1, top)
                header_text = page.crop(band).extract_text(y_tolerance=_ANCHOR_Y_TOLERANCE)
                if header_text and header_text.strip():
                    table_text = header_text.strip() + "\n" + table_text
                    # The band moves onto the table chunk, it is not copied there.
                    # Left in the prose as well, it forms a chunk carrying a statement's
                    # title, units and year headers but none of its figures — pure topic
                    # words, undiluted by numbers, which then outranks the table it names
                    # and hands the LLM a heading with nothing under it.
                    claimed.append(band)

                documents.append(Document(
                    page_content=table_text,
                    metadata={**base_meta, "content_type": "table"},
                ))
                claimed.append(table_obj.bbox)

            if claimed:
                def outside_claimed(obj, _bboxes=claimed):
                    for bbox in _bboxes:
                        if (obj.get("x0", 0) >= bbox[0] - 1 and
                                obj.get("x1", 0) <= bbox[2] + 1 and
                                obj.get("top", 0) >= bbox[1] - 1 and
                                obj.get("bottom", 0) <= bbox[3] + 1):
                            return False
                    return True

                text = page.filter(outside_claimed).extract_text()
            else:
                text = page.extract_text()

            if text and len(text.strip()) > 100:
                documents.append(Document(
                    page_content=text,
                    metadata={**base_meta, "content_type": "text"},
                ))

    return documents

# all-MiniLM-L6-v2 max_seq_length = 256 tokens ≈ 800 chars for financial text.
# Table chunks beyond this limit are silently truncated during embedding, making
# rows near the bottom of large tables invisible to the retriever.
_TABLE_EMBED_LIMIT = 800

# Data rows of the finished fragment that are repeated as the opening rows of the
# next one, so a row split away from its neighbours keeps some local context.
_TABLE_ROW_OVERLAP = 1

# Ceiling on the repeated header block. A table whose header cannot be found would
# otherwise repeat most of itself onto every fragment.
_MAX_HEADER_LINES = 6

def _is_data_line(line: str) -> bool:
    """Report whether a serialized table line carries financial figures.

    Args:
        line: One line of a serialized table Document.

    Returns:
        True if the line holds data, False if it reads as title or column-label text.
    """
    return bool(_DATA_FIGURE.search(line))


def _header_boundary(lines: list[str]) -> int:
    """Locate the end of a table's header block.

    A serialized table opens with the text found above the table's bounding box —
    its title, units note, and column labels — and then runs into data rows. The
    first line carrying a financial figure marks where the data begins.

    Args:
        lines: Lines of a serialized table Document, in document order.

    Returns:
        Number of leading header lines, capped at _MAX_HEADER_LINES. Zero when the
        table opens straight into data, or when no data line is found at all.
    """
    for i, line in enumerate(lines):
        if _is_data_line(line):
            return min(i, _MAX_HEADER_LINES)
    return 0


def _split_table_doc(doc: Document) -> list[Document]:
    """Split a large table Document at row boundaries to stay within the
    embedding model's ~256-token input limit.

    The table's header block — title, units, and the column labels naming each
    period — is repeated at the top of every fragment, and the tail rows of each
    fragment open the next one. Both matter for retrieval: without the header a
    fragment's figures are unlabelled and the LLM cannot tell 2025 from 2024, and
    without the overlap a row can be cut off from the section heading above it.

    Tables already under the limit are returned unchanged as a single-element list.

    Args:
        doc: A Document with content_type="table".

    Returns:
        List of one or more Documents covering all rows of the table.
    """
    if len(doc.page_content) <= _TABLE_EMBED_LIMIT:
        return [doc]

    lines = doc.page_content.splitlines()
    n_header = _header_boundary(lines)
    header_lines, data_lines = lines[:n_header], lines[n_header:]

    if not data_lines:
        return [doc]

    header_prefix = "\n".join(header_lines)
    # A bulky header would crowd the data out of every fragment. Keep the title
    # line alone rather than let the block eat more than half the budget.
    if len(header_prefix) + 1 > _TABLE_EMBED_LIMIT // 2:
        header_lines = header_lines[:1]
        header_prefix = "\n".join(header_lines)
    header_cost = len(header_prefix) + 1 if header_prefix else 0

    def emit(rows: list[str]) -> Document:
        body = "\n".join(rows)
        content = f"{header_prefix}\n{body}" if header_prefix else body
        return Document(
            page_content=content,
            metadata={**doc.metadata, "parent_content": doc.page_content},
        )

    splits: list[Document] = []
    current: list[str] = []
    current_len = header_cost

    for line in data_lines:
        line_len = len(line) + 1
        if current and current_len + line_len > _TABLE_EMBED_LIMIT:
            splits.append(emit(current))
            current = current[-_TABLE_ROW_OVERLAP:] if _TABLE_ROW_OVERLAP else []
            current_len = header_cost + sum(len(r) + 1 for r in current)
        current.append(line)
        current_len += line_len

    if current:
        splits.append(emit(current))

    return splits if splits else [doc]


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split page-level Documents into smaller overlapping chunks.

    Uses RecursiveCharacterTextSplitter for prose. Tables are split at row
    boundaries (not character boundaries) to stay within the embedding model's
    256-token limit while keeping financial figures aligned with their row labels.

    Args:
        documents: Page-level Documents from extract_text_from_pdf().

    Returns:
        List of chunk-level Documents. Each chunk inherits the parent
        page's metadata and adds a chunk_index field.

    Note:
        chunk_size=500 and chunk_overlap=50 are set for typical 10-K prose.
        Table splits repeat the semantic anchor + column header lines as a prefix
        so each table chunk is self-contained for embedding and retrieval.
    """
    prose_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )

    chunks = []

    for doc in documents:
        if doc.metadata.get("content_type") == "table":
            for i, split in enumerate(_split_table_doc(doc)):
                chunks.append(Document(
                    page_content=split.page_content,
                    metadata={**split.metadata, "chunk_index": i},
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

