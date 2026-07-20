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

    Known limitation, deliberately not fixed — see Known Issue #7 in
    CLAUDE.md: statements stacked one after another (not side by side) share
    the same margins, so x-clustering alone can't separate them; two distinct
    statements sharing a page could in principle be read as one region, with
    the gap between them treated as a spurious row. Two attempts at closing
    this (a distance-based gap split, then a title-content-based one) were
    each independently reviewed and found to introduce worse, confirmed bugs
    — mislabeling real reported figures as headers, silently dropping split
    regions that fell under the line-count minimum, and false-triggering on
    non-statement pages — while the cross-statement-merge risk they were
    meant to fix was never observed in this corpus in the first place (a
    full corpus scan for merged-statement documents found zero). Reverted;
    do not reintroduce gap-based splitting without new evidence the risk is
    real and a design that survives review without the same trade.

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


# Known Issue #11: JPMorgan and Goldman's body text is genuinely two-column.
# extract_text() clusters words by y-coordinate only and sorts left-to-right within
# that band, so on a two-column page it splices unrelated sentences from the left
# and right columns into one incoherent line — e.g. "...on Form 10-K for the year
# ended December 31, 2025. All references to 2025, 2024 and 2023 refer to our years
# ended, or the dates, as the context requires, December 31, changes to our segments
# as we continued to narrow our 2025, December 31, 2024..." (two unrelated sentences
# interleaved mid-thought). Deliberately scoped to these two companies rather than
# detected generically: the same gutter-detection geometry fires on wide financial
# tables and reference lists (exhibit indices, signature blocks, benefit-plan
# tables of contents) that other companies use, where a label and its data sit in
# different columns of the *same row* — splitting those at the gutter separates a
# label from its own figure rather than recovering two independent columns, a
# regression of the same kind as Known Issue #5. JPMorgan and Goldman's own
# exhibit indices and signature pages were checked and don't have this shape (each
# record — one exhibit, one signature block — sits entirely within one column, so
# splitting is safe there), but that isn't guaranteed to hold for a company this
# was never scoped to. A per-page numeric-density guard (below) still applies
# within these two companies, since even they occasionally run a numeric table
# beside a paragraph rather than one below the other.
_TWO_COLUMN_COMPANIES = {"JPMorgan Chase", "Goldman Sachs"}

# The gutter is searched for within this fraction of the page width so a narrow
# incidental gap near either margin isn't mistaken for a column boundary.
_COLUMN_GUTTER_X_FRAC_RANGE = (0.3, 0.7)
# Minimum width of the widest word-free vertical band to count as a real gutter.
_COLUMN_GUTTER_MIN_WIDTH = 10
# Each side must have this many words before a split is trusted — guards against
# a stray word or page number near mid-page creating a spurious gap.
_COLUMN_MIN_WORDS_PER_SIDE = 15
# A wide financial table beside a paragraph (JPMorgan p120, p146, p281; Goldman
# p87) produces a gutter too, but splitting it is unsafe when it isn't a clean
# "table entirely in one column" — Goldman page 153 measured 0.299 (just under a
# naive 0.3 cutoff) and turned out to be the gutter cutting through an actual wide
# table, producing mid-word fragments ("ied in the", "resents the" — the tails of
# "carried in the", "represents the") instead of coherent text on either side.
# 0.25 keeps a margin below that observed failure.
_COLUMN_MAX_NUMERIC_FRAC = 0.25
_NUMERIC_TOKEN = re.compile(r"^[\$\(]?-?[\d,]*\.?\d+%?\)?$")
# A bare integer ("2025", a section number, a page reference) matches
# _NUMERIC_TOKEN but appears constantly in ordinary prose — counting it as
# numeric only ever inflates a genuine prose column's density, pushing safe
# pages toward the reject threshold for no real reason. Real financial figures
# almost always carry one of these markers (thousands separator, decimal, $,
# %, or a parenthesized negative), the same distinction _DATA_FIGURE draws
# elsewhere in this file, so requiring one here recovers those false negatives
# without weakening the guard: Goldman page 153's actual figures ("$436,298",
# "20,358", "1.2%") all keep a marker and are still counted.
_NUMERIC_MARKER = re.compile(r"[,.$%()]")


def _is_numeric_word(word: str) -> bool:
    """Report whether an extracted word is a financial-formatted number.

    Args:
        word: A single word string from pdfplumber's extract_words().

    Returns:
        True if the word is a number carrying financial formatting (thousands
        separator, decimal, $, %, parens) or a placeholder dash for a zero
        figure. A bare integer with none of those markers doesn't count.
    """
    word = word.strip()
    if word in ("-", "—", "–"):
        return True
    if not (_NUMERIC_TOKEN.match(word) and any(c.isdigit() for c in word)):
        return False
    return bool(_NUMERIC_MARKER.search(word))


def _find_column_gutter(
    words: list[dict], page_x0: float, page_x1: float
) -> float | None:
    """Find the x-midpoint of the widest word-free vertical band near mid-page.

    Args:
        words: Words from pdfplumber's extract_words(), each with x0/x1 keys.
        page_x0: Left edge of the region being searched.
        page_x1: Right edge of the region being searched.

    Returns:
        The gutter's x-midpoint if a wide-enough gap with enough words on both
        sides is found within the target range, else None.
    """
    if not words:
        return None

    page_width = page_x1 - page_x0
    lo = page_x0 + _COLUMN_GUTTER_X_FRAC_RANGE[0] * page_width
    hi = page_x0 + _COLUMN_GUTTER_X_FRAC_RANGE[1] * page_width

    intervals = sorted((w["x0"], w["x1"]) for w in words)
    merged: list[list[float]] = []
    for x0, x1 in intervals:
        if merged and x0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])

    best_gap = None
    best_width = 0.0
    for (_, x1a), (x0b, _) in zip(merged, merged[1:]):
        # Overlap with [lo, hi], not full containment — an uneven-width column
        # layout can have its true gutter start before lo or end after hi, and
        # requiring full containment would silently prefer a narrower, spurious
        # gap (e.g. wide inter-word spacing in a justified line) that happens to
        # fit entirely inside the window instead.
        if x0b <= lo or x1a >= hi:
            continue
        width = x0b - x1a
        if width > best_width:
            best_width, best_gap = width, (x1a, x0b)

    if not best_gap or best_width < _COLUMN_GUTTER_MIN_WIDTH:
        return None

    gutter_x = (best_gap[0] + best_gap[1]) / 2
    left_n = sum(1 for w in words if w["x1"] <= gutter_x)
    right_n = sum(1 for w in words if w["x0"] >= gutter_x)
    if left_n < _COLUMN_MIN_WORDS_PER_SIDE or right_n < _COLUMN_MIN_WORDS_PER_SIDE:
        return None

    return gutter_x


def _extract_prose(region: "pdfplumber.page.Page", company_name: str) -> list[str]:
    """Extract prose text from a page region, splitting genuine two-column layouts.

    Only attempted for _TWO_COLUMN_COMPANIES — see the note above that constant
    for why this isn't applied generically. Even within those companies, a gutter
    is only trusted when neither side reads as numeric-table content (Goldman
    page 153): a wide financial table beside a paragraph produces the same
    geometric signal as two prose columns, but splitting it can cut through the
    table itself rather than between two independent columns.

    Returns one string per column rather than one joined string: each column is
    read top-to-bottom independently and is coherent on its own, but concatenating
    them before chunking lets a single fragment straddle the seam between two
    unrelated columns — a smaller-scale version of the interleaving this
    function exists to prevent in the first place. Keeping columns separate lets
    the caller tag them for small-to-big parent-expansion at column granularity.

    Args:
        region: A pdfplumber Page or FilteredPage to extract prose from.
        company_name: Used to gate the two-column path to known-affected filings.

    Returns:
        List of one string (single column / non-two-column path) or two strings
        (left column, then right column). Empty list if the region has no text.
    """
    if company_name not in _TWO_COLUMN_COMPANIES:
        text = region.extract_text()
        return [text] if text else []

    words = region.extract_words()
    x0, top, x1, bottom = region.bbox
    gutter_x = _find_column_gutter(words, x0, x1)
    if gutter_x is None:
        text = region.extract_text()
        return [text] if text else []

    left_words = [w for w in words if w["x1"] <= gutter_x]
    right_words = [w for w in words if w["x0"] >= gutter_x]
    max_numeric_frac = max(
        sum(1 for w in left_words if _is_numeric_word(w["text"])) / len(left_words),
        sum(1 for w in right_words if _is_numeric_word(w["text"])) / len(right_words),
    )
    if max_numeric_frac >= _COLUMN_MAX_NUMERIC_FRAC:
        text = region.extract_text()
        return [text] if text else []

    # y_tolerance=1 for the same reason as the anchor band and ruled-table
    # extraction elsewhere in this file: the pdfplumber default (3) merges
    # nearby text runs and interleaves them character-by-character, and a
    # column of text is exactly as susceptible to that as those cases are.
    left_text = region.crop((x0, top, gutter_x, bottom)).extract_text(
        y_tolerance=_ANCHOR_Y_TOLERANCE
    )
    right_text = region.crop((gutter_x, top, x1, bottom)).extract_text(
        y_tolerance=_ANCHOR_Y_TOLERANCE
    )
    parts = [t for t in (left_text, right_text) if t and t.strip()]
    if parts:
        return parts
    text = region.extract_text()
    return [text] if text else []


# A cell counts as "long text" (prose-like) at this length and word count — short
# but wordy row labels ("Cash and due from banks") shouldn't qualify.
_PROSE_CELL_MIN_LEN = 50
_PROSE_CELL_MIN_WORDS = 8
# Fraction of a table's cells that must be long-text before it's even considered
# for rejection.
_PROSE_FRAC_THRESHOLD = 0.15
# Below this many purely-numeric cells, a high long-text fraction is trusted as
# real prose. At or above it, the table is kept regardless of its label wordiness
# — see _looks_like_prose.
_PROSE_MIN_NUMERIC_OVERRIDE = 4


def _is_numeric_cell(cell: str) -> bool:
    """Report whether a table cell is (after stripping $, commas, parens, %) pure digits.

    Args:
        cell: A single cell string from a pdfplumber table.extract() result.

    Returns:
        True if the cell holds a number and nothing else.
    """
    cell = cell.strip()
    if not cell or cell in ("-", "—"):
        return False
    stripped = cell.replace("$", "").replace(",", "").replace("(", "").replace(")", "").replace("%", "").strip()
    if not stripped:
        return False
    return stripped.replace(".", "", 1).isdigit()


def _looks_like_prose(rows: list[list], after_merge: bool = False) -> bool:
    """Report whether a find_tables() result is narrative text, not a real table.

    find_tables() sometimes misclassifies paragraph text as a table (observed on
    Apple's debt-indenture covenant language, Goldman's business-segment
    definitions) — a long run of prose picks up enough incidental line/whitespace
    structure to look tabular. Left uncaught, it gets pipe-delimited and tagged
    content_type="table" when it should be ordinary prose.

    A high fraction of long, multi-word cells is the signal, but isn't sufficient
    on its own: genuine tables can have a few verbose row labels (AOCI-style
    "net of tax of $X and $Y" footnotes) or a long title cell. Real data survives
    regardless of how wordy the labels are, so a table is only rejected when
    numeric content is also scarce.

    That per-cell length/word-count signal assumes the misdetected prose reads as
    a few long cells. It misses a second shape: a bulleted business description
    (e.g. Goldman's segment definitions, page 6) where find_tables() reads each
    *line* of a wrapped paragraph as its own short single-cell row — "assignments
    with respect to mergers" never crosses the length bar individually, so the
    long-text fraction never rises high enough to even reach the numeric check,
    despite the group carrying zero digits across dozens of rows.

    Args:
        rows: Raw table rows from pdfplumber table.extract().
        after_merge: True when called on a fully-merged table group rather than
            a single find_tables() object. The zero-numeric-content check below
            is only safe post-merge: pre-merge, a legitimate table's own header
            or sub-label row (e.g. "Fixed Income | Equity | Total") can carry no
            numeric cells on its own and would be wrongly stripped out of
            contention before it gets the chance to merge with its numeric
            siblings (Known Issue #9).

    Returns:
        True if the table should be treated as prose rather than serialized as
        a table.
    """
    cells = [c for row in rows for c in row if c]
    if not cells:
        return False

    numeric_cells = sum(1 for c in cells if _is_numeric_cell(c))

    if after_merge and len(cells) >= 3 and numeric_cells == 0:
        return True

    long_text_cells = sum(
        1 for c in cells if len(c) > _PROSE_CELL_MIN_LEN and len(c.split()) > _PROSE_CELL_MIN_WORDS
    )
    if (long_text_cells / len(cells)) <= _PROSE_FRAC_THRESHOLD:
        return False

    return numeric_cells < _PROSE_MIN_NUMERIC_OVERRIDE


# Table objects this close vertically (bottom of one to top of the next) are
# treated as fragments of one table rather than separate tables. Observed gaps:
# ~13-15pt within a fragmented table's own rows, 44-73pt between genuinely
# distinct tables on the same page — comfortably separated by this cutoff.
_TABLE_MERGE_MAX_GAP = 20
# x0/x1 must agree within this many points to merge — same column layout.
_TABLE_MERGE_X_TOL = 5


def _merge_fragmented_tables(table_objs: list) -> list[list]:
    """Group adjacent same-page table objects that are fragments of one table.

    find_tables() sometimes detects every data row of an unruled table as its
    own single-row table object (observed on Microsoft's AOCI note: 13 separate
    1-row objects; Amazon's lease-cost tables: 12). The 60pt anchor band is
    designed for one bbox per table — it happens to still reach the true header
    for the first 2-3 such fragments (rows are ~15-20pt tall, band is 60pt),
    then the header scrolls out of the window and every later fragment's
    "anchor" is just the previous few data rows, misread as a header. Merging
    adjacent fragments into one table object before computing the anchor fixes
    this at the source, rather than patching the anchor lookup itself.

    Args:
        table_objs: Raw pdfplumber Table objects from page.find_tables(), in
            page order.

    Returns:
        List of groups, each a list of the original Table objects that belong
        together. A page with no fragmentation yields one single-element group
        per table, identical to the unmerged behavior.
    """
    if not table_objs:
        return []

    groups = [[table_objs[0]]]
    for prev, cur in zip(table_objs, table_objs[1:]):
        px0, _, px1, pbottom = prev.bbox
        cx0, ctop, cx1, _ = cur.bbox
        same_columns = abs(px0 - cx0) <= _TABLE_MERGE_X_TOL and abs(px1 - cx1) <= _TABLE_MERGE_X_TOL
        close_enough = 0 <= (ctop - pbottom) <= _TABLE_MERGE_MAX_GAP
        if same_columns and close_enough:
            groups[-1].append(cur)
        else:
            groups.append([cur])
    return groups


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
                         content_type ("table" | "text"), and — only on a
                         two-column page (JPMorgan/Goldman) where the split
                         actually fired — is_two_column: True}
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

            # Drop prose-misclassified objects before merging, not just after: a
            # narrative fragment sitting next to a real numeric table (e.g. a
            # footnote directly beneath a statement, same column alignment, small
            # gap) would otherwise get pulled into the group, and the real table's
            # numeric cells can dilute the fraction enough for the merged group to
            # clear _looks_like_prose's numeric-density override — or the reverse,
            # a small legitimate table dragged down by a neighboring prose block
            # and rejected as a whole. Checking each object standalone first keeps
            # both directions from happening.
            merge_candidates = [t for t in table_objs if not _looks_like_prose(t.extract())]

            # Grouping: find_tables() sometimes detects every data row of an
            # unruled table as its own single-row object, and the 60pt anchor band
            # below is designed for one bbox per table — computed per fragment, it
            # only reaches the true header for the first 2-3 rows before scrolling
            # past it. Single-table pages are unaffected (each group has one member,
            # identical to the unmerged behavior).
            for group in _merge_fragmented_tables(merge_candidates):
                rows = [row for t in group for row in t.extract()]
                # Backstop: several individually-fine objects can still read as
                # prose once merged (e.g. a run of short captions). Rare, but the
                # check is cheap and the failure mode (a stray sentence tagged
                # content_type="table") is exactly what the pre-filter above exists
                # to avoid.
                if _looks_like_prose(rows, after_merge=True):
                    continue

                table_text = _serialize_table(rows)
                if not table_text or len(table_text.strip()) <= 50:
                    continue

                # Grab text immediately above the table (within 60 pts) as a
                # title prefix so the embedding has a semantic anchor alongside
                # the structured data — without it, title and figures end up in
                # separate chunks and neither retrieves well on its own.
                # find_tables() draws the bounding box below the column-label row,
                # so this band is also where a statement's year headers come from.
                x0 = min(t.bbox[0] for t in group)
                top = min(t.bbox[1] for t in group)
                x1 = max(t.bbox[2] for t in group)
                bottom = max(t.bbox[3] for t in group)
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
                claimed.append((x0, top, x1, bottom))

            if claimed:
                def outside_claimed(obj, _bboxes=claimed):
                    for bbox in _bboxes:
                        if (obj.get("x0", 0) >= bbox[0] - 1 and
                                obj.get("x1", 0) <= bbox[2] + 1 and
                                obj.get("top", 0) >= bbox[1] - 1 and
                                obj.get("bottom", 0) <= bbox[3] + 1):
                            return False
                    return True

                parts = _extract_prose(page.filter(outside_claimed), company_name)
            else:
                parts = _extract_prose(page, company_name)

            # >1 part means the two-column split actually fired for this page (see
            # _extract_prose) — tag those Documents so chunk_documents() knows each
            # one's parent is its own column, not the whole (still-independent) page.
            is_two_column = len(parts) > 1
            for part in parts:
                if part and len(part.strip()) > 100:
                    meta = {**base_meta, "content_type": "text"}
                    if is_two_column:
                        meta["is_two_column"] = True
                    documents.append(Document(page_content=part, metadata=meta))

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
            splits = prose_splitter.split_text(doc.page_content)
            # Small-to-big applies here the same way it does to tables: a fragment
            # that's part of a two-column page's column should expand back to that
            # whole column (its coherent parent unit), not stay stranded mid-column.
            # Skipped when there's only one split — expansion would be a no-op, the
            # same rule _split_table_doc follows.
            attach_parent = doc.metadata.get("is_two_column") and len(splits) > 1
            for i, split in enumerate(splits):
                extra = {"parent_content": doc.page_content} if attach_parent else {}
                chunks.append(Document(
                    page_content=split,
                    metadata={**doc.metadata, "chunk_index": i, **extra},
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

