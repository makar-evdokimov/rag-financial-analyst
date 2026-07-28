# Engineering notes

This is the build log for `rag-financial-analyst`: what was tried, what the evaluation harness
showed, and why the current defaults (documented in [`CLAUDE.md`](../CLAUDE.md)) were chosen over
the alternatives. It's kept because the reasoning is often more informative than the conclusion —
several "obvious" fixes here made things worse, and the record of *why* is the reusable part.

Every number below is drawn from a saved run in `eval/results/*.json` (gitignored, but
regenerable with the commands in `CLAUDE.md`) or from a direct measurement described inline.

## Methodology ground rules

These came out of mistakes made earlier in the project and now apply to every result below.

**Isolate the answering model from the judge.** `run_eval.py` exposes `--answer-backend` and
`--judge-backend` separately (`--backend` sets both, for convenience, but confounds them). RAGAS's
`context_precision` and `context_recall` are computed from question + retrieved contexts +
ground truth — the generated answer is never an input to them — so they can only move via
retrieval or the judge, never the answering model. `faithfulness` and `answer_relevancy` do read
the answer, so a backend swap on those two is not attributable to retrieval quality alone. Every
comparison below states which metrics its conclusion rests on for this reason.

**Never let `claude -p` run from the repo root.** It inherits the working directory and loads
this project's own CLAUDE.md — which, for a while, meant both the eval judge and the
answer-generating model were reading commentary about the exact failure mode under test (a judge
that can read "context_recall = 0.41" for the run it's scoring, or a pipeline model told that
retrieved chunks "genuinely lack the figures" being primed to hedge). Every `claude -p` call now
runs from an empty temp directory (`_CLI_CWD` in `chain.py` and the eval runner). One early
comparison (`v4_dense` → `v4_hybrid`) was run before the answerer-side fix landed; its
`faithfulness`/`answer_relevancy` numbers are not trustworthy, but its `context_precision`/
`context_recall` numbers are unaffected, since the answer was never their input.

**Verify a number against its source JSON before citing it.** `v1_baseline` and two other early
runs were mis-transcribed into this document at roughly 2x their real value for three metrics,
and the error stood for months because nothing downstream re-checked it against
`eval/results/*.json`'s own `metrics` field. It was caught by doing exactly that. Treat any
number in this file as a claim about a JSON file, not a fact in its own right, and re-verify
before building further conclusions on top of it.

**A metric moving is not the same as the underlying thing getting better or worse.** Several
"regressions" documented below turned out to be judge-classification noise on byte-identical or
substantively-unchanged inputs, not real quality changes. Before accepting a metric swing as a
finding, check it against a control (an untouched company, or the actual retrieved text/answer)
the same way each case below did.

## Reading `faithfulness` and `answer_relevancy`

These two metrics fail in different, close-to-opposite ways, and conflating them has produced
wrong conclusions in this project's own history more than once.

**`faithfulness` structurally rewards hedging over informativeness.** It's a ratio over the
answer's *own* claim count: an LLM extracts claims from the answer, checks each against the
retrieved context, reports supported/total. A hedge ("this information is not available in the
filing") produces almost no checkable claims, so it trivially scores near 1.0. A complete, correct
answer with real figures and computed deltas produces many claims, and the verification step is
demonstrably bad at recognizing legitimate synthesis (a computed percentage, a paraphrased cause)
as "supported." Concretely: in one run, ExxonMobil questions that gave a real, correctly-sourced
answer scored *lower* on faithfulness than the version that refused to answer the same question.
On top of that, the verification step is noisy in the plain reproducibility sense — two
near-identical, equally-sourced Amazon answers scored 0.889→0.375 and 1.0→0.0 across otherwise
matched runs, purely from one flipped judge verdict on a small claim count.

**`answer_relevancy` fails the other way** — it never looks at claims or context at all; an LLM
reverse-engineers a few questions the answer would suit and cosine-similarities them against the
original. A hedge produces vague reverse-questions that don't reconstruct the original question,
so it scores *low*. This showed up cleanly when a garbled-text ingestion bug was fixed: JPMorgan's
pre-fix answers scored 0.0 answer_relevancy and jumped to 0.94–0.99 once the source text was
coherent. Its own separate limitation: it measures topicality, not correctness, so a fluent
answer citing the wrong year's figures could still score well.

**Practical rule:** trust `context_precision`/`context_recall` first — the answer can't move them.
Read `answer_relevancy` moving with a genuine change in answer completeness as corroborating
evidence. Treat any standalone `faithfulness` drop as suspect until you've read a few of the actual
answers involved — every large drop investigated in this project turned out to be one of the two
patterns above, not a real regression.

---

## Ingestion: table and layout extraction

### Dense embeddings cannot surface financial tables (fixed by hybrid retrieval)

The original diagnosis for weak table retrieval was "the chunking is wrong." Chunking *was*
broken (see below) and fixing it did not restore recall — the real blocker is the embedding
model itself. Measured directly: for a query needing Apple's operating cash flow row, the correct
table fragment ranked 80th of 652 chunks at cosine 0.43, while a vacuous fragment reading
`"2023, respectively."` ranked 1st at cosine 0.69. `all-MiniLM-L6-v2` scores generic
financial-document topicality, not answer-bearing content, and no chunk boundary fixes that.

The fix is a BM25 leg fused with the dense leg by weighted Reciprocal Rank Fusion (ranks, not raw
scores — BM25's unbounded term-frequency sums and FAISS's L2 distances aren't on a comparable
scale). On the query above, BM25 pulls the answer row from rank 80 to rank 6. Corpus-wide, top-8
ground-truth figure coverage goes 34.7% (dense) → 35.9% (BM25) → **46.2% (hybrid)** — hybrid beats
both legs individually, and each leg fails in the opposite direction from the other (JPMorgan:
dense scores 0.0% and only BM25 recovers it; Amazon and Walmart run the other way). Confirmed
against a clean, isolated judge on the real harness: `context_recall` 0.3069 → 0.3991,
`context_precision` 0.3572 → 0.4367, hybrid over dense.

RRF weights are 50/50; a sweep (0.5 → 46.2% coverage, 0.6 → 46.4%) found the difference inside
noise on a 38-pair proxy sample. Don't retune this against the proxy — only against the full harness.

### Table extraction bugs (found via a fine-tuning training-data audit)

A spot-check of fine-tuning training-pair quality surfaced that most table chunks corpus-wide
(62% training corpus, 77% eval corpus, up to 89% for JPMorgan) carried no fiscal-year header. That
single symptom had three distinct causes, all now fixed:

**1. `find_tables()` misses statements ruled with horizontal lines only.** Some financial
statements (JPMorgan's Consolidated Balance Sheet among them) are typeset with horizontal ruling
and whitespace-aligned columns rather than a grid — `find_tables()`'s default strategy needs
vertical lines and returns zero objects for the whole page. JPMorgan's real financial statements
were **completely absent** from table-aware extraction, not just poorly headed. Fix: when
`find_tables()` returns nothing, cluster the page's horizontal lines by x-span (keeping
side-by-side statements as separate regions) and require at least 4 lines sharing a span before
treating the banded regions between them as table rows, extracted with plain `extract_text()` at
`y_tolerance=1`.

A known, deliberately accepted gap: this can't currently separate two statements *stacked*
(not side-by-side) that share the same margins — they'd read as one region. Two attempts at
closing this were each found, on independent review, to introduce a worse bug than the gap they
fixed (a distance-based split cutting through a statement's own legitimate internal spacing; a
text-based split misreading a real reported ratio as a spurious header). A corpus-wide scan found
zero actual instances of the stacked-statement case, so the fix was reverted rather than iterated
further — the residual risk is a documented, accepted trade, not an oversight.

**2. `find_tables()` false-positives on narrative/legal prose.** Some paragraph text (debt
covenant language, business-segment definitions) gets detected as a table purely from its layout.
Up to 66% of one company's raw `find_tables()` output was prose, not data. Fix: reject a table
candidate when a large fraction of its cells are long multi-word text *and* numeric content is
scarce — fraction alone isn't safe, since a real table can have verbose row labels and still be
genuine data; the numeric-density check is what avoids false rejections of real tables.

**3. Row-fragmented tables lose their header after 2–3 rows.** `find_tables()` sometimes detects
each data row of one table as its own single-row object. The table-title anchor band (60pt above
each bbox) still reaches the true title for the first couple of fragments, then scrolls out of
range and later fragments anchor on the previous fragment's *data* rows, misread as a header. Fix:
merge adjacent same-page table objects whose horizontal extent matches and whose vertical gap is
small before running anchor/header detection, so the whole statement is treated as one table.

**4. Two-column filings garble prose into nonsense.** JPMorgan and Goldman Sachs' body text is
genuinely two-column; naive text extraction clusters words by y-coordinate only, splicing
unrelated sentences from the left and right columns into one incoherent line
(`"...consolidated subsidiaries of Group Inc. ... changes to our segments as we continued to
narrow our 2025, December 31, 2024..."`). This affects a large fraction of these two filings' text
(86% of JPMorgan's chunks, 98% of Goldman's) and hits dense retrieval hardest (BM25 doesn't care
about word order). Fix: detect the column gutter (the widest word-free vertical band in the
middle third of the page) and extract each column separately, gated to just these two companies —
the same geometric signal fires elsewhere in the corpus (exhibit indices, signature blocks, wide
tables) where splitting would separate a row's label from its own figure, a different corruption
class. A numeric-density guard additionally declines the split if either resulting "column" is
mostly numeric — i.e. it's actually a wide table beside a paragraph, not two prose columns.

Validated with a full page-by-page diff against the pre-fix baseline across all 12 ingested
companies: zero unexplained changes outside the pages these three fixes were meant to touch.

**A fourth suspected issue (Known Issue #10, "empty anchor + numeric first row") turned out not to
be real** — a proxy metric flagged rollforward tables (which label rows by date, not by
year-column) as headerless, but the actual anchor band was correctly finding the header in every
case checked directly. Kept here as a reminder: verify a diagnosis against the actual pipeline
output, not a proxy metric, before spending a fix cycle on it.

**Still open, not started:** `find_tables()` occasionally misclassifies individual bulleted-list
items as tables on some pages (confirmed on one JPMorgan page), fragmenting the surrounding prose
into short word fragments. Found opportunistically while validating the two-column fix; scope and
corpus-wide prevalence unknown.

### The semantic anchor band

The 60pt text band directly above each table's bounding box is prepended to the table chunk as a
title line and excluded from prose extraction — not merely copied. `find_tables()` draws the bbox
below the column-label row, so for a financial statement the anchor band is the *only* place the
fiscal-year headers exist at all. Leaving the band in the prose pass as well produced a decoy
chunk per statement carrying the title and year headers but none of the figures — pure topic
words with no numeric dilution, which reliably outranked the table it named (0.72 cosine vs. the
real table's 0.50). Removing the duplicate dropped one company's chunk count from 693 to 652 with
no loss of real content.

Read at `y_tolerance=1`, not pdfplumber's default of 3 — a table title and an adjacent units note
~2pt apart interleave character-by-character at the default tolerance
(`CONSOLIDATED ST(AInT mEMilliEoNnsT)S OF CASH FLOWS`), which was initially mistaken for an OCR
artifact rather than a line-grouping parameter.

### Table splitting

Tables exceeding 800 characters are split at row boundaries. This is mandatory, not tunable: the
largest unsplit table in the corpus is 765 tokens and the embedding model truncates at 256, so
raising the limit to avoid splitting drops two-thirds of the table from the vector entirely — it
was tested at 2500 chars and the table dropped out of the top-50 results altogether. Every split
fragment repeats the table's detected header block (found by scanning for the first line carrying
a real figure and treating everything above it as title/columns) and overlaps one data row with
its neighbor, so no fragment loses its column labels.

---

## Retrieval architecture

### Hybrid retrieval

See "Dense embeddings cannot surface financial tables" above — hybrid (dense + BM25, fused by
RRF) is the retrieval mode this project settled on and the only one recommended for production
use; `mode="dense"`/`"bm25"` exist purely to isolate one leg for measurement.

### Small-to-big retrieval

Fragments are what's matched and ranked (they fit the embedding model's token limit), but
`retrieve()` expands a matched fragment back to its full parent — the whole table, or (as of the
k-widening change below) the whole prose column for two-column filings — and deduplicates by
parent identity so the same table doesn't fill multiple context slots. All four RAGAS metrics
improved when this was added over the baseline hybrid+hybrid-api pipeline: faithfulness +0.005,
answer_relevancy +0.079 (largest gain — the model now sees a complete financial statement instead
of a slice), context_precision +0.030, context_recall +0.009.

For two-column prose specifically, the parent is the **column**, not the whole page — extracting
each column as its own `Document` (rather than joining both into one string before chunking, as
the original two-column fix did) means a fragment's parent is always the coherent unit it belongs
to, not two unrelated column narratives concatenated together. This mirrors the same principle
table splitting already followed (parent = the whole table, never the whole page).

### Reranking

A cross-encoder (`ms-marco-MiniLM-L-6-v2`) rescores the top `rerank_pool=50` hybrid candidates
before truncating to `k`. Pool size was swept from 1 to a full ~3,500-chunk index on a proxy
metric: recall coverage plateaus around N≈50, precision around N≈300, and reranking the entire
corpus scores identically to N≈300 — the cross-encoder's per-pair score doesn't depend on pool
size, so once the pool contains the model's own global top-k nothing beyond that changes the
outcome. 50 sits at the recall knee and already captures nearly all the precision gain.

This was added specifically to address a regression the two-column fix introduced (see below) and
recovered JPMorgan's context metrics to roughly pre-regression levels. It did cause an aggregate
faithfulness drop (−0.088), concentrated on Amazon and ExxonMobil specifically — direct inspection
of the four worst-hit questions found the "worse" answer was never actually worse; every case
matched one of the two faithfulness failure patterns described above (a hedge scoring higher than
a real answer, or judge noise on a substantively unchanged answer). `rerank=True` is the default.

### k-widening and the two-column trade-off

Fixing the two-column garbling bug (above) was an unambiguous win on answer-facing metrics
(JPMorgan's answer_relevancy went from 0.0 on several questions — RAGAS's score for a visibly
garbled, off-topic answer — to 0.94–0.99 once the source text was coherent) but *cost* context
metrics for the same company (context_precision −0.14, context_recall −0.12). Mechanism, confirmed
by direct inspection: a page with a table sitting beside a narrative paragraph in two columns used
to garble into one chunk that — by luck — carried both the precise figures and enough narrative
language to rank in the top-8. Splitting it into two clean chunks (the whole point of the fix)
means retrieval now has to choose between them, and the narrative chunk (closer to the query's own
phrasing) often wins, dropping the table chunk with the actual figures out of the top-8 entirely.

Reranking (above) partially recovered this. The full recovery came from combining two changes,
tested together after a proxy sweep showed they weren't independent (both target the same
regression): **k: 8 → 20** (capped for latency, not because 20 was shown to be a technical
ceiling — an earlier proxy sweep found coverage still climbing past 20), and **extending
small-to-big to two-column prose** (above). Together, JPMorgan clears its pre-regression baseline
on *both* context metrics for the first time in this whole saga (context_precision 0.29 → 0.34,
context_recall 0.31 → 0.63), and every company's context_recall improved (Meta +0.02 to JPMorgan
+0.33) — k-widening is a universal lever, but it lands hardest combined with the prose fix exactly
where that fix was targeted. The cost is on context_precision elsewhere (Apple −0.03, Amazon
−0.09, Meta −0.10) — truncating at k=20 keeps more marginal post-rerank candidates, diluting
precision most on companies whose top-8 was already precision-heavy. Aggregate recall gained
roughly 4x what aggregate precision lost.

Measured latency cost, same company/questions, isolating just the k change: ~3.9s/question at k=8
→ ~6.5s/question at k=20 (~1.7x), mostly from small-to-big expansion making several context
chunks a full table or column instead of a short fragment. This is the expected trade the k≤20
ceiling was set to bound. `k=20` is the default.

---

## Fine-tuned embeddings

Goal: close the dense leg's remaining vocabulary gap — JPMorgan (0.0% dense figure coverage) and
ExxonMobil (11.4%) are nearly invisible to the base embedding model, and BM25 can't cover
domain-synonym gaps ("net sales" vs. "revenue") the way a better embedding model could.

**Method (GPL — Generative Pseudo-Labeling):** Claude generates figure-targeting questions for
table passages from six companies held out of the eval set (Microsoft, Netflix, Goldman Sachs,
Chevron, Johnson & Johnson, NVIDIA — chosen for sector overlap with the eval set's weakest spots,
e.g. Goldman for JPMorgan, Chevron for ExxonMobil), a cross-encoder filters low-quality pairs
(threshold 0.3), and `all-MiniLM-L6-v2` is fine-tuned with `MultipleNegativesRankingLoss` (5
epochs, batch size 32). Training and eval companies are kept disjoint specifically to avoid
passage-level leakage — training on an eval company's own passages would teach "this query →
this passage" for exactly what the benchmark tests, inflating the score without demonstrating
real generalization.

**Results, against the then-current hybrid+rerank+k20+small-to-big baseline:**

| | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| base embeddings, hybrid | 0.896 | 0.840 | 0.398 | 0.697 |
| fine-tuned, dense-only | 0.917 | 0.745 | 0.424 | 0.708 |
| **fine-tuned, hybrid** | 0.887 | 0.819 | **0.430** | **0.741** |

Fine-tuning improved both context metrics in hybrid mode (+0.032 precision, +0.044 recall over the
base model). Fine-tuned dense-only still trails fine-tuned hybrid — it narrowed the dense leg's
vocabulary gap, it didn't close it, so hybrid retrieval is still the right call regardless of
which embedding model sits underneath it.

**But the gain isn't demonstrably coming from where the training-company sector-matching was
aimed.** Per-company context_recall gains: Apple +0.11, Walmart +0.09, Amazon +0.08, Meta −0.03,
JPMorgan (Goldman-targeted) +0.01, ExxonMobil (Chevron-targeted) −0.01 (and ExxonMobil actually
lost 0.04 on context_precision). The largest gains landed on companies with no specific training
analog, while the two companies fine-tuning was explicitly built to help moved only marginally or
slightly backward. A plausible but unconfirmed explanation: four of the six training companies
were "breadth" picks rather than JPMorgan/ExxonMobil-targeted, so general financial-statement
vocabulary shared across most 10-Ks may be what the model actually learned, rather than the
specific sector vocabulary the pairing was designed around. This would need per-question error
analysis to confirm, not just the aggregate delta.

**Not promoted to the default.** Unlike reranking and k=20 — which had unambiguous aggregate *and*
per-company wins before being promoted — this result is mixed: real aggregate improvement on the
trustworthy metrics, but the mechanism it was built around isn't demonstrated, and the one company
weak enough to worry about most (ExxonMobil) moved backward on precision. `FINETUNED_MODEL_PATH`
remains opt-in; `ingest.py`/`retriever.py` default to base `all-MiniLM-L6-v2`.

---

## Eval run history (headline numbers)

Every run below shares the 48-question / 6-company benchmark and an isolated api judge unless
noted. Earlier runs used a cli judge that was later found to be reading this project's own
documentation (see "Never let `claude -p` run from the repo root" above) — those are omitted here
since they're superseded by clean reruns of the same comparisons; the conclusions they supported
(hybrid beats each leg individually) were independently reconfirmed on the clean judge.

| Milestone | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| v1 — dense only, k=5, unsplit tables | 0.804 | 0.408 | 0.299 | 0.295 |
| hybrid retrieval + split tables, k=8, clean judge | 0.865 | 0.624 | 0.388 | 0.511 |
| + small-to-big retrieval | 0.869 | 0.702 | 0.418 | 0.520 |
| + ingestion fixes (ruled tables, prose-as-table, row fragments) | 0.863 | 0.701 | 0.411 | 0.520 |
| + two-column de-splicing (JPMorgan/Goldman) | 0.905 | 0.669 | 0.386 | 0.501 |
| + cross-encoder reranking | 0.817 | 0.682 | 0.426 | 0.581 |
| + k=8→20, prose small-to-big — **current default** | 0.896 | 0.840 | 0.398 | 0.697 |
| + fine-tuned embeddings (hybrid, opt-in) | 0.887 | 0.819 | **0.430** | **0.741** |

Reading this table as a monotonic improvement curve would be a mistake — several rows include a
real regression on one axis that a later row fixed (the two-column fix traded answer quality for
context-metric precision/recall on JPMorgan specifically; reranking and k-widening bought most of
that back). The per-topic sections above have the actual mechanism for each step; this table is
an index into them, not a substitute for reading them before relying on a specific number.
