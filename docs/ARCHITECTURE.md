# IDP Architecture — Pipeline & Scaling Logic

This describes the target pipeline for turning unstructured business
documents (any format, any industry, KB to TB scale) into something
searchable and eventually extractable. The current codebase implements
stages 1–2 fully and a simple version of 4–5; the rest is roadmap.

## The five stages (same for every business, every industry)

1. **Ingest** — accept a file/blob from wherever it comes from (upload
   today; later a watched folder, cloud bucket, email inbox, or API push).
   Detect format, hand off to the matching extractor. Implemented as a
   dispatch table (`backend/extractors.py`), not special-cased per source
   — adding a new source later means adding an adapter, not touching
   anything downstream.

2. **Normalize** — every format has its own noise (PDF headers/footers and
   column order, scanned pages needing OCR, spreadsheet cells, email
   quote-chains). Normalization's job is to reduce *any* format down to
   one common shape: clean plain text + a metadata bundle (source,
   upload time, owner/business, original format). Nothing downstream
   should need to know the original file type.

3. **Structure / segment** — currently pure size-based chunking (~600
   words, paragraph-aware — `backend/chunking.py`). The improvement worth
   making: detect structural cues first (headings, numbering, table
   boundaries, form fields) and only fall back to fixed-size splitting
   when no structure is present. One generic algorithm, no industry-
   specific rules — "detect structure if present" is correct whether the
   document is a contract or a maintenance log.

4. **Index** — where scale actually lives or dies. Today: recompute a
   TF-IDF matrix from every chunk on every query (`backend/tfidf.py`) —
   fine at hundreds of chunks, collapses long before terabytes. The fix
   is a persistent **inverted index** (term → list of chunk IDs), updated
   incrementally per upload instead of rebuilt from scratch, so query
   cost tracks the size of the matching subset, not the whole corpus.
   Still 100% hand-written algorithmic code — this is the classical
   search-engine data structure, not a third-party library doing the
   thinking.

5. **Retrieve** — tokenize the query identically to documents, look it up
   against the inverted index for a candidate set, score with
   cosine similarity (or a refinement like BM25 later), rank, return with
   provenance (source document + location).

## Scaling without becoming industry-specific or size-specific code

- **Storage tiers by volume, not by industry.** Small — one SQLite file
  (today). Larger — the inverted index becomes its own table in a real
  database. Largest — partitioned/sharded by business or time window.
  Document count/size decides this, never the industry.
- **Tenant isolation as a first-class field, not an afterthought.** Every
  document and index entry should carry a business/tenant id from
  ingestion onward, so one business's documents are structurally
  incapable of leaking into another's results as the shared index grows.
- **Industry differences live in the extractor layer, not the algorithm.**
  A hospital's records and a logistics company's manifests go through the
  same normalize → segment → index → retrieve pipeline. What differs is
  *what a "document" is shaped like* — absorbed by the extractor/segmenter
  (e.g. a spreadsheet extractor knows rows/columns; a contract segmenter
  knows numbered clauses). Ranking/indexing never needs to know the
  industry.

## Current build order

The next concrete step is replacing "recompute TF-IDF over everything on
every search" with the incremental inverted index (stage 4) — that's what
actually buys the KB→TB range. Everything else builds on top of it.
