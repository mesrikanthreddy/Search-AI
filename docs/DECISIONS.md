# Key Decisions & Rationale

Architectural decisions made this session, and why — so the reasoning
survives beyond chat history.

## No generative AI / LLMs in the core engine

**Decision:** the search/extraction engine is hand-written, deterministic
algorithmic code (TF-IDF + cosine similarity today; rule-based/heuristic
extraction next). No OpenAI, no LangChain/LlamaIndex/LangGraph/CrewAI
orchestration, no LLM or vision-language model in the critical path.

**Why:**
- **Determinism** — enterprise/compliance clients (finance, legal,
  healthcare) need to be able to guarantee the system cannot hallucinate
  a number or invent text that isn't physically on the page. A generative
  model can't offer that guarantee; discriminative/rule-based logic can.
- **Cost economics at scale** — token-metered APIs and GPU-hosted models
  price by volume processed. That's the opposite of viable at the KB→TB
  range this product targets: cost per document should trend toward zero
  as volume grows, not scale linearly (or worse) with it. A CPU-only,
  fixed-infrastructure engine gets cheaper per document as it scales;
  an LLM-based one gets more expensive.
- **Ownership** — the proprietary value is in algorithmic logic that can
  be reasoned about, debugged, and improved directly, not in prompt
  engineering around someone else's model.

This does **not** mean "avoid all machine learning forever" — it means
avoid *generative* models specifically. Discriminative/perception models
(OCR, layout detection) are a different category: bounded output,
no hallucination risk, and evaluated separately below.

## Search vs. extraction — two different capabilities

**Decision:** treat "find documents that mention X" (search, built today)
and "pull structured fields out of a specific document" (extraction,
roadmap) as separate subsystems, not one pipeline.

**Why:** they have different data flows. Search ranks existing text;
extraction produces new structured output against a schema (e.g.
vendor/subtotal/tax/total for an invoice) and needs validation logic
search doesn't. Conflating them makes both harder to build correctly.

## Extraction build order: rules and templates before deep learning models

**Decision:** when building field extraction, sequence it as:

1. **Rule-based extraction** — keyword anchor → spatial/proximity
   heuristic → regex format check (e.g. find "Total", look at the
   text immediately right/below it, validate against a currency
   pattern). Pure Python, zero ML dependency.
2. **Mathematical cross-check validation** — e.g. verify
   `subtotal + tax == total` via a Pydantic validator. Deterministic,
   catches real extraction errors, triggers human review on mismatch.
3. **OCR fallback (Tesseract)** — for scanned/image-only documents where
   there's no text layer at all (the current gap: a valid PDF with zero
   extractable text currently fails cleanly rather than being OCR'd).
   Deterministic perception — misreads characters, never invents meaning.
4. **Coordinate/template router** — for recurring client document layouts,
   map a fingerprint to known pixel coordinates for 100% deterministic
   extraction once a template is registered. Pure code + a lookup table.
5. **Discriminative deep learning (LayoutLMv3 / Donut) — deferred.**
   Only worth adopting once there's a real, labeled document set from an
   actual client/industry that rules and templates can't handle. Off-the-
   shelf checkpoints don't know what "Total" means on a specific client's
   layout without fine-tuning — that's a real data + model-ops investment,
   not a `pip install`, and shouldn't gate the MVP.

**Why this order:** steps 1–4 are cheap, deterministic, ship immediately,
and already cover most real-world structured-document cases (a large
share of enterprise IDP demand is "recurring layouts from known senders,"
which templates solve perfectly). Step 5 is reserved for the residual
hard cases once there's evidence it's needed.

## Cost-effective pattern for any future AI layer

If/when any AI-based enrichment (summarization, classification, semantic
search) is added later, it should only ever run on the small top-k result
set the deterministic engine already produced — never over the full
corpus. Cost then scales with *query volume on a filtered subset*, not
with *total data stored*, which is what makes the economics viable at
terabyte scale.

## Scoped exception: fine-tuned model for query translation only (REQ-001)

**Decision (2026-12-03):** allow one small, self-hosted, LoRA-fine-tuned
open-weight model whose *only* job is translating a natural-language search
request into the structured Query DSL (`docs/REQ-001-finetuned-query-dsl.md`).

**Why this doesn't break the no-generative-AI rule:** the model produces a
*query*, not content. Its output is schema-validated before execution, and
every result still comes from the deterministic engine, so no text reaches the
user that isn't on the page. It runs locally (no per-token API cost), and
invalid output falls back to plain keyword search.

## Known infrastructure gotcha (this environment)

Port `8000` is permanently held by an unrelated local service
("KShield Engine", launchd-managed). The backend's default port is
`8001` for this reason — see `README.md`.
