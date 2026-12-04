# REQ-001 — Fine-tuned NL → Query-DSL translator

**Status:** Proposed · **Added:** 2026-12-03

## Summary

Users type natural-language search requests ("invoices from Acme that mention
late fees but not refunds"). A small open-weight LLM, fine-tuned with LoRA,
translates that into a **structured JSON query (the IDP Query DSL)**. The
existing deterministic engine executes the DSL. The model only ever emits a
*query*; it never generates answer text. That keeps the "nothing appears that
isn't on the page" guarantee from `DECISIONS.md` intact.

## Why

- Free-text TF-IDF can't express exclusion, exact phrases, or filename/date
  scoping. A DSL can, but users won't write JSON.
- Translating NL into a constrained, schema-checked format is the narrow, easy-to-evaluate kind of task where a fine-tuned small
  model beats prompting a general one on both cost and reliability.
- The output is checkable by machine (schema + execution), so quality can
  be measured objectively before and after fine-tuning.

## Scope

### Part A — Query DSL + deterministic executor (no ML, ships first)

```json
{
  "must":      ["late", "fee"],
  "should":    ["penalty"],
  "must_not":  ["refund"],
  "phrases":   ["net 30"],
  "filename":  "acme*",
  "top_k":     5
}
```

- Pydantic model `QueryDSL` with strict validation (unknown keys rejected,
  `top_k` 1–50, glob-only `filename`).
- Executor: filter chunks by `filename`, `must`, `must_not`, and `phrases`, then
  rank the survivors with the existing TF-IDF over `must + should`.
- New endpoint `POST /api/search/dsl`; existing `/api/search` unchanged.
- Unit tests for each operator. This is also the project's first test suite.

### Part B — Fine-tuned translator

| Item | Choice |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct (Apache-2.0); fallback Llama-3.2-1B-Instruct |
| Method | LoRA SFT (rank 16, attention + MLP projections) |
| Training runtime | Local Apple-Silicon via `mlx-lm` LoRA (no cloud/API spend); Colab/GPU optional |
| Serving | `POST /api/search/nl` (`backend/translator.py`); model configured via `IDP_TRANSLATOR_MODEL` / `IDP_TRANSLATOR_ADAPTER` |
| Guardrail | Output must parse + validate as `QueryDSL`; on failure retry once with the validation error fed back, else fall back to keyword search (response says `mode: keyword_fallback`) |

**Training data**
- Synthetic pairs generated deterministically by templates over the real
  corpus vocabulary (sample terms/phrases/filenames → render DSL → render
  several NL paraphrase templates). Target ~3–5k pairs.
- Hand-written, **held-out** eval set of ~150 NL queries with gold DSL,
  written independently of the templates (to catch template overfitting).
- Split: train/val from synthetic; eval set never seen in training.

**Evaluation (run on base-prompted vs. fine-tuned vs. rule-based baseline)**
1. **Schema validity rate:** % of outputs that parse and validate.
2. **Exact match:** normalized DSL equals the gold DSL.
3. **Execution match** (the primary metric): the result set from the generated
   DSL equals the result set from the gold DSL (also report top-k Jaccard). It
   counts different-but-equivalent queries as correct.
4. **Error taxonomy:** missed exclusions, hallucinated terms (terms not in the NL
   input), wrong operator, wrong filename scope.
5. Latency p50/p95 on CPU/Apple Silicon.

The eval harness lives in `eval/`, is fully reproducible from a fixed seed, and
writes a markdown report comparing all three systems.

## Acceptance criteria

- [x] Part A built with operator unit tests passing (27 tests, 2026-12-03); not yet merged.
- [x] Eval harness and held-out set committed; baseline numbers recorded (`eval/README.md`, run 1).
- [ ] Fine-tuned model: ≥ 98% schema validity and execution match clearly
      above the prompted base model on the held-out set (exact target set
      after the baseline run).
- [x] Invalid model output never reaches the executor (fallback path tested: `backend/tests/test_translator.py`).
- [x] `DECISIONS.md` updated (see the "Scoped exception" entry).

## Out of scope

- Generating answers or summaries from documents.
- Hosted LLM APIs, and anything that spends API credits.
- Field extraction (separate roadmap item in `DECISIONS.md`).
