# REQ-001 eval + fine-tuning pilot

Natural-language request → IDP Query DSL (`backend/query_dsl.py`). See
`docs/REQ-001-finetuned-query-dsl.md` for the goal and acceptance criteria.

| File | What it is |
|---|---|
| `corpus.json` | Fixed 16-document eval corpus (fictional companies) |
| `heldout.jsonl` | Tier A: 150 hand-written NL queries with gold DSL. Never used for training. |
| `common.py` | Shared system prompt (the NL→DSL conventions), canonicalization, corpus loading |
| `predictors.py` | Systems under test: `rule` (no ML), `base` (prompted + 8 few-shot), `finetuned` (LoRA) |
| `run_eval.py` | Harness: schema validity, exact match, execution match, top-k Jaccard, error taxonomy, latency |
| `gen_train.py` | Seeded synthetic training data (DSL sampled first, then rendered to NL) |
| `lora_config.yaml` | mlx-lm LoRA config |

```bash
uv venv --python 3.12 eval/.venv && uv pip install --python eval/.venv/bin/python -r eval/requirements.txt
PY=eval/.venv/bin/python
$PY eval/run_eval.py --check                 # gold queries validate against the real schema
$PY eval/gen_train.py                        # -> eval/data/{train,valid}.jsonl (seed 42)
$PY eval/run_eval.py --system rule
$PY eval/run_eval.py --system base
$PY -m mlx_lm lora --config eval/lora_config.yaml
$PY eval/run_eval.py --system finetuned --adapter eval/adapters/qwen2.5-1.5b-dsl
$PY eval/run_eval.py --report                # -> eval/results/REPORT.md
```

**Execution match** is the primary metric: the generated query and the gold
query return the same result set on the eval corpus. That counts
different-but-equivalent queries (e.g. a redundant `should` term) as correct.

**Known limitation:** Tier A was written by the same author as the rules and
the rule baseline, so it closely follows the conventions (the rule baseline
scores ~97% on it). Tier B, written independently by someone who hasn't seen
the rules or the training templates, is the real generalization test.

## Iteration log

### Run 1 (2026-12-03): LoRA on Qwen2.5-1.5B-Instruct

Config as in `lora_config.yaml` (rank 16, top 16 layers, 1200 iters, batch 1,
grad accumulation 2, max_seq_length 640). Val loss 1.83 -> 0.062.

| System | Schema valid | Exact match | Execution match | p50 latency |
|---|---|---|---|---|
| base (8-shot prompt) | 82.0% | 32.0% | 68.7% | 1645 ms |
| finetuned | 82.0% | 60.7% | 72.0% | 527 ms |
| rule | 100.0% | 97.3% | 98.0% | 0 ms |

**Diagnosis:** all 25 schema-invalid fine-tuned outputs put a multi-word
noun phrase in a term list (`"early payment discount"` -> `{"should":
["early payment discount"]}`), which `QueryDSL` rejects. None of the 4,000
synthetic training examples contains an unquoted compound noun phrase that has
to be split into single-word terms, because `gen_train.py` only joins
single words with "and", "or" and commas. This is a data-coverage gap, not a
hyperparameter problem (val loss is already low). Next: add compound
noun-phrase templates to `gen_train.py`, regenerate, retrain, re-evaluate.

Note: `max_seq_length` must stay above the longest example (637 tokens with
the current system prompt). At 512 the prompt alone is truncated and no
answer tokens remain to train on.

### Run 2 (2026-12-03): compound-term data fix

`gen_train.py` now turns one term slot into an unquoted multi-word noun phrase
in 35% of examples, with the target split into single-word terms
(`"skip hiring plan"` -> `must_not: ["hiring", "plan"]`). The quoted `PHRASES`
are reused unquoted, so the same words appear both ways and the quotes decide.
Any compound whose words occur in a held-out query (plurals folded) is dropped
from the pool (dropped: `renewal notice`, `fuel surcharge`).

**Run 2a (discarded): the resume bug.** The Metal watchdog crashed training five
times, and every resume spiked the loss (val 0.18 -> 0.98 after a resume at iter
950). `train.sh` restores adapter weights but not Adam state, and the fresh
optimizer's full-size first steps knocked the trained adapter off course. Final
val loss 0.544, exact match 4.0%. Fix: `lr_schedule` warms the LR up from 1e-6
over 25 optimizer steps at the start of every attempt.

**Run 2b:** same data, with warmup. Two crashes, both resumed cleanly (val loss
0.150 -> 0.097 -> 0.070).

| System | Schema valid | Exact match | Execution match | p50 latency |
|---|---|---|---|---|
| finetuned run 1 | 82.0% | 60.7% | 72.0% | 527 ms |
| **finetuned run 2b** | **92.0%** | 53.3% | **82.7%** | 584 ms |

- The target fix worked: of run 1's 25 multi-word-term failures, 23 are now
  valid queries and 21 return the gold result set.
- New failure: on the 71 held-out queries whose gold has no `should`, the model
  invents a `should` list in 45 (run 1: 11), e.g. `"documents containing
  passwords"` -> `"should": ["policies", "data", ...]`. It sometimes puts the
  filename glob in `should` too. The training data is skewed this way: only 95
  of 4,000 examples are must-only, against 20 of 150 held-out queries. That skew
  was already in run 1, so part of the jump may be run-to-run variance; repeat
  runs would separate the two.

Next: rebalance `gen_one` so must-only and must + must_not examples are common,
then retrain.
