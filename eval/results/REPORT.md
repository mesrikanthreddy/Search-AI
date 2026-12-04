# REQ-001 eval report

Held-out set: 150 hand-written queries · corpus: `eval/corpus.json`

| System | Schema valid | Exact match | Execution match | Top-k Jaccard | p50 latency | p95 latency |
|---|---|---|---|---|---|---|
| base | 82.0% | 32.0% | 68.7% | 0.716 | 1645 ms | 2547 ms |
| finetuned | 92.0% | 53.3% | 82.7% | 0.844 | 584 ms | 782 ms |
| finetuned_run1 | 82.0% | 60.7% | 72.0% | 0.727 | 527 ms | 745 ms |
| rule | 100.0% | 97.3% | 98.0% | 0.980 | 0 ms | 0 ms |

## Error taxonomy (count of items; an item can have several tags)

| Tag | base | finetuned | finetuned_run1 | rule |
|---|---|---|---|---|
| extra_term | 4 | 29 | 7 | 0 |
| filename_error | 8 | 5 | 7 | 4 |
| invalid_json | 0 | 5 | 2 | 0 |
| missed_exclusion | 2 | 6 | 2 | 0 |
| missing_term | 37 | 14 | 10 | 0 |
| phrase_error | 33 | 8 | 4 | 0 |
| schema_invalid | 27 | 7 | 25 | 0 |
| top_k_error | 2 | 12 | 8 | 0 |
| unsupported_term | 0 | 26 | 9 | 0 |
| wrong_operator | 35 | 0 | 0 | 0 |
