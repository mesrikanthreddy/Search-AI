"""REQ-001 eval harness.

    python eval/run_eval.py --check                       # validate held-out gold
    python eval/run_eval.py --system rule
    python eval/run_eval.py --system base --model Qwen/Qwen2.5-1.5B-Instruct
    python eval/run_eval.py --system finetuned --model ... --adapter eval/adapters/...
    python eval/run_eval.py --report                      # markdown comparison

Per-item records go to eval/results/<name>.jsonl and a summary to
eval/results/<name>.summary.json. Everything is deterministic: fixed corpus,
fixed held-out set, greedy decoding.
"""

import argparse
import json
import statistics
import time

from common import EVAL_DIR, canonical, load_corpus_rows, load_heldout  # sets sys.path
import tfidf  # noqa: E402
from query_dsl import QueryDSL, execute  # noqa: E402
from translator import InvalidJSON, parse_and_validate  # noqa: E402

RESULTS_DIR = EVAL_DIR / "results"
TERM_LISTS = ("must", "should", "must_not")


def result_keys(dsl: QueryDSL, rows) -> set:
    return {(r["document_id"], r["chunk_text"]) for r in execute(dsl, rows)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def error_tags(nl: str, gold: dict, pred: dict) -> list:
    tags = []
    nl_tokens = set(tfidf.tokenize(nl))
    gold_loc = {t: k for k in TERM_LISTS for t in gold[k]}
    pred_loc = {t: k for k in TERM_LISTS for t in pred[k]}

    if set(gold["must_not"]) - set(pred["must_not"]):
        tags.append("missed_exclusion")
    if any(t in pred_loc and pred_loc[t] != k for t, k in gold_loc.items()):
        tags.append("wrong_operator")
    if any(t not in pred_loc for t in gold_loc):
        tags.append("missing_term")
    extra = [t for t in pred_loc if t not in gold_loc]
    if any(t not in nl_tokens for t in extra):
        tags.append("unsupported_term")  # hallucinated: not in the request at all
    if any(t in nl_tokens for t in extra):
        tags.append("extra_term")
    if pred["phrases"] != gold["phrases"]:
        tags.append("phrase_error")
    if pred["filename"] != gold["filename"]:
        tags.append("filename_error")
    if pred["top_k"] != gold["top_k"]:
        tags.append("top_k_error")
    return tags


def check_gold() -> None:
    rows = load_corpus_rows()
    items = load_heldout()
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    empty = []
    for it in items:
        dsl = QueryDSL(**it["gold"])  # raises on invalid gold
        if not result_keys(dsl, rows):
            empty.append(it["id"])
    print(f"{len(items)} gold queries valid over {len(rows)} corpus chunks.")
    print(f"{len(empty)} return no results (still scored; empty==empty counts as execution match): {empty}")


def run(name: str, predictor, limit=None) -> dict:
    rows = load_corpus_rows()
    items = load_heldout()[:limit] if limit else load_heldout()
    RESULTS_DIR.mkdir(exist_ok=True)
    records = []

    for it in items:
        gold_dsl = QueryDSL(**it["gold"])
        gold_c = canonical(gold_dsl)
        rec = {"id": it["id"], "nl": it["nl"], "gold": gold_c}

        t0 = time.perf_counter()
        raw = predictor(it["nl"])
        rec["latency_s"] = time.perf_counter() - t0
        rec["raw"] = raw

        try:
            pred_dsl = parse_and_validate(raw)
        except ValueError as e:  # InvalidJSON or InvalidQuery
            tag = "invalid_json" if isinstance(e, InvalidJSON) else "schema_invalid"
            rec.update(valid=False, exact=False, exec_match=False, jaccard=0.0, errors=[tag], detail=str(e))
            records.append(rec)
            continue

        pred_c = canonical(pred_dsl)
        gold_keys, pred_keys = result_keys(gold_dsl, rows), result_keys(pred_dsl, rows)
        exact = pred_c == gold_c
        rec.update(
            pred=pred_c,
            valid=True,
            exact=exact,
            exec_match=gold_keys == pred_keys,
            jaccard=jaccard(gold_keys, pred_keys),
            errors=[] if exact else error_tags(it["nl"], gold_c, pred_c),
        )
        records.append(rec)

    with open(RESULTS_DIR / f"{name}.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    summary = summarize(name, records)
    (RESULTS_DIR / f"{name}.summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarize(name: str, records: list) -> dict:
    n = len(records)
    lat = sorted(r["latency_s"] for r in records)
    errors: dict = {}
    for r in records:
        for e in r["errors"]:
            errors[e] = errors.get(e, 0) + 1
    return {
        "system": name,
        "n": n,
        "schema_validity": sum(r["valid"] for r in records) / n,
        "exact_match": sum(r["exact"] for r in records) / n,
        "execution_match": sum(r["exec_match"] for r in records) / n,
        "mean_topk_jaccard": statistics.fmean(r["jaccard"] for r in records),
        "latency_p50_s": lat[n // 2],
        "latency_p95_s": lat[min(n - 1, int(n * 0.95))],
        "errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])),
    }


def report() -> str:
    summaries = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("*.summary.json"))]
    if not summaries:
        raise SystemExit("no results yet; run --system first")
    lines = [
        "# REQ-001 eval report",
        "",
        f"Held-out set: {summaries[0]['n']} hand-written queries · corpus: `eval/corpus.json`",
        "",
        "| System | Schema valid | Exact match | Execution match | Top-k Jaccard | p50 latency | p95 latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['system']} | {s['schema_validity']:.1%} | {s['exact_match']:.1%} | "
            f"{s['execution_match']:.1%} | {s['mean_topk_jaccard']:.3f} | "
            f"{s['latency_p50_s'] * 1000:.0f} ms | {s['latency_p95_s'] * 1000:.0f} ms |"
        )
    lines += ["", "## Error taxonomy (count of items; an item can have several tags)", ""]
    tags = sorted({t for s in summaries for t in s["errors"]})
    lines.append("| Tag | " + " | ".join(s["system"] for s in summaries) + " |")
    lines.append("|---|" + "---|" * len(summaries))
    for t in tags:
        lines.append(f"| {t} | " + " | ".join(str(s["errors"].get(t, 0)) for s in summaries) + " |")
    md = "\n".join(lines) + "\n"
    (RESULTS_DIR / "REPORT.md").write_text(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--system", choices=["rule", "base", "finetuned"])
    ap.add_argument("--name", help="result file name (defaults to --system)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    if args.check:
        check_gold()
    elif args.report:
        print(report())
    elif args.system:
        from predictors import build

        summary = run(args.name or args.system, build(args.system, args.model, args.adapter), args.limit)
        print(json.dumps(summary, indent=2))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
