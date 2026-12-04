"""Shared pieces for the REQ-001 eval harness and training-data generator.

Every system under test (rule-based, prompted base model, fine-tuned model)
gets the same SYSTEM_PROMPT, which states the NL -> DSL conventions the
gold labels follow. That keeps the comparison about the model, not the
instructions.
"""

import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(ROOT / "backend"))

from chunking import chunk_text  # noqa: E402
from query_dsl import QueryDSL  # noqa: E402
from translator import SYSTEM_PROMPT  # noqa: E402  (single source of truth)

DEFAULT_TOP_K = QueryDSL.model_fields["top_k"].default
KEY_ORDER = ("must", "should", "must_not", "phrases", "filename", "top_k")


# Hand-written few-shot examples for the *prompted base model* only. They use
# vocabulary outside the eval corpus so they cannot leak held-out answers.
FEWSHOT: List[Tuple[str, dict]] = [
    ("anything about onboarding checklists", {"should": ["onboarding", "checklists"]}),
    ("documents mentioning both audit and vendor", {"must": ["audit", "vendor"]}),
    ("pricing without wholesale", {"should": ["pricing"], "must_not": ["wholesale"]}),
    ("the phrase \"service level\" in pdfs", {"phrases": ["service level"], "filename": "*.pdf"}),
    ("zenith files mentioning renewal but not penalty, top 2",
     {"must": ["renewal"], "must_not": ["penalty"], "filename": "zenith*", "top_k": 2}),
    ("files with contract in the name about indemnity", {"should": ["indemnity"], "filename": "*contract*"}),
    ("best match for \"purchase order\" mentioning approval",
     {"must": ["approval"], "phrases": ["purchase order"], "top_k": 1}),
    ("payroll or bonus in text files, excluding interns",
     {"should": ["payroll", "bonus"], "must_not": ["interns"], "filename": "*.txt"}),
]


def to_compact(dsl: dict) -> str:
    """Canonical compact JSON used as the training target."""
    out = {}
    for key in KEY_ORDER:
        val = dsl.get(key)
        if val in (None, [], ""):
            continue
        if key == "top_k" and val == DEFAULT_TOP_K:
            continue
        out[key] = val
    return json.dumps(out, separators=(", ", ": "))


def canonical(dsl: QueryDSL) -> dict:
    """Order-insensitive normal form for exact-match comparison."""
    d = dsl.model_dump()
    for key in ("must", "should", "must_not", "phrases"):
        d[key] = sorted(d[key])
    d["filename"] = d["filename"].lower() if d["filename"] else None
    return d


def load_corpus_rows() -> List[Tuple[int, str, str]]:
    docs = json.loads((EVAL_DIR / "corpus.json").read_text())
    rows = []
    for doc_id, doc in enumerate(docs, start=1):
        for chunk in chunk_text(doc["text"]):
            rows.append((doc_id, doc["filename"], chunk))
    return rows


def load_heldout(path: Optional[Path] = None) -> List[dict]:
    path = path or EVAL_DIR / "heldout.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def chat_messages(nl: str, fewshot: bool) -> List[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if fewshot:
        for q, dsl in FEWSHOT:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": to_compact(dsl)})
    messages.append({"role": "user", "content": nl})
    return messages
