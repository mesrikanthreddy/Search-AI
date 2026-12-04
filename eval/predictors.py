"""Systems under test. Each predictor maps NL -> raw string output.

The harness, not the predictor, is responsible for parsing and validating,
so all systems are scored by the same code path.
"""

import json
import re
from typing import Optional

from common import chat_messages  # sets sys.path
import tfidf  # noqa: E402
from translator import MLXGenerate  # noqa: E402

# ---------------------------------------------------------------------------
# Rule-based baseline (no ML): a hand-written reading of the SYSTEM_PROMPT rules.
# ---------------------------------------------------------------------------

_FILLER = {
    "find", "show", "me", "search", "look", "give", "get", "anything", "stuff", "info",
    "documents", "document", "files", "file", "results", "result", "hits", "text",
    "passages", "chunks", "content", "entries", "sections", "records", "items", "word",
    "phrase", "exact", "exactly", "only", "both", "but", "and", "or", "what", "do", "we",
    "have", "that", "just", "single", "best", "match", "top", "first", "must", "the",
    "up", "pdfs", "pdf", "txt", "name", "named", "whose",
}
_MUST = {"mention", "mentions", "mentioning", "contain", "contains", "containing", "with", "include", "includes"}
_NOT = {"not", "no", "without", "excluding", "except"}
_SHOULD = {"about", "on", "regarding", "for"}
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10, "dozen": 12}
_QUOTE_RE = re.compile(r"[\"“”]([^\"“”]+)[\"“”]")
_NUM = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a dozen)"


def _num(tok: str) -> int:
    tok = tok.replace("a ", "")
    return int(tok) if tok.isdigit() else _NUMBER_WORDS[tok]


def _take(pattern: str, s: str):
    m = re.search(pattern, s, re.IGNORECASE)
    if not m:
        return None, s
    return m, s[: m.start()] + " " + s[m.end():]


def rule_based(nl: str) -> str:
    s = nl
    dsl: dict = {"must": [], "should": [], "must_not": [], "phrases": []}

    dsl["phrases"] = [p.strip().lower() for p in _QUOTE_RE.findall(s)]
    s = _QUOTE_RE.sub(" ", s)

    for pat in (rf"\b(?:top|first|up to|best)\s+{_NUM}\b", rf"\b{_NUM}\s+(?:results?|hits)\b",
                rf"\bgive me\s+{_NUM}\b"):
        m, s2 = _take(pat, s)
        if m:
            dsl["top_k"], s = _num(m.group(1).lower()), s2
            break
    else:
        m, s2 = _take(r"\b(best match|top result|one result|single best result|best \w+ result)\b", s)
        if m:
            dsl["top_k"], s = 1, s2

    file_patterns = [
        (r"\bfiles? with (\S+) in the name\b", lambda m: f"*{m.group(1)}*"),
        (r"\bwhose name contains (\S+)", lambda m: f"*{m.group(1)}*"),
        (r"\bfiles? (?:starting|beginning) with (\S+)", lambda m: f"{m.group(1)}*"),
        (r"\b(?:documents?|files?) named (\S+)", lambda m: f"{m.group(1)}*"),
        (r"\bfiles? ending in \.?(\w+)", lambda m: f"*.{m.group(1)}"),
        (r"\b(\w+) (?:pdfs|pdf files?)\b", lambda m: f"{m.group(1)}*.pdf" if m.group(1).lower() not in _FILLER | _MUST | _SHOULD | _NOT else None),
        (r"\b(\w+) (?:txt|text) files?\b", lambda m: f"{m.group(1)}*.txt" if m.group(1).lower() not in _FILLER | _MUST | _SHOULD | _NOT else None),
        (r"\b(?:pdfs|pdf files?|pdf result)\b", lambda m: "*.pdf"),
        (r"\b(?:txt|text) (?:files?|results?)\b|\btxt\b", lambda m: "*.txt"),
        (r"\b(\w+) files?\b", lambda m: f"{m.group(1)}*" if m.group(1).lower() not in _FILLER | _MUST | _SHOULD | _NOT | {"in", "the"} else None),
    ]
    for pat, build in file_patterns:
        for m in re.finditer(pat, s, re.IGNORECASE):
            glob = build(m)
            if glob:
                dsl["filename"] = glob.lower()
                s = s[: m.start()] + " " + s[m.end():]
                break
        if "filename" in dsl:
            break

    s = re.sub(r"\bleaving out\b", " excluding ", s, flags=re.IGNORECASE)
    mode = "should"
    for raw in re.findall(r"[A-Za-z0-9_\-]+", s):
        w = raw.lower()
        if w in _MUST:
            mode = "must"
        elif w in _NOT:
            mode = "must_not"
        elif w in _SHOULD:
            mode = "should" if mode != "must_not" else mode
        elif w in _FILLER:
            continue
        else:
            for tok in tfidf.tokenize(w):
                if tok not in dsl[mode]:
                    dsl[mode].append(tok)

    return json.dumps({k: v for k, v in dsl.items() if v not in ([], None)})


# ---------------------------------------------------------------------------
# MLX models (prompted base, or base + LoRA adapter)
# ---------------------------------------------------------------------------

class MLXPredictor:
    """Same model code path as the API (translator.MLXGenerate), with optional few-shot examples."""

    def __init__(self, model: str, adapter: Optional[str] = None, fewshot: bool = False):
        self.generate = MLXGenerate(model, adapter=adapter)
        self.fewshot = fewshot

    def __call__(self, nl: str) -> str:
        return self.generate(chat_messages(nl, fewshot=self.fewshot))


def build(system: str, model: Optional[str] = None, adapter: Optional[str] = None):
    if system == "rule":
        return rule_based
    if system == "base":
        return MLXPredictor(model, fewshot=True)
    if system == "finetuned":
        if not adapter:
            raise SystemExit("--adapter is required for the finetuned system")
        return MLXPredictor(model, adapter=adapter, fewshot=False)
    raise SystemExit(f"unknown system {system!r}")
