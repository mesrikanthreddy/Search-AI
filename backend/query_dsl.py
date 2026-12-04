"""IDP Query DSL: a structured, validated search query and its deterministic executor.

The DSL is the contract between whatever produces a query (a person, a UI
form, or the fine-tuned NL translator from REQ-001) and the search engine.
Validation is deliberately strict: anything a translator model might get
subtly wrong (unknown keys, stopword-only terms, multi-word "terms",
contradictory include/exclude) is rejected here, so it never reaches the
executor.

Semantics:
- ``must``      every term must appear in the chunk (AND).
- ``should``    optional terms; they only affect ranking.
- ``must_not``  no term may appear in the chunk.
- ``phrases``   every phrase must appear verbatim (case-insensitive,
                whitespace-insensitive) in the chunk.
- ``filename``  case-insensitive shell glob on the document filename.
- ``top_k``     maximum number of results (1-50).

Survivors are ranked by TF-IDF cosine similarity against
``must + should + phrase tokens``, with IDF computed over the whole corpus
so scores match the existing ``/api/search`` scale.
"""

import re
from fnmatch import fnmatchcase
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import tfidf

MAX_TERMS = 20
MAX_PHRASES = 10
MAX_TERM_LEN = 64
MAX_PHRASE_LEN = 200
MAX_FILENAME_LEN = 255


def _normalize_term(raw: str) -> str:
    tokens = tfidf.tokenize(raw)
    if len(tokens) == 0:
        raise ValueError(f"term {raw!r} has no searchable content (empty, too short, or a stopword)")
    if len(tokens) > 1:
        raise ValueError(f"term {raw!r} contains multiple words; put it in 'phrases' instead")
    return tokens[0]


def _normalize_terms(values: List[str]) -> List[str]:
    seen: List[str] = []
    for raw in values:
        if len(raw) > MAX_TERM_LEN:
            raise ValueError(f"term exceeds {MAX_TERM_LEN} characters")
        term = _normalize_term(raw)
        if term not in seen:
            seen.append(term)
    return seen


class QueryDSL(BaseModel):
    model_config = ConfigDict(extra="forbid")

    must: List[str] = Field(default_factory=list, max_length=MAX_TERMS)
    should: List[str] = Field(default_factory=list, max_length=MAX_TERMS)
    must_not: List[str] = Field(default_factory=list, max_length=MAX_TERMS)
    phrases: List[str] = Field(default_factory=list, max_length=MAX_PHRASES)
    filename: Optional[str] = Field(default=None, min_length=1, max_length=MAX_FILENAME_LEN)
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("must", "should", "must_not")
    @classmethod
    def _terms(cls, values: List[str]) -> List[str]:
        return _normalize_terms(values)

    @field_validator("phrases")
    @classmethod
    def _phrases(cls, values: List[str]) -> List[str]:
        out: List[str] = []
        for raw in values:
            if len(raw) > MAX_PHRASE_LEN:
                raise ValueError(f"phrase exceeds {MAX_PHRASE_LEN} characters")
            phrase = " ".join(raw.lower().split())
            if not tfidf.tokenize(phrase):
                raise ValueError(f"phrase {raw!r} has no searchable content")
            if phrase not in out:
                out.append(phrase)
        return out

    @model_validator(mode="after")
    def _consistency(self) -> "QueryDSL":
        if not (self.must or self.should or self.phrases):
            raise ValueError("query needs at least one of 'must', 'should', or 'phrases'")
        conflict = set(self.must_not) & (set(self.must) | set(self.should))
        if conflict:
            raise ValueError(f"terms both required/preferred and excluded: {sorted(conflict)}")
        # 'should' terms already in 'must' are redundant; drop them for a canonical form.
        self.should = [t for t in self.should if t not in self.must]
        return self


def _phrase_pattern(phrase: str) -> "re.Pattern[str]":
    words = [re.escape(w) for w in phrase.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.IGNORECASE)


def _passes_filters(
    dsl: QueryDSL,
    filename: str,
    text: str,
    token_set: set,
    phrase_patterns: List["re.Pattern[str]"],
) -> bool:
    if dsl.filename is not None and not fnmatchcase(filename.lower(), dsl.filename.lower()):
        return False
    if any(t not in token_set for t in dsl.must):
        return False
    if any(t in token_set for t in dsl.must_not):
        return False
    if any(p.search(text) is None for p in phrase_patterns):
        return False
    return True


def ranking_terms(dsl: QueryDSL) -> List[str]:
    terms: List[str] = list(dsl.must) + list(dsl.should)
    for phrase in dsl.phrases:
        terms.extend(tfidf.tokenize(phrase))
    return terms


def execute(dsl: QueryDSL, rows: List[Tuple[int, str, str]]) -> List[dict]:
    """Run a validated query over (document_id, filename, chunk_text) rows.

    Returns result dicts ordered by descending score (ties keep corpus order).
    """
    if not rows:
        return []

    index = tfidf.build_index([r[2] for r in rows])
    query_tokens = ranking_terms(dsl)
    scores = index.score(query_tokens)

    phrase_patterns = [_phrase_pattern(p) for p in dsl.phrases]
    query_token_set = set(query_tokens)

    candidates = []
    for idx, (document_id, filename, text) in enumerate(rows):
        token_set = set(index.token_lists[idx])
        if not _passes_filters(dsl, filename, text, token_set, phrase_patterns):
            continue
        score = float(scores[idx])
        if score <= 0:
            continue
        candidates.append((score, idx, document_id, filename, text, token_set))

    candidates.sort(key=lambda c: (-c[0], c[1]))

    return [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_text": text,
            "score": score,
            "matched_terms": sorted(query_token_set & token_set),
        }
        for score, _, document_id, filename, text, token_set in candidates[: dsl.top_k]
    ]
