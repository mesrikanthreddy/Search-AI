"""NL -> Query DSL translation with a validation guardrail (REQ-001).

The model only ever proposes a query. Its output must parse as JSON and
validate as QueryDSL before anything executes it; on failure we retry once
with the validation error fed back, then give up so the caller can fall
back to plain keyword search.

The model backend is optional and loaded lazily: set IDP_TRANSLATOR_MODEL
(and IDP_TRANSLATOR_ADAPTER for the LoRA adapter) in an environment that has
mlx-lm installed. Without it, get_translator() returns None.
"""

import json
import os
from functools import lru_cache
from typing import Callable, List, Optional, Tuple

from pydantic import ValidationError

from query_dsl import QueryDSL

SYSTEM_PROMPT = """You translate a document-search request into a JSON query. Output exactly one JSON object and nothing else.

Keys (omit empty ones; omit top_k when it is 5):
- "must": words every result must contain
- "should": optional words that only improve ranking
- "must_not": words no result may contain
- "phrases": exact multi-word phrases, lowercase
- "filename": a glob on the file name
- "top_k": number of results, 1-50

Rules:
1. Terms are single lowercase words copied from the request in the same form: no stemming, no synonyms, never a word that is not in the request.
2. Topic words (a bare list, or after words like "about", "on", "regarding", "for", "related to", or joined by "or") go in "should".
3. Words after requirement words like "mention", "mentioning", "contain", "containing", "with", "include", "referencing" go in "must".
4. Words after exclusion words like "not", "no", "without", "excluding", "except", "leaving out", "other than", "skip" go in "must_not".
5. Quoted text goes in "phrases" unchanged except lowercased; never split a quoted phrase into terms.
6. Filename: "pdfs" or "pdf files" -> "*.pdf"; "txt files" or "text files" -> "*.txt"; "ending in .ext" -> "*.ext"; "<name> files" -> "<name>*"; "<name> pdfs" -> "<name>*.pdf"; "<name> txt files" -> "<name>*.txt"; "files with X in the name" or "whose name contains X" -> "*X*"; "files starting with X" or "named X" -> "X*".
7. "top N", "first N", "up to N", "N results", "best N" -> top_k N (number words count: two = 2, a dozen = 12); "best match", "top result", "one result", "single best" -> 1.
8. Ignore filler words such as find, show, me, search, look, give, get, anything, stuff, info, documents, files, file, results, hits, text, passages, chunks, content, entries, sections, records, items, word, phrase, exact, exactly, only, both, but, and, or."""

# A translator takes the chat messages and returns the raw model text.
Generate = Callable[[List[dict]], str]


class InvalidJSON(ValueError):
    """The model output does not contain a JSON object."""


class InvalidQuery(ValueError):
    """The model output is a JSON object but not a valid QueryDSL."""


def parse_model_output(raw: str) -> dict:
    """Extract the first JSON object from model output. Raises InvalidJSON."""
    start = raw.find("{")
    if start == -1:
        raise InvalidJSON("no JSON object in output")
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as e:
        raise InvalidJSON(str(e)) from e
    if not isinstance(obj, dict):
        raise InvalidJSON("output JSON is not an object")
    return obj


def parse_and_validate(raw: str) -> QueryDSL:
    """Raises InvalidJSON or InvalidQuery (both ValueError) with a short reason."""
    obj = parse_model_output(raw)
    try:
        return QueryDSL(**obj)
    except ValidationError as e:
        reasons = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'query'}: {err['msg']}" for err in e.errors())
        raise InvalidQuery(reasons) from e
    except TypeError as e:  # e.g. a top-level key that is not a string
        raise InvalidQuery(str(e)) from e


def base_messages(nl: str) -> List[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": nl}]


def describe(error: ValueError) -> str:
    kind = "invalid JSON" if isinstance(error, InvalidJSON) else "invalid query"
    return f"{kind}: {error}"


def translate(nl: str, generate: Generate) -> Tuple[Optional[QueryDSL], List[str]]:
    """Returns (dsl, errors). dsl is None if both attempts failed validation."""
    messages = base_messages(nl)
    errors: List[str] = []
    raw = generate(messages)
    try:
        return parse_and_validate(raw), errors
    except ValueError as e:
        errors.append(describe(e))

    retry = messages + [
        {"role": "assistant", "content": raw},
        {"role": "user", "content": f"That output was rejected ({errors[0]}). Reply with only a corrected JSON object."},
    ]
    try:
        return parse_and_validate(generate(retry)), errors
    except ValueError as e:
        errors.append(describe(e))
        return None, errors


class MLXGenerate:
    """Chat messages -> raw model text, via mlx-lm (greedy decoding, so deterministic)."""

    def __init__(self, model: str, adapter: Optional[str] = None, max_tokens: int = 160):
        from mlx_lm import load  # optional dependency, only when a model is configured

        self.model, self.tokenizer = load(model, adapter_path=adapter)
        self.max_tokens = max_tokens

    def __call__(self, messages: List[dict]) -> str:
        from mlx_lm import generate

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tokenizer, prompt=prompt, max_tokens=self.max_tokens, verbose=False)


@lru_cache(maxsize=1)
def get_translator() -> Optional[Generate]:
    model = os.environ.get("IDP_TRANSLATOR_MODEL")
    if not model:
        return None
    return MLXGenerate(model, adapter=os.environ.get("IDP_TRANSLATOR_ADAPTER"))
