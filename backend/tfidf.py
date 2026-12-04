"""Hand-written TF-IDF + cosine similarity ranking.

No third-party ML/NLP library does the actual algorithm here — numpy is
used only for array math (dot products, norms), the same way it would be
used to add two vectors together. Term frequency, inverse document
frequency, and the vector space model are implemented from scratch below.
"""

import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "this", "to", "was", "were", "will", "with", "you",
    "your",
}

_TOKEN_RE = re.compile(r"\b[a-z0-9]+\b")


def tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def build_vocabulary(token_lists: List[List[str]]) -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    for tokens in token_lists:
        for term in tokens:
            if term not in vocab:
                vocab[term] = len(vocab)
    return vocab


def compute_tf(tokens: List[str], vocab: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(vocab))
    for term in tokens:
        idx = vocab.get(term)
        if idx is not None:
            vec[idx] += 1
    return vec


def compute_idf(token_lists: List[List[str]], vocab: Dict[str, int]) -> np.ndarray:
    n_docs = len(token_lists)
    doc_freq = np.zeros(len(vocab))
    for tokens in token_lists:
        for term in set(tokens):
            idx = vocab.get(term)
            if idx is not None:
                doc_freq[idx] += 1
    # Smoothed IDF (like sklearn's default): never zero, defined even when n_docs == 1.
    return np.log((1 + n_docs) / (1 + doc_freq)) + 1


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def build_tfidf_matrix(token_lists: List[List[str]], vocab: Dict[str, int], idf: np.ndarray) -> np.ndarray:
    rows = []
    for tokens in token_lists:
        tf = compute_tf(tokens, vocab)
        rows.append(_l2_normalize(tf * idf))
    return np.vstack(rows) if rows else np.zeros((0, len(vocab)))


def vectorize_query(query_tokens: List[str], vocab: Dict[str, int], idf: np.ndarray) -> np.ndarray:
    tf = compute_tf(query_tokens, vocab)
    return _l2_normalize(tf * idf)


def rank(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of the query against every row of matrix.

    Both sides are already L2-normalized, so this is a plain dot product.
    """
    if matrix.shape[0] == 0:
        return np.zeros(0)
    return matrix @ query_vector


@dataclass
class Index:
    """TF-IDF index over a list of chunk texts."""

    token_lists: List[List[str]]
    vocab: Dict[str, int]
    idf: np.ndarray
    matrix: np.ndarray

    def score(self, query_tokens: List[str]) -> np.ndarray:
        """Cosine similarity of the query against every indexed chunk."""
        return rank(vectorize_query(query_tokens, self.vocab, self.idf), self.matrix)


def build_index(texts: List[str]) -> Index:
    token_lists = [tokenize(text) for text in texts]
    vocab = build_vocabulary(token_lists)
    idf = compute_idf(token_lists, vocab)
    return Index(token_lists, vocab, idf, build_tfidf_matrix(token_lists, vocab, idf))
