"""
BM25 sparse encoder for Qdrant hybrid search.

Qdrant computes BM25 when a sparse vector field is created with
``modifier=IDF``: the server keeps document frequencies and multiplies each
matching term by its IDF at query time.  The client only has to supply the
term-frequency half of the formula:

    doc weight(t)   = tf · (k1 + 1) / (tf + k1 · (1 − b + b · |d| / avgdl))
    query weight(t) = 1                       (each unique query term)

    score(q, d)     = Σ_t∈q  IDF(t) · doc weight(t)      ← exactly BM25

Tokens are lower-cased, stop-words removed, lightly stemmed, then hashed to a
stable 31-bit index (CRC32) so no vocabulary has to be stored or shared.
No model download, no extra dependency.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client import models as qdrant_models

K1 = 1.2
B = 0.75
AVG_DOC_LEN = 150.0  # tokens after stop-word removal for a ~1200-char chunk

_TOKEN = re.compile(r"[a-z0-9]+")

# Deliberately a readable block, not a one-line list (ruff: SIM905 would inline it).
_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its itself
    just me more most my myself no nor not now of off on once only or other our ours ourselves out
    over own same she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours yourself yourselves also however thus may
    might must shall within without via per et al
    """.split()  # noqa: SIM905
)


def _stem(token: str) -> str:
    """Tiny suffix stripper — enough to merge plural/verb forms for BM25."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, repl in (
        ("ies", "y"),
        ("sses", "ss"),
        ("ing", ""),
        ("edly", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith(("ss", "us", "is")):
                return token
            return token[: -len(suffix)] + repl
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _index(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _to_sparse(weights: dict[int, float]) -> qdrant_models.SparseVector:
    items = sorted(weights.items())
    return qdrant_models.SparseVector(indices=[i for i, _ in items], values=[v for _, v in items])


def encode_document(text: str) -> qdrant_models.SparseVector:
    tokens = tokenize(text)
    if not tokens:
        return qdrant_models.SparseVector(indices=[], values=[])
    doc_len = len(tokens)
    norm = K1 * (1 - B + B * doc_len / AVG_DOC_LEN)
    weights: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        idx = _index(token)
        weights[idx] = weights.get(idx, 0.0) + tf * (K1 + 1) / (tf + norm)
    return _to_sparse(weights)


def encode_query(text: str) -> qdrant_models.SparseVector:
    return _to_sparse({_index(t): 1.0 for t in set(tokenize(text))})
