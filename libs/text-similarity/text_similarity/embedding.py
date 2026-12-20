"""Deterministic, dependency-free stand-in for a real embedding model.

Used by two services that both need "are these two pieces of text about
the same thing" without pulling in a heavy ML dependency:
services/memory (docs/architecture/memory-architecture.svg specifies
BGE + sqlite-vec for the Claim index) and services/window-buffer (its
situation-update change heuristic). Extracted here specifically so
neither service depends on the other — window-buffer is capture-side,
memory is server-side, and the design keeps those separated, connected
only through the (not-yet-built) HTTP Memory API.

Swapping in a real embedding model later means replacing `embed()`
here only — nothing in either caller needs to change.
"""

from __future__ import annotations

import hashlib
import math
import os

# Hash-bucket count for the stand-in. Nothing persists these vectors --
# both callers embed two strings and compare them in the same expression
# -- so this can be changed freely; it is not a stored-vector format.
# (The persisted embedding is services/memory/memory/store/_bge.py's real
# BGE, configured by MEMORY_EMBEDDING_MODEL. Never conflate the two.)
_EMBEDDING_DIM = int(os.environ.get("TEXT_SIMILARITY_EMBEDDING_DIM", "") or 256)

# Bag-of-words similarity is dominated by common function words ("the",
# "we", "have"...) unless they're filtered out — two utterances about
# completely different subjects still share most of these, which
# otherwise drowns out the (small, for a hashed stand-in) genuine topical
# signal. Small, unremarkable English stopword list; not meant to be
# exhaustive, just enough to stop function words from dominating.
_STOPWORDS = frozenset(
    """
    a an the and or but if so to of in on at for from with without by
    is are was were be been being am i you he she it we they this that
    these those have has had do does did will would should can could
    not no yes also very just about anyway
    """.split()
)


def embed(text: str) -> list[float]:
    vector = [0.0] * _EMBEDDING_DIM
    for token in text.lower().split():
        if token in _STOPWORDS:
            continue
        # usedforsecurity=False: this is a hash-bucket index, not a security use.
        digest = int(hashlib.md5(token.encode(), usedforsecurity=False).hexdigest(), 16)
        vector[digest % _EMBEDDING_DIM] += 1.0

    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    # Both vectors are pre-normalized by embed(), so this is just the dot product.
    return sum(x * y for x, y in zip(a, b))
