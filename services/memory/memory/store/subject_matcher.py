"""The **Subject matcher** box (memory-architecture.svg: "compare with
index"), lexical half.

The box has two implementations on purpose, because "compare with index"
means each backend uses whichever index it already has: this one is
`keyword_files`' pure lexical token overlap, and `vector_only.py` holds
the real-BGE version used by `vector_only`/`hybrid`. The decision that
follows a match is shared and lives in `conflict_resolver.py`.

Pure lexical token overlap, no embedding of any kind, matching
this backend's identity as the pure-keyword baseline (vector_only/hybrid
use real BGE embedding similarity for the same step instead -- see
those modules' own docstrings, including their own known limitation).

Token overlap, not exact string equality: a new claim's subject may be
worded slightly differently from an existing claim about the same real
thing (e.g. "the friday deploy window" vs "the monday deploy schedule").
This only works because LLMClaimExtractor is prompted to produce a
descriptive multi-word PHRASE, not a compressed slug -- a short 2-word
slug doesn't carry enough distinct tokens for any generic word-overlap
or embedding similarity to reliably tell "same subject, reworded" apart
from "different subject that happens to share one word" (verified
empirically before landing this: two-word slugs like "fact-a"/"fact-b"
score the *same* token-overlap F1 as genuinely-related two-word pairs --
see this module's tests and the store contract tests for the concrete
threshold this is calibrated against).
"""

from __future__ import annotations

import re
from typing import Optional

from memory.models import Claim

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Calibrated to sit strictly above the store contract suite's existing
# negative control ("fact-a" vs "fact-b" scores 0.5 -- two short tokens
# sharing one) while still catching a genuine multi-word near-duplicate
# subject (which shares a higher fraction of its tokens).
DEFAULT_SUBJECT_SIMILARITY_THRESHOLD = 0.6


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def subject_similarity(a: str, b: str) -> float:
    """Token-overlap F1 between two subject strings. Symmetric; either
    side having no tokens at all scores 0.0.
    """
    tokens_a, tokens_b = _tokens(a), _tokens(b)
    if not tokens_a or not tokens_b:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    if overlap == 0:
        return 0.0
    precision = overlap / len(tokens_a)
    recall = overlap / len(tokens_b)
    return 2 * precision * recall / (precision + recall)


def best_matching_active_claim(
    candidates: list[Claim],
    subject: str,
    threshold: float = DEFAULT_SUBJECT_SIMILARITY_THRESHOLD,
) -> Optional[Claim]:
    """`candidates` is expected to already be filtered to active claims
    that have a subject -- this just picks whichever one (if any) is the
    closest match at or above `threshold`.
    """
    best: Optional[Claim] = None
    best_score = threshold
    for candidate in candidates:
        if not candidate.subject:
            continue
        score = subject_similarity(subject, candidate.subject)
        if score >= best_score:
            best = candidate
            best_score = score
    return best
