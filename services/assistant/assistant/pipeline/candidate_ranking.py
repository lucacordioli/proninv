"""The **Candidate ranking** box -- "rank the k results".

Shared by both paths. It is drawn only on the recall diagram, but
architecture.md section 9 has the action path "retriev[ing] what the
action depends on... often pulling several units rather than one", which
is precisely when ranking matters; its absence from action-architecture.svg
is a gap in the drawing, not a difference between the paths (see
docs/architecture/SERVICES.md, open question 2).

It also has a second job that services/memory deliberately left to it.
The Conflict resolver refuses to guess a role hierarchy, so when two
same-subject claims are both attributed it lets *both* stay active --
`store/_role_priority.py` says so explicitly, and points here: "the
Candidate ranking step is where disambiguating between live candidates is
meant to happen, not at write time." So live candidates arriving together
is expected input, not a bug upstream.

Ranking today is deliberately simple and non-LLM: the diagram gives this
box no T1/T2 marker, and every LLM call in the recall path is accounted
for by the three the diagram does mark. Signals, in order of weight:

  - the score the Memory API gave it (once it gives one -- see below),
  - `status`: a superseded claim ranks below an active one, always,
  - overlap with the query, when scores tie, plus a bonus when the page's
    subject was said out loud: the page the speakers named ("error
    handling") beats one the query drafter guessed at ("speech
    recognition") unless the guess overlaps the query far more: the wiki hands back its
    selected pages all scored 1.0, and among equals the page whose text
    shares most of the query's words should come first (2026-09-12: on
    the course memory a question about speech and reading rates got the
    output-modalities page at rank 1 because ties fell through to
    recency, which is meaningless for pages rewritten in one build),
  - recency, as the last tie-break.

KNOWN GAP: `GET /search` returns no scores yet, so `score` falls back to
reverse-rank order -- i.e. the store's own ordering is trusted and only
status and recency re-order it. Real scores are the first thing that
improves this, and nothing else about this module changes when they land.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Optional

from ..models import Intent, MemoryQuery, RankedClaim

_TOKEN = re.compile(r"[a-z0-9]{3,}")


def _tokens(text: Any) -> set[str]:
    return set(_TOKEN.findall(str(text or "").lower()))


def _parse_ts(raw: Any) -> Optional[datetime]:
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class CandidateRanking:
    def __init__(self, superseded_penalty: float = 0.5, said_subject_bonus: float = 0.25) -> None:
        self.superseded_penalty = superseded_penalty
        self.said_subject_bonus = said_subject_bonus

    def __call__(
        self, intent: Intent, claims: list[dict], query: Optional[MemoryQuery] = None
    ) -> list[RankedClaim]:
        total = len(claims)
        query_tokens = _tokens(query.text) if query is not None else set()
        said_text = " ".join(_TOKEN.findall(intent.situation.recent_transcript.lower()))
        scored: list[tuple[float, float, datetime, dict]] = []

        for position, claim in enumerate(claims):
            raw = claim.get("score")
            # No score from the API yet: fall back to the store's own
            # ordering, normalised so first place scores 1.0.
            base = float(raw) if isinstance(raw, (int, float)) else (total - position) / total

            if claim.get("status") == "superseded":
                base *= self.superseded_penalty

            overlap = 0.0
            if query_tokens:
                overlap = len(query_tokens & _tokens(claim.get("text"))) / len(query_tokens)

            subject_text = " ".join(_TOKEN.findall(str(claim.get("subject") or "").lower()))
            if subject_text and f" {subject_text} " in f" {said_text} ":
                overlap += self.said_subject_bonus

            scored.append((base, overlap, _parse_ts(claim.get("timestamp")) or _EPOCH, claim))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

        return [
            RankedClaim(claim=claim, score=score, rank=rank)
            for rank, (score, _, _, claim) in enumerate(scored, start=1)
        ]
