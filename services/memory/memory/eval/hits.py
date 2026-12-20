"""A retrieved unit as the judges see it: text plus **every** source it
draws on.

The audit's E4/E5: `Claim` carries one `meeting_id` and one turn range,
so a wiki page built from three episodes could only ever match one of
them, and the provenance judge under-scored the wiki structurally. A
`SearchHit` carries a list. A claim has one entry; a page has all of its
`Sources`. Every judge takes the best over the list.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable
from uuid import UUID

from memory.models import Claim


@dataclass(frozen=True)
class Provenance:
    meeting_id: Optional[str]
    turn_start: Optional[int]
    turn_end: Optional[int]

    @property
    def complete(self) -> bool:
        return self.meeting_id is not None and self.turn_start is not None and self.turn_end is not None

    def turns(self) -> set[int]:
        if not self.complete:
            return set()
        return set(range(self.turn_start, self.turn_end + 1))  # type: ignore[arg-type]


@dataclass
class SearchHit:
    id: UUID
    text: str
    subject: Optional[str] = None
    sources: list[Provenance] = field(default_factory=list)
    status: str = "active"
    score: float = 0.0     # the store's own relevance score, [0, 1]; what a floor applies to
    speaker: Optional[str] = None   # who the unit is attributed to; a wiki page has none of its own

    @classmethod
    def from_claim(cls, claim: Claim, score: float = 0.0) -> "SearchHit":
        return cls(
            id=claim.id,
            text=claim.text,
            subject=claim.subject,
            sources=[Provenance(claim.meeting_id, claim.turn_start, claim.turn_end)],
            status=claim.status,
            score=score,
            speaker=claim.speaker,
        )


@runtime_checkable
class HitSource(Protocol):
    """A store that can return hits with full provenance. The wiki does;
    the claim stores fall back to `search()` -> one source per claim."""

    def search_hits(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[SearchHit]: ...


def search_hits(store, query: str, filters: Optional[dict[str, Any]] = None, floor: float = 0.0) -> list[SearchHit]:
    """Hits with scores; `floor` drops everything scored below it -- the
    similarity floor architecture.md section 6 puts in the Memory API."""
    if isinstance(store, HitSource):
        hits = store.search_hits(query, filters)
    elif hasattr(store, "search_scored"):
        hits = [SearchHit.from_claim(c, s) for c, s in store.search_scored(query, filters)]
    else:
        hits = [SearchHit.from_claim(c) for c in store.search(query, filters)]
    return [h for h in hits if h.score >= floor] if floor > 0 else hits


def as_hit(unit) -> SearchHit:
    """Accept either shape, so the judges and the old tests keep working."""
    return unit if isinstance(unit, SearchHit) else SearchHit.from_claim(unit)
