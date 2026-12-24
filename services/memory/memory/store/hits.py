"""A retrieved unit with **every** source it draws on.

`Claim` carries one `meeting_id` and one turn range, so a wiki page built
from three episodes could only ever name one of them. A `SearchHit`
carries a list: a page has all of its `Sources`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID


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
