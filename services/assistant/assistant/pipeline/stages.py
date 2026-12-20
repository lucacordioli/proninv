"""The stage protocols -- one per box on the shared part of both diagrams.

This file is the whole argument of the design in one place: lay
recall-architecture.svg and action-architecture.svg side by side and
everything between the trigger and the surface is the same sequence of
stages. Recall and action differ in *which implementation* is plugged
into each protocol, not in the shape of the sequence.

    Trigger      -> Recall trigger        | Commitment detector + Intent filter
    QueryBuilder -> Query builder         | (the step section 6 requires; not drawn)
    Ranker       -> Candidate ranking     | (the step section 9 implies; not drawn)
    Gate         -> Novelty gate          | Blank-reminder gate
    Composer     -> Form selector -> card | Slot filling -> proposal

`assistant/tests/test_pipeline_contract.py` runs both heads through the
same assertions against these protocols, the same way
services/memory/tests/test_store_contract.py does for MemoryStore
backends. A head that cannot pass it unmodified is a head that has
drifted off the shared spine.
"""

from __future__ import annotations

from typing import Optional, Protocol

from ..models import Intent, MemoryQuery, RankedClaim, Situation, Surfaceable


class Trigger(Protocol):
    """Recall trigger · Commitment detector + Intent filter.

    Returning `None` is the correct answer most of the time -- "no action
    -> stop" on the action diagram, and section 8's "silence is the
    correct output most of the time" for recall.
    """

    def __call__(self, situation: Situation) -> Optional[Intent]: ...


class QueryBuilder(Protocol):
    """Query builder. Produces query text and filters, never a vector."""

    def __call__(self, intent: Intent) -> MemoryQuery: ...


class Ranker(Protocol):
    """Candidate ranking -- "rank the k results"."""

    def __call__(self, intent: Intent, claims: list[dict], query: Optional[MemoryQuery] = None) -> list[RankedClaim]: ...


class Gate(Protocol):
    """Novelty gate · Blank-reminder gate.

    Both answer "is surfacing this actually worth it?" and both may
    return an empty list, which means surface nothing.
    """

    def __call__(self, intent: Intent, ranked: list[RankedClaim]) -> list[RankedClaim]: ...


class Composer(Protocol):
    """Form selector -> Recall card · Slot filling -> action proposal."""

    def __call__(self, intent: Intent, ranked: list[RankedClaim]) -> Optional[Surfaceable]: ...


class MemorySearch(Protocol):
    """The **Memory API** box. The only way to the store, per
    memory-architecture.svg and architecture.md section 6.
    """

    def search(self, query: MemoryQuery) -> list[dict]: ...
