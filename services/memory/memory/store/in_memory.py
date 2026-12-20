"""Trivial in-memory MemoryStore: append + naive substring search. Not one
of the three experiment backends — this exists purely to prove the
pipeline wiring without a real backend. All three real backends exist
now; this remains as the zero-dependency stand-in that `memory-api`'s
tests and the registry's default use.
"""

from __future__ import annotations

from typing import Any, Optional

from memory.models import Claim

from .base import WriteResult


class InMemoryStore:
    def __init__(self) -> None:
        self._claims: list[Claim] = []

    def write(self, claim: Claim) -> WriteResult:
        self._claims.append(claim)
        return WriteResult(claim_id=claim.id)

    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]:
        return [claim for claim, _ in self.search_scored(query, filters)]

    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[tuple[Claim, float]]:
        query_lower = query.lower()
        return [(c, 1.0) for c in self._claims if query_lower in c.text.lower()]
