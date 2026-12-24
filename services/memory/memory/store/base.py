"""AXIS 3 — the store. A claim store implements this write/search
contract, so the pipeline never needs to know which one is plugged in.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol
from uuid import UUID

from pydantic import BaseModel

from memory.models import Claim


class WriteResult(BaseModel):
    claim_id: UUID
    superseded: Optional[UUID] = None


Scored = tuple[Claim, float]
"""A claim and the store's own relevance score for the query, in [0, 1],
higher is better (`karpathy_llm_wiki`: the page score).
The score is what a similarity floor is applied to and what candidate
ranking orders by -- before it existed, the recall path ranked by list
position and its "floor" kept the top 85% of the store."""


class MemoryStore(Protocol):
    def write(self, claim: Claim) -> WriteResult: ...
    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]: ...
    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Scored]: ...
