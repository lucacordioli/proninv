"""AXIS 3 — the actual 3-way experiment (Karpathy files / vector-only /
hybrid). Every backend implements this same write/search contract, so
the pipeline and the evaluation harness never need to know which one is
plugged in.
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
higher is better: keyword-overlap ratio (`keyword_files`), cosine
similarity (`vector_only` / `hybrid`), page score (`karpathy_llm_wiki`).
The score is what a similarity floor is applied to and what candidate
ranking orders by -- before it existed, the recall path ranked by list
position and its "floor" kept the top 85% of the store (see
docs/experiments/memory/evaluation-review.md, A4)."""


class MemoryStore(Protocol):
    def write(self, claim: Claim) -> WriteResult: ...
    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]: ...
    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Scored]: ...
