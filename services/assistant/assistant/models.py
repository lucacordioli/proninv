"""Shared data model for both paths.

The types here are deliberately common to recall and action, because the
two paths are one pipeline between the trigger and the surface (see
`pipeline/orchestrator.py`). Where a type is genuinely path-specific --
`RecallCard` vs. an action proposal -- it lives in that head's package,
not here.

Naming follows the diagram labels: a `Situation` is what the Transcript
box carries, a `MemoryQuery` is what the Query builder produces, and a
`RankedClaim` is one result of Candidate ranking.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class Situation(BaseModel):
    """The **Transcript** box in recall-architecture.svg / action-architecture.svg:
    "who said what, when". Mirrors architecture.md section 7's Situation
    update -- who is present, what is on screen, what is being discussed --
    because that is the message the capture side already sends and the one
    section 8 says Recall reads.

    Kept independent of `window_buffer.events.SituationUpdate` and of
    `memory_api.requests.SituationRequest` on purpose: same
    capture-side/server-side boundary rule the rest of the repo follows.
    """

    as_of: datetime
    app_name: Optional[str] = None
    window_name: Optional[str] = None
    active_speaker_ids: list[int] = []
    recent_transcript: str = ""
    # When the moment began (the press window's start, or for a Regenerate the
    # original press's). What the person said since then is the question,
    # never evidence for its answer (2026-09-28).
    since: Optional[datetime] = None

    def is_empty(self) -> bool:
        return not self.recent_transcript.strip()


IntentKind = Literal["recall", "action"]


class Intent(BaseModel):
    """What a Trigger produces when it decides this moment is worth acting
    on -- and `None` is the other, more common answer.

    One type for both paths because the spine downstream of the trigger
    does not care which head produced it; only `kind` and the head's own
    stages do. `payload` carries head-specific extras (for action: the
    user's explicit request text, later the routed skill).
    """

    id: UUID = Field(default_factory=uuid4)
    kind: IntentKind
    situation: Situation
    reason: str = ""
    # Whether the user asked for this, or the system decided on its own.
    # The Pause gate is the only thing that reads it, and it is the whole
    # difference between "do not interrupt mid-sentence" and "the user is
    # waiting for an answer right now" -- see pipeline/pause_gate.py.
    user_initiated: bool = False
    payload: dict[str, Any] = {}


class MemoryQuery(BaseModel):
    """What a Query builder produces. architecture.md section 6: "Recall
    and Actions prepare queries, not searches... Neither embeds anything
    and neither sees a vector." So this is text plus filters, never a
    vector, and the Memory API executes it.
    """

    text: str
    filters: dict[str, Any] = {}
    k: int = 5
    # For the hybrid memory (pipeline/hybrid_memory.py): where the speakers
    # reach ("recent": their own screen and this conversation, "past": an
    # earlier lecture, "any"), the single words the raw store is asked for,
    # and the moment of the press -- nothing captured after it is an answer.
    horizon: Literal["recent", "past", "any"] = "any"
    keywords: list[str] = []
    not_after: Optional[datetime] = None
    # The person's own words (microphone rows) at or after this are the
    # question itself, not memory: excluded from evidence (2026-09-28: a
    # card answered "The quotes indicate the speaker is describing…" from
    # the words just spoken to it).
    exclude_own_since: Optional[datetime] = None
    # The request's own words (2026-10-13): a mic row that is the request
    # said aloud ("update the project plan with what was decided about the
    # release date") is not evidence for it, whenever it was said.
    exclude_own_words: Optional[str] = None


class RankedClaim(BaseModel):
    """One result of **Candidate ranking**.

    `claim` stays a raw dict rather than a `memory.models.Claim`: the
    assistant reaches the store only over HTTP through the Memory API, so
    it never imports the memory package, and a new field appearing on a
    claim must not require a change here to be carried through to the
    surface.
    """

    claim: dict[str, Any]
    score: float
    rank: int

    @property
    def claim_id(self) -> str:
        return str(self.claim.get("id", ""))

    @property
    def text(self) -> str:
        return str(self.claim.get("text", ""))

    @property
    def claim_type(self) -> str:
        return str(self.claim.get("type", "context"))


class Surfaceable(BaseModel):
    """Base for anything the pipeline can put in front of the user -- a
    recall card or an action proposal. architecture.md section 7's Surface
    operation: "expires on its own, so a card for a moment that has passed
    is withdrawn rather than left on screen."
    """

    id: UUID = Field(default_factory=uuid4)
    intent_id: UUID
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime
    source_claim_ids: list[str] = []
    # The candidate lifecycle (pipeline/lifecycle.py, 2026-11-15). `id` names
    # this card; `candidate_id` stays through every change of its content and
    # `revision` counts them. `evidence` is the version of each cited claim
    # when the candidate was prepared; `validity` is what the ledger found
    # when the card was last presented ("stale": a cited claim changed).
    candidate_id: UUID = Field(default_factory=uuid4)
    revision: int = 1
    evidence: dict[str, str] = {}
    validity: Literal["valid", "stale", "unverified"] = "valid"

    @staticmethod
    def expiry(seconds: float) -> datetime:
        return datetime.now(timezone.utc) + timedelta(seconds=seconds)
