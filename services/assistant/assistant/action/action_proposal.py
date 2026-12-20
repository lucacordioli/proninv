"""The action path's Surfaceable -- what **Confirm-first** shows and what
**Execution** runs if approved.

The proposal carries `content` as a plain dict validated against the
routed skill's own schema, not free text. That is the 08-27 decision:
"instead of generating only text, the LLM should return a structured
output that maps to predefined UI components/actions... keeping actions
constrained to predefined components should reduce hallucinations."

`ProposalOutcome` exists because architecture.md section 9 requires it:
"Nothing happens, but the user assumes it did. A silent action path is
indistinguishable from a broken one. Solved by recording every proposal
and its outcome -- approved, rejected, edited, expired -- so behaviour is
inspectable rather than guessed at."
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from ..models import Surfaceable

# The last four are the lifecycle ledger's (pipeline/lifecycle.py): a
# candidate taken back or replaced, and an approval refused because what it
# rests on changed or could not be checked. None of them executes.
Outcome = Literal["pending", "approved", "rejected", "edited", "expired", "withdrawn", "superseded", "stale", "unverified"]


class ActionProposal(Surfaceable):
    kind: Literal["action_proposal"] = "action_proposal"
    skill: str
    component: str
    content: dict[str, Any]
    rationale: str = ""
    memory_uplift: str = ""
    # Where the draft came from, in the person's own terms; today only a
    # revision fills it ("you said: …"). The same word as on a recall card
    # on purpose: the person never learns which kind of card this was
    # (2026-09-27), and the page renders both as "source: …".
    source_summary: str = ""
    # Which fields of `content` are marked blanks rather than values
    # (slot_filling.PLACEHOLDERS). Nothing downstream could tell the
    # difference otherwise, and the card has to: a stand-in is shown as
    # what is still needed, not as a draft that is ready to send
    # (2026-09-23).
    placeholders: list[str] = []

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        return (now or datetime.now(timezone.utc)) >= self.expires_at


class ProposalOutcome(BaseModel):
    proposal_id: str
    outcome: Outcome = "pending"
    decided_at: Optional[datetime] = None
    executed: bool = False
    edited_content: Optional[dict[str, Any]] = None
    detail: str = ""
    candidate_id: str = ""
    revision: int = 0   # the revision decided; an edit sent with the approval is the next one
