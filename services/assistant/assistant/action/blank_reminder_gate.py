"""The **Blank-reminder gate** box -- "T2: any memory uplift?".

The single distinction architecture.md section 9 says the whole component
rests on:

    "the action must be one the user could not have produced *correctly*
     from a blank reminder."

So this asks whether the retrieved claims contain anything the request
does not already carry. If a drafted email would be identical with or
without the memory, the memory is not load-bearing and a plain reminder
would have done -- and the system should not be claiming otherwise.

SINCE 2026-09-23 THE VERDICT IS AN ANNOTATION, NOT A PRECONDITION -- for
a request the user made. Section 9's second job ("No supporting unit, no
proposal") turned out to be the wrong rule for a pressed button: the
course tour's mail scenario ("ask Mirna for the paper she cited")
produced no draft at all, because the wiki holds the bits-per-second
numbers but not the paper's title, and the gate was right that memory
added nothing. Right about the uplift, wrong about what to do with it.
Design decision: an explicit request always produces a draft, since
every field is editable before Confirm anyway, and the verdict is
carried to the card instead (`ActionProposal.memory_uplift`, empty when
memory added nothing). A *proactive* proposal still needs the uplift --
that is where section 9 was aimed, and where an unwanted draft costs the
user something. The recall novelty gate draws the same line for the same
reason (`recall/novelty_gate.py:127`).

Section 9's claim is still measured where it is actually testable:
`services/memory/memory/eval/action_eval.py` fills the slots twice, with
and without the evidence, independent of this gate.

ORDER DIVERGES FROM THE DIAGRAM, DELIBERATELY. action-architecture.svg
puts this box *after* Slot filling; here it runs before. Two reasons:

  - It answers the same question more cheaply. "Do these claims add
    anything the request lacks?" does not need the draft to exist, and
    asking first saves the T2 composition call every time the answer is
    no -- which section 9 implies is often.
  - It keeps both heads on one spine (rank -> gate -> compose), which is
    what `tests/test_pipeline_contract.py` checks.

The cost is that it cannot compare a *drafted* email against what a blank
reminder would produce -- only the ingredients. That is a real difference,
not a free win, and it is recorded as an open question rather than
settled here.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel

from ..models import Intent, RankedClaim
from ..pipeline.llm_tiers import LLMTiers

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You decide whether remembered claims would make a drafted action \
more correct than the user could have made it from a blank reminder.

Answer uplift=true if at least one claim carries something specific the request does \
not already state and that makes the draft more precise or more correct -- a date, a \
number, a name, a title, an author, a definition, a mechanism, a prior decision, a \
stated preference. A request that only points at a thing ("the paper she cited", "the \
demo he showed") gains uplift from a claim that says what that thing is.

Answer uplift=false only if the claims restate the request or add nothing specific at \
all.

Name the specific fact in `what`. If you cannot name one, the answer is false."""


class UpliftVerdict(BaseModel):
    uplift: bool
    what: str = ""


class BlankReminderGate:
    def __init__(self, llm: Optional[LLMTiers] = None, max_claims: int = 5) -> None:
        self.llm = llm
        self.max_claims = max_claims
        self.last_uplift: str = ""
        self.decisions: list[str] = []   # last call's outcome, one line per candidate (the verdict is joint)

    def __call__(self, intent: Intent, ranked: list[RankedClaim]) -> list[RankedClaim]:
        self.last_uplift = ""
        self.decisions = []
        if not ranked:
            # Nothing to pass through either way. Whether the run goes on
            # to the composer from here is the orchestrator's call, and it
            # depends on the same distinction this gate makes below.
            return []

        candidates = ranked[: self.max_claims]
        if self.llm is None:
            return candidates

        request = str(intent.payload.get("request", ""))
        claims = "\n".join(f"- {candidate.text}" for candidate in candidates)

        verdict = self.llm.structured(
            self.llm.t2,
            SYSTEM_PROMPT,
            f"Request:\n{request}\n\nRemembered claims:\n{claims}",
            UpliftVerdict,
        )

        names = [c.claim.get("subject") or c.claim_id for c in candidates]
        # Suppressing is for the proactive case: a proposal memory did not
        # inform is what section 9 forbids, and nobody asked for it. A
        # press is a request; answering the user with nothing is the
        # failure actually observed (2026-09-23), so the verdict is
        # recorded and the draft is written anyway.
        asked_for = intent.user_initiated

        if verdict is None:
            # No verdict (timeout, unparseable). For a proactive proposal
            # this fails CLOSED, unlike the recall novelty gate: a recall
            # card that should not have appeared costs one dismissal, but
            # an unasked-for proposal memory did not inform is the exact
            # thing section 9 says must not be produced. The confirm gate
            # is the last check, not the only one.
            if asked_for:
                logger.warning("BlankReminderGate: no T2 verdict -- keeping, the user asked for this draft")
                self.decisions = [f"{n}: kept: no T2 verdict" for n in names]
                return candidates
            logger.warning("BlankReminderGate: no T2 verdict -- suppressing rather than proposing")
            self.decisions = [f"{n}: suppressed: no T2 verdict (fail closed)" for n in names]
            return []

        if not verdict.uplift:
            logger.info("BlankReminderGate: no uplift -- a blank reminder would have done")
            if asked_for:
                # `last_uplift` stays empty: the card says plainly that
                # memory added nothing rather than inventing a reason.
                self.decisions = [f"{n}: kept: no uplift -- a blank reminder would have done" for n in names]
                return candidates
            self.decisions = [f"{n}: suppressed: T2 says memory adds nothing to the request" for n in names]
            return []

        self.last_uplift = verdict.what
        self.decisions = [f"{n}: kept: uplift = {verdict.what[:80]!r}" for n in names]
        return candidates
