"""The **Novelty gate** box -- "T2: already said now?".

This is the gate that makes silence possible, and it is doing two of the
jobs architecture.md section 8 lists under "Problems and how they are
handled":

  - "Nothing relevant exists, but similarity always returns something. A
    nearest neighbour is returned even when the store holds nothing
    useful... Solved with a similarity floor: below it, nothing is
    surfaced. Silence is the correct output most of the time."
  - "...suppressing a unit that was already surfaced recently."

And the T2 judgement itself: a claim whose content has *just been said
aloud in this conversation* is worse than useless -- it tells the user
something they already know and spends the one interruption budget the
card has.

Three filters, cheapest first, so the LLM only sees what survives:

  1. the similarity floor (no call),
  2. already surfaced recently (no call),
  3. T2: is this already covered by what was just said?

The floor lives here only because `GET /search` cannot yet apply one --
architecture.md section 6 wants it inside the Memory API precisely so
recall and action cannot disagree about relevance. See
`pipeline/memory_client.py` for that gap.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from pydantic import BaseModel

from ..models import Intent, RankedClaim
from ..pipeline.llm_tiers import LLMTiers

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")

SYSTEM_PROMPT = """You decide whether a remembered claim would tell someone anything \
new, given what has just been said in their current conversation.

Answer redundant=true only if everything specific the claim carries has already been \
stated in the snippet: every number, name, date, definition and every item of a list. \
Naming the topic, asking about it, or recalling one or two items of a longer list does \
not make the claim redundant -- the speakers are looking for exactly what they could \
not recall. A claim that adds any detail the snippet lacks -- a date, a number, a name, \
a reason, a prior decision, a missing list item -- is NOT redundant.

If you answer redundant=true, quote in `evidence` the exact words of the snippet that \
already state the claim's specifics. A verdict without such a quote is not accepted.

When uncertain, answer redundant=false. Wrongly suppressing something useful is worse \
than showing something the user can dismiss in a second."""


class NoveltyVerdict(BaseModel):
    redundant: bool
    why: str = ""
    evidence: str = ""


def _quoted_from(evidence: str, transcript: str, min_tokens: int = 3, share: float = 0.8) -> bool:
    """Is the quoted evidence actually in the transcript? Word-level, so a
    paraphrase of two or three words does not pass and neither does an
    invented quote. One run of the course demo (2026-09-14) had the model
    call every page 'already said' with nothing in the snippet to show for
    it; the quote is the receipt."""
    quoted = _WORD.findall(evidence.lower())
    if len(quoted) < min_tokens:
        return False
    said = set(_WORD.findall(transcript.lower()))
    return sum(1 for w in quoted if w in said) / len(quoted) >= share


class NoveltyGate:
    # The composer reads nothing this gate sets, so the spine may compose
    # while it judges (orchestrator.run).
    parallel_with_compose = True

    def __init__(
        self,
        llm: Optional[LLMTiers] = None,
        similarity_floor: float = 0.15,
        suppress_seconds: float = 600.0,
        clock=time.monotonic,
        max_checked: Optional[int] = None,
    ) -> None:
        # One verdict per candidate costs one call; the third answer of a
        # press is rarely reached, so only the top few are checked and the
        # rest pass unchecked (16-09: fewer calls per press).
        self.max_checked = max_checked if max_checked is not None else int(os.environ.get("ASSISTANT_GATE_MAX_CANDIDATES", "3") or 3)
        self.llm = llm
        self.similarity_floor = similarity_floor
        self.suppress_seconds = suppress_seconds
        self._clock = clock
        self._recently_surfaced: dict[str, float] = {}
        self.decisions: list[str] = []   # last call's verdict per candidate, in rank order

    def mark_surfaced(self, claim_id: str) -> None:
        """Called by whatever actually puts a card on screen. Kept
        explicit rather than marking at gate time: a claim that passed
        the gate but was never shown must not be suppressed next time.
        """
        self._recently_surfaced[claim_id] = self._clock()

    def __call__(self, intent: Intent, ranked: list[RankedClaim]) -> list[RankedClaim]:
        now = self._clock()
        transcript = intent.situation.recent_transcript

        # The cheap checks first; the model check only on what survives them.
        self.decisions = []
        decision: dict[str, str] = {}
        to_check: list[RankedClaim] = []
        for candidate in ranked:
            if candidate.score < self.similarity_floor:
                decision[candidate.claim_id] = "suppressed: below the similarity floor"
                continue
            surfaced_at = self._recently_surfaced.get(candidate.claim_id)
            # "Surfaced recently" is for the proactive case: a card the user
            # did not ask for must not come back. A press is a request; the
            # user asking again is not the system repeating itself.
            if not intent.user_initiated and surfaced_at is not None and now - surfaced_at < self.suppress_seconds:
                logger.info("NoveltyGate: %s suppressed, surfaced recently", candidate.claim_id)
                decision[candidate.claim_id] = "suppressed: surfaced recently"
                continue
            to_check.append(candidate)

        # One T2 call per candidate. They are independent, so they run at
        # once: five sequential 10 s verdicts were most of a recall's
        # latency. Order is preserved -- the composer takes the first.
        t0 = time.perf_counter()
        checked = to_check[: self.max_checked]
        if len(checked) > 1 and self.llm is not None and transcript.strip():
            # One context copy per task, taken here: the user's rules ride on
            # a ContextVar that worker threads do not inherit (found 2026-09-29).
            contexts = [contextvars.copy_context() for _ in checked]
            with ThreadPoolExecutor(max_workers=len(checked)) as pool:
                verdicts = list(pool.map(lambda pair: pair[0].run(self._is_redundant, pair[1], transcript), zip(contexts, checked)))
        else:
            verdicts = [self._is_redundant(c, transcript) for c in checked]
        if to_check and self.llm is not None:
            logger.info("NoveltyGate: %d verdicts in %.1fs", len(to_check), time.perf_counter() - t0)

        unchecked = to_check[self.max_checked:]
        to_check = to_check[: self.max_checked]
        verdicts = verdicts[: self.max_checked]
        kept: list[RankedClaim] = []
        for candidate, redundant in zip(to_check, verdicts):
            if redundant:
                logger.info("NoveltyGate: %s suppressed, already said", candidate.claim_id)
                decision[candidate.claim_id] = "suppressed: already said in the transcript"
                continue
            decision[candidate.claim_id] = "kept"
            kept.append(candidate)
        for candidate in unchecked:
            decision[candidate.claim_id] = "kept (beyond the checked top)"
            kept.append(candidate)
        self.decisions = [f"{c.claim.get('subject') or c.claim_id}: {decision.get(c.claim_id, 'kept')}" for c in ranked]
        return kept

    def _is_redundant(self, candidate: RankedClaim, transcript: str) -> bool:
        if self.llm is None or not transcript.strip():
            return False
        verdict = self.llm.structured(
            self.llm.t2,
            SYSTEM_PROMPT,
            f"Just said:\n{transcript}\n\nRemembered claim:\n{candidate.text}",
            NoveltyVerdict,
        )
        # No verdict (timeout, unparseable) means show it. The gate
        # failing open costs one dismissal; failing closed loses the
        # recall silently and looks identical to a broken path.
        if verdict is None:
            return False
        if verdict.redundant and not _quoted_from(verdict.evidence, transcript):
            logger.info("NoveltyGate: %s called redundant without a quote from the snippet -- kept", candidate.claim_id)
            return False
        return verdict.redundant
