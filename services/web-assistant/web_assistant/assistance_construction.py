"""**Assistance construction**, responsibility 3 of the architectural model
(the architectural model figure of the paper; docs/architecture/services/web-assistant.md),
for the web instance: what ProNInv's memory search, ranking, gate and composers
do (assistant-architecture.svg; architecture.md sections 8 and 9), done here
over pages and a profile.

From a need hypothesis to a candidate: retrieve the evidence (no model call),
select the capability, compose, and check the result against the evidence.

- An *informational* candidate is the core's `RecallCard`: an answer and the
  regions it rests on. An answer that cites nothing it was handed is not shown.
- An *operational* candidate is the core's `ActionProposal`: the capability's
  schema, filled. The capability checks its own draft against the evidence
  (`ground`): what nothing supports stays blank and is marked.

The cue for a need is not evidence for the content: the request says help is
wanted, the regions and the profile say what goes in it. What a candidate
cites (`source_claim_ids`) is what the lifecycle ledger keeps the versions of.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from pydantic import BaseModel

from assistant.action.action_proposal import ActionProposal
from assistant.action.skills.base import SkillRegistry
from assistant.models import Intent, RankedClaim, Surfaceable
from assistant.recall.recall_card import RecallCard

from .page_context import PageContext

logger = logging.getLogger(__name__)

ANSWER = ("Answer the person's question from the passages below and from nothing else, in one or two sentences. "
          "`cites` lists the ids of the passages the answer rests on. If they do not hold the answer, leave `text` empty.")
DRAFT = ("Fill in the draft for the person's request from the passages below and from nothing else. A value no "
         "passage holds stays empty.")


class PageAnswer(BaseModel):
    text: str = ""
    cites: list[str] = []


class AssistanceConstruction:
    def __init__(self, context: PageContext, registry: SkillRegistry, llm: Any = None, ttl_seconds: float = 300.0,
                 k: int = 8, now: Optional[Callable[[], datetime]] = None) -> None:
        self.context, self.registry, self.llm = context, registry, llm
        self.ttl_seconds, self.k = ttl_seconds, k
        self._now = now or (lambda: datetime.now(timezone.utc))

    def retrieve(self, intent: Intent) -> list[RankedClaim]:
        """The evidence for this need: the page it arose on and the profile
        first, then the other pages by shared words. No model call."""
        path = str(intent.payload.get("path", ""))
        found = self.context.search(str(intent.payload.get("request", "")))
        found.sort(key=lambda e: 0 if str(e["id"]).startswith((f"{path}#", "profile:")) else 1)
        return [RankedClaim(claim=e, score=1.0 / (i + 1), rank=i + 1) for i, e in enumerate(found[: self.k])]

    def __call__(self, intent: Intent, ranked: list[RankedClaim], shown: Optional[ActionProposal] = None) -> Optional[Surfaceable]:
        """The candidate for this need, or nothing. `shown`: the draft the
        person's words are about (a change to it is composed from it)."""
        if self.llm is None or not ranked:
            return None
        passages = "\n".join(f"[{r.claim_id}] {r.claim.get('said', r.text)}" for r in ranked)
        request = str(intent.payload.get("request", ""))
        if intent.kind == "recall":
            return self._answer(intent, ranked, f"Question: {request}\n{passages}")
        skill = self.registry.get(shown.skill if shown is not None else str(intent.payload.get("capability", "")))
        if skill is None:
            return None
        was = f"\nThe draft so far: {shown.content}" if shown is not None else ""
        draft = self.llm.structured(None, DRAFT, f"Request: {request}{was}\n{passages}", skill.schema)
        if draft is None:
            return None
        # The reply is checked against what was asked for: the capability's own schema.
        draft = skill.schema.model_validate(draft.model_dump() if isinstance(draft, BaseModel) else draft)
        evidence = [r.claim for r in ranked]
        blanks: list[str] = []
        cited = [r.claim_id for r in ranked]
        if callable(getattr(skill, "ground", None)):
            draft, blanks, cited = skill.ground(draft, evidence)
        now = self._now()
        return ActionProposal(intent_id=intent.id, created_at=now, expires_at=now + timedelta(seconds=self.ttl_seconds),
                              skill=skill.name, component=skill.component, content=draft.model_dump(mode="json"),
                              source_claim_ids=cited, placeholders=blanks, rationale=request)

    def _answer(self, intent: Intent, ranked: list[RankedClaim], user: str) -> Optional[RecallCard]:
        answer = self.llm.structured(None, ANSWER, user, PageAnswer)
        if answer is None or not answer.text.strip():
            return None
        handed = {r.claim_id: r.claim for r in ranked}
        cited = [c for c in answer.cites if c in handed]
        if not cited:
            logger.warning("assistance construction: the answer cites none of the %d passages it was handed (%s); not shown",
                           len(handed), answer.cites)
            return None
        first = handed[cited[0]]
        now = self._now()
        return RecallCard(intent_id=intent.id, created_at=now, expires_at=now + timedelta(seconds=self.ttl_seconds),
                          form="value", text=answer.text.strip(), source_claim_ids=cited,
                          source_summary=f"{first.get('subject', '')} ({first.get('url', cited[0])})".strip())
