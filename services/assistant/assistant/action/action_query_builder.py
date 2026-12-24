"""The action path's Query builder.

NOT ON THE DIAGRAM -- and it should be. architecture.md section 6 is
explicit that both paths have one:

    "Recall and Actions prepare queries, not searches. Each composes the
     query text it needs -- for Recall, the current situation; for
     Actions, whatever the proposed action depends on."

action-architecture.svg draws Skill router going straight to the Memory
API with nothing in between. Recorded as open question 2 in
docs/architecture/SERVICES.md.

What makes this different from the recall query builder is the last
clause: *whatever the proposed action depends on*. Recall asks what is
relevant to the moment; action asks what this specific draft would be
wrong without. So the query is built from the request and the skill's own
slots, not from the conversation alone -- an email about a deadline needs
the deadline, and the slot names are what say so.

One T1 call, with a deterministic fallback to the request text, for the
same reason the recall builder has one: a path that cannot run without a
reachable model cannot be demonstrated offline.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from pydantic import BaseModel

from ..models import Intent, MemoryQuery
from ..recall.keywords import keywords_for
from ..pipeline.llm_tiers import LLMTiers
from .skills.base import SkillRegistry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You write a search query against a memory of past meetings, so that \
a drafted action can be filled in with facts the user actually established rather than \
invented.

You are given the user's request, the fields the draft needs, and a snippet of the \
surrounding conversation. Write the query that would find the past claims this draft \
would be WRONG without -- what the thing the request points at actually is (the paper \
that was cited, the demo that was shown, the decision that was taken), with its dates, \
numbers and names.

Write it as one plain sentence naming that subject, the way a note about it would be \
titled. Not a question, not a list of the draft's fields. Do ask for what the request \
implies and the draft needs -- "before the next lecture" needs when and where the next \
lecture is, "email the professor" needs who teaches the course -- but not for slots the \
request never touches. Keep proper nouns and figures exactly as they appear. Do not \
invent detail.

Example: request "remind me to read the paper Mirna cited about information rates \
across languages" -> "the paper Mirna Sartori cited about information rates across \
languages and what she said about it"."""


# The request is about a task of the person's own: something they were
# asked or told, or what happened on the call they were in.
_ABOUT_OWN_TASK = re.compile(r"\b(asked|told|gave|assigned|requested|request)\b|\bmy\s+(task|action|to-?do)\b|\b(the|that|this|today'?s|last)\s+(call|meeting|sync|stand-?up)\b", re.I)


class QueryDraft(BaseModel):
    query: str


class ActionQueryBuilder:
    def __init__(
        self,
        registry: SkillRegistry,
        llm: Optional[LLMTiers] = None,
        window_chars: int = 1200,
        k: int = 8,
        user_name: str = "",
    ) -> None:
        self.registry = registry
        self.llm = llm
        self.window_chars = window_chars
        # The person's own name (the study's persona, `ASSISTANT_USER_NAME`).
        # A task given to someone is said with their name ("Leonardo, please
        # send Hakan the incident summary by Tuesday"), so a request about
        # the person's own task asks the raw store for the rows that name
        # them (2026-10-13: "confirm by email the thing Giulia asked me to
        # do" searched for confirm/giulia/bcc/asked and drafted to Giulia).
        self.user_name = user_name.strip()
        # Wider than recall's k: section 9 says an action "often pull[s]
        # several units rather than one".
        self.k = k

    def __call__(self, intent: Intent) -> MemoryQuery:
        request = str(intent.payload.get("request", ""))
        tail = intent.situation.recent_transcript.strip()[-self.window_chars :].strip()

        text = self._distill(intent, request, tail) or request or tail
        keywords = keywords_for(f"{request} {text}", tail)
        if self.user_name and _ABOUT_OWN_TASK.search(request):
            keywords = [self.user_name.split()[0].lower()] + [k for k in keywords if k != self.user_name.split()[0].lower()][: max(0, len(keywords) - 1)]
        return MemoryQuery(
            text=text, filters={}, k=self.k, horizon="any",
            keywords=keywords, not_after=intent.situation.as_of, exclude_own_since=intent.situation.since,
            exclude_own_words=request or None,
        )

    def _distill(self, intent: Intent, request: str, tail: str) -> Optional[str]:
        if self.llm is None:
            return None

        # the schema as registered: a skill's own code is not run before its draft is composed
        schema = self.registry.schema(str(intent.payload.get("skill", "")))
        slots = ", ".join(schema.model_fields) if schema is not None else "unknown"

        draft = self.llm.structured(
            self.llm.t1,
            SYSTEM_PROMPT,
            f"Request:\n{request}\n\nFields the draft needs: {slots}\n\nConversation:\n{tail}",
            QueryDraft,
        )
        if draft is None or not draft.query.strip():
            logger.info("ActionQueryBuilder: T1 gave no query, falling back to the request")
            return None
        return draft.query.strip()
