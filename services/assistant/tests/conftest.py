"""Shared fakes. No real network and no real model, ever -- the repo rule."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional, Type
from uuid import uuid4

import pytest
from pydantic import BaseModel

from assistant.models import MemoryQuery, Situation
from assistant.pipeline.llm_tiers import Tier


class FakeLLM:
    """Stands in for LLMTiers. Scripted per response model, so a test says
    what T1/T2 answer and nothing reaches litellm.

    `answers` maps a pydantic model class to the instance to return, or to
    a list of them returned one per call (the last one again after that):
    a stage that asks the model once more -- the supervisor's re-ask --
    gets the next answer. Anything unscripted returns None, which is
    exactly the "timed out or unparseable" case every stage has to handle.
    `users` keeps every user message sent, in order.
    """

    def __init__(self, answers: Optional[dict[Type[BaseModel], BaseModel]] = None) -> None:
        self.answers = answers or {}
        self.calls: list[tuple[str, str]] = []
        self.users: list[str] = []
        self._served: dict[Type[BaseModel], int] = {}
        self.t1 = Tier(name="T1", model="fake/t1", temperature=0.0, timeout=1.0, num_retries=0)
        self.t2 = Tier(name="T2", model="fake/t2", temperature=0.0, timeout=1.0, num_retries=0)

    def structured(self, tier: Tier, system: str, user: str, schema: Type[BaseModel], cache_if=None):
        self.calls.append((tier.name, schema.__name__))
        self.users.append(user)
        answer = self.answers.get(schema)
        if isinstance(answer, list):
            if not answer:
                return None
            i = self._served.get(schema, 0)
            self._served[schema] = i + 1
            return answer[min(i, len(answer) - 1)]
        return answer

    def complete(self, tier: Tier, system: str, user: str) -> Optional[str]:
        self.calls.append((tier.name, "complete"))
        return None


class FakeMemory:
    """Stands in for MemoryClient. Records the queries it was asked."""

    def __init__(self, results: Optional[list[dict[str, Any]]] = None) -> None:
        self.results = results or []
        self.queries: list[MemoryQuery] = []

    def search(self, query: MemoryQuery) -> list[dict[str, Any]]:
        self.queries.append(query)
        return list(self.results)


def make_claim(
    text: str = "the deploy window was moved to friday",
    claim_type: str = "decision",
    status: str = "active",
    speaker: Optional[str] = "PM",
    timestamp: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "id": str(uuid4()),
        "episode_id": str(uuid4()),
        "text": text,
        "subject": "the deploy window",
        "speaker": speaker,
        "type": claim_type,
        "status": status,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
    }


@pytest.fixture
def situation() -> Situation:
    return Situation(
        as_of=datetime.now(timezone.utc),
        app_name="Zoom",
        window_name="Weekly sync",
        active_speaker_ids=[1, 2],
        recent_transcript="so when are we actually shipping the release, was it friday or monday",
    )


# --------------------------------------------------------------------------
# Head factories, for test_pipeline_contract.py
#
# They live here rather than in the contract file so that adding a head means
# adding a factory, and the assertions in test_pipeline_contract.py are never
# touched. That is what makes "both heads pass the same assertions" a claim
# about the code rather than about how the tests were written.
#
# Each head supplies its own happy-path LLM script, because the stages differ
# and therefore so do the questions asked. The assertions do not.
# --------------------------------------------------------------------------

from assistant.action import (  # noqa: E402
    ActionQueryBuilder,
    ActionTrigger,
    BlankReminderGate,
    IntentFilter,
    RequestTrigger,
    SkillRouter,
    SlotFilling,
)
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft  # noqa: E402
from assistant.action.blank_reminder_gate import UpliftVerdict  # noqa: E402
from assistant.action.skill_router import SkillChoice  # noqa: E402
from assistant.action.skills import CalendarSkill, EmailDraft, EmailSkill, MessagingSkill, NotesSkill, SkillRegistry  # noqa: E402
from assistant.pipeline import CandidateRanking  # noqa: E402
from assistant.recall import ButtonRecallTrigger, FormSelector, NoveltyGate, QueryBuilder  # noqa: E402
from assistant.recall.novelty_gate import NoveltyVerdict  # noqa: E402
from assistant.recall.query_builder import QueryDraft as RecallQueryDraft  # noqa: E402

THE_REQUEST = "email sarah confirming the deploy date"


def registry() -> SkillRegistry:
    return SkillRegistry([EmailSkill(), CalendarSkill(), MessagingSkill(), NotesSkill()])


class RecallHead:
    name = "recall"

    @staticmethod
    def happy_llm() -> FakeLLM:
        return FakeLLM(
            {
                RecallQueryDraft: RecallQueryDraft(query="the friday deploy window"),
                NoveltyVerdict: NoveltyVerdict(redundant=False),
            }
        )

    @staticmethod
    def stages(llm: FakeLLM) -> dict[str, Any]:
        return {
            "trigger": ButtonRecallTrigger(),
            "query_builder": QueryBuilder(llm=llm),
            "ranker": CandidateRanking(),
            "gate": NoveltyGate(llm=llm, similarity_floor=0.0),
            "composer": FormSelector(),
        }


class ActionHead:
    name = "action"

    @staticmethod
    def happy_llm() -> FakeLLM:
        return FakeLLM(
            {
                SkillChoice: SkillChoice(skill="email"),
                ActionQueryDraft: ActionQueryDraft(query="the friday deploy window"),
                UpliftVerdict: UpliftVerdict(uplift=True, what="the deploy moved to friday"),
                EmailDraft: EmailDraft(
                    to=["sarah"], subject="Deploy date", body="Confirming: friday."
                ),
            }
        )

    @staticmethod
    def stages(llm: FakeLLM) -> dict[str, Any]:
        # NB `RequestTrigger` marks the intent user-initiated, so this head
        # is the "the user asked" case throughout: since 2026-09-23 it
        # never answers with silence. The proactive case is built by hand
        # in tests/test_action_stages.py.
        reg = registry()
        gate = BlankReminderGate(llm=llm)
        return {
            # Three INTENT boxes composed into the spine's one Trigger slot.
            "trigger": ActionTrigger(RequestTrigger(THE_REQUEST), IntentFilter(), SkillRouter(reg, llm=llm)),
            "query_builder": ActionQueryBuilder(reg, llm=llm),
            "ranker": CandidateRanking(),
            "gate": gate,
            "composer": SlotFilling(reg, llm=llm, gate=gate),
        }


HEADS = {head.name: head for head in (RecallHead, ActionHead)}


@pytest.fixture(params=sorted(HEADS), ids=sorted(HEADS))
def head(request):
    return HEADS[request.param]
