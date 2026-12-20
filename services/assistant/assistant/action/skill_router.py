"""The **Skill router** box -- "T1: which skill fits?".

The one stage recall has no counterpart for, and the reason the action
path is genuinely more than recall: the terminus is not a fixed card but
one of several tools, each with its own schema.

Routing is constrained to the registry -- a model naming a skill that is
not registered fails to route rather than routing somewhere unexpected.
That is the 08-20 guardrail stated concretely: "the agent may route to a
skill and invoke it, but the invocation stays controlled."

Failing to route returns None, which stops the run. That is preferable
to guessing a skill: a wrong route produces a confidently wrong draft in
the wrong shape, and the user has to notice it at the confirm gate rather
than simply not being interrupted.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from pydantic import BaseModel

from ..models import Intent
from ..pipeline.llm_tiers import LLMTiers
from .skills.base import SkillRegistry, meta_of

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You choose which tool fits a user's request.

Answer with the exact name of one tool from the list, or the empty string if none \
of them fits. Never invent a tool name. Prefer the empty string over a poor fit -- \
not acting is a valid and common answer."""


class SkillChoice(BaseModel):
    skill: str = ""
    why: str = ""


class SkillRouter:
    def __init__(self, registry: SkillRegistry, llm: Optional[LLMTiers] = None) -> None:
        self.registry = registry
        self.llm = llm

    def __call__(self, intent: Optional[Intent]) -> Optional[Intent]:
        if intent is None:
            return None

        request = str(intent.payload.get("request", ""))
        name = self._route(request)
        if name is None:
            logger.info("SkillRouter: no skill fits %r", request)
            return None

        intent.payload["skill"] = name
        return intent

    # The verb decides first, the model only when the verb does not (2026-09-27).
    # Until then the model was asked first and the verb was the floor under it;
    # "email Mirna ...", "note that ...", "remind me to ..." each cost a T1 round
    # trip (8 s on the local model, 1-2 s on nano) to learn what the first word
    # already said. The model is still the judge when no verb matches, or when
    # two do ("text me a note"), and a call that times out, names nothing or
    # names a tool that does not exist still falls back to the verb.
    # Each skill declares its own verbs and where they stand in the order
    # (`CapabilityMeta.verbs`, `verb_order`: calendar before email).
    def _verbs(self) -> list[tuple[str, tuple[str, ...]]]:
        return [(skill.name, meta_of(skill).verbs) for skill in self.registry.skills("verb_order")]

    def _by_verb(self, request: str) -> Optional[str]:
        lowered = f" {request.lower()} "
        for name, verbs in self._verbs():
            if any(v in lowered for v in verbs):
                logger.info("SkillRouter: routed %r to %s by its verb", request, name)
                return name
        return None

    # An address and nothing else named (2026-09-28, "… to selman.kara at
    # acmetech.com.tr … so create it"): the one skill an address alone is
    # enough for is an email draft -- opened, never sent. Only when neither a
    # verb nor the model named anything.
    _ADDRESS = re.compile(r"[\w.+-]+(?:@|\s+at\s+)[\w-]+(?:\.[\w-]+)+", re.I)

    def _by_address(self, request: str) -> Optional[str]:
        if self.registry.get("email") is not None and self._ADDRESS.search(request or ""):
            logger.info("SkillRouter: routed %r to email by its address", request)
            return "email"
        return None

    def _verbs_matching(self, request: str) -> list[str]:
        lowered = f" {request.lower()} "
        return [name for name, verbs in self._verbs() if any(v in lowered for v in verbs)]

    def _route(self, request: str) -> Optional[str]:
        # Only the person's words: what follows " -- " is context the press
        # attached (the card on screen, the answer "that" means), and its
        # "CalendarEvent" made "also email him" an event (2026-09-29).
        request = request.split(" -- ", 1)[0]
        by_verb = self._verbs_matching(request)
        if len(by_verb) == 1:
            logger.info("SkillRouter: routed %r to %s by its verb, no model call", request, by_verb[0])
            return by_verb[0]
        if self.llm is None:
            # Without a model there is no defensible choice to make, and
            # defaulting to the first registered skill would route every
            # request to whatever happens to sort first.
            return self._by_address(request)

        choice = self.llm.structured(
            self.llm.t1,
            SYSTEM_PROMPT,
            f"Tools:\n{self.registry.catalogue()}\n\nRequest:\n{request}",
            SkillChoice,
        )
        if choice is None or not choice.skill.strip():
            # No verdict, or "nothing fits": the request's own verb decides
            # (gpt-4.1 read "remind me" as not-an-event and named nothing).
            return self._by_verb(request) or self._by_address(request)

        name = choice.skill.strip().lower()
        if self.registry.get(name) is None:
            logger.warning("SkillRouter: model chose unregistered skill %r", name)
            return self._by_verb(request) or self._by_address(request)
        return name
