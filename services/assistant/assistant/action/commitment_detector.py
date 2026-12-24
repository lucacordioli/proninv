"""The **Commitment detector** box -- "T1: is this an action?".

Two implementations, one interface, and the v1 default is the cheap one
-- the same shape as the recall trigger, for the same reason.

`ExplicitRequestTrigger` is what 08-27 asked for: "Action Path: start
with an explicit user request." The user says what they want done, so
there is no detection to get wrong, and everything downstream --
routing, retrieval, slot filling, the gate -- can be judged on its own
merits rather than through a classifier's mistakes.

`CommitmentDetector` is the real T1 box: it reads the conversation and
decides on its own that something was committed to. architecture.md
section 9 is unusually specific about why that is hard, and all of it
argues for deferring it rather than half-building it:

  - "Ordinary speech is full of phrases that look like commitments" --
    so detection needs corroboration, not just pattern matching.
  - "'Sure, let's meet tomorrow at three' is identical as text whether
    meant or said sarcastically, and the tone that distinguishes them is
    discarded at transcription." Section 9 does not solve this; it makes
    the cost small instead, which is what the confirm gate is for.

Deferred, not missing: the interface is here so the proactive version is
a swap. `SpokenRequestTrigger` (2026-09-23) fills the slot for the one
case that does not need any of section 9's corroboration -- the user has
already pressed the button, so the only question is which path they meant.
"""

from __future__ import annotations

from typing import Optional

from ..models import Intent, Situation
from .skills import BUILTIN
from .skills.base import SkillRegistry, meta_of


class RequestTrigger:
    """The user asked for something, in their own words.

    The request is passed in directly rather than carried on the
    Situation: a Situation is what the capture layer observed, and the
    request is not something it observed -- it is what the user typed.
    Keeping them separate is what lets the same Situation feed a recall
    run and an action run without either pretending the other's input
    was captured.

    The surrounding conversation stays in the situation, because that is
    what the slots get filled from.
    """

    def __init__(self, request: str) -> None:
        self.request = request

    def __call__(self, situation: Situation) -> Optional[Intent]:
        if not self.request.strip():
            return None
        if situation.is_empty():
            # No conversation to ground the draft in. Section 9's whole
            # distinction -- an action "the user could not have produced
            # correctly from a blank reminder" -- is meaningless with no
            # moment to be correct about, and slot filling would have
            # nothing but the request to fill from, which is precisely a
            # blank reminder wearing a schema.
            return None
        return Intent(
            kind="action",
            situation=situation,
            reason="user asked explicitly",
            user_initiated=True,
            payload={"request": self.request.strip()},
        )


# What makes spoken words a request rather than conversation. Verb-led and
# explicit, because on the `auto` press EVERYTHING said in the last minute
# reaches this box -- a lecture, a meeting, somebody else talking. The
# asymmetry that decides the default is the one already recorded in
# intent_filter: reading a question as an action "produces a drafted email
# nobody wanted", while reading a request as recall merely shows a card.
# So: no cue, no action, and the press falls back to recall.
def action_cues(registry: SkillRegistry) -> tuple[str, ...]:
    """Every registered skill's own cue words (`CapabilityMeta.cues`), in
    the order the skills are listed in a sentence."""
    return tuple(dict.fromkeys(cue for skill in registry.skills("list_order") for cue in meta_of(skill).cues))


_ACTION_CUES = action_cues(BUILTIN)


class SpokenRequestTrigger:
    """The press's own detector (2026-09-23).

    One key serves both paths, so the press has to decide what it just
    heard. This is the cheap T1 the module argues for: it does not try to
    tell a real commitment from a sarcastic one -- it only asks whether
    the speech names something to DO. Everything else is a recall moment.

    Deliberately not the LLM version. The hard problem CommitmentDetector
    describes is detecting a commitment nobody asked to act on; here the
    user has pressed a button, so intent to act is not in question, only
    which of two paths they meant.
    """

    def __init__(self, said: str, cues: tuple[str, ...] = _ACTION_CUES) -> None:
        self.said = said
        self.cues = cues

    def cue(self) -> Optional[str]:
        lowered = self.said.lower()
        return next((c for c in self.cues if c in lowered), None)

    def __call__(self, situation: Situation) -> Optional[Intent]:
        if self.cue() is None:
            return None
        intent = RequestTrigger(self.said)(situation)
        if intent is not None:
            intent.reason = "the press heard something to do"
        return intent


class CommitmentDetector:
    """T1 -- the proactive detector. Without a reader it is not built and
    raises, as it always has, rather than returning None, so it can never be
    mistaken for a detector that simply never fires.

    With a reader (study mode, condition "proactive", 2026-10-05) it is the
    box: the reader's verdict on the last minute (pipeline/proactive_loop.py
    `ProactiveReader`, one small model call, its request checked against the
    words) becomes an intent the user did NOT initiate -- which is what makes
    the Pause gate hold it and the Blank-reminder gate fail closed on it.
    """

    def __init__(self, reader=None) -> None:
        self.reader = reader

    def __call__(self, situation: Situation) -> Optional[Intent]:
        if self.reader is None:
            raise NotImplementedError(
                "Proactive commitment detection is the deliberate step after the "
                "explicit-request path works end to end (first design review, and "
                "architecture.md section 9 on corroboration and non-literal speech). "
                "Use RequestTrigger."
            )
        if situation.is_empty():
            return None
        reading = self.reader(situation.recent_transcript)
        if reading.kind != "offer_action" or not reading.request.strip():
            return None
        return Intent(
            kind="action",
            situation=situation,
            reason="heard something to do (unprompted)",
            user_initiated=False,
            payload={"request": reading.request.strip(), **({"skill": reading.skill} if reading.skill else {})},
        )
