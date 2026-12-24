"""The **Intent filter** box -- "no action -> stop".

The only box on either diagram whose entire job is to stop. It is drawn
separately from the Commitment detector on purpose: detection asks
whether something action-shaped was said, and this asks whether it is
something this system should act on at all.

Non-LLM, and that is deliberate -- the diagram gives it no T1/T2 marker,
and the two things it actually rejects are cheap to check:

  - nothing was asked (an empty or whitespace request),
  - the request is a question about the past rather than an action.

The second matters more than it looks. "What did we decide about the
deploy?" is a *recall* request wearing an action's clothes, and routing
it into the action path produces a drafted email nobody wanted. Sending
it back as no-action is how the two paths stay honest about which moment
belongs to which.
"""

from __future__ import annotations

from typing import Optional

from ..models import Intent

# Deliberately conservative: these only fire when the request is a bare
# question, because a request may legitimately begin with a question word
# ("when you get a chance, email Sarah"). Every one of these names a
# PAST utterance -- which is why bare "how", "why" and "where" are absent:
# "how about you email Sarah?" is a request wearing a question's clothes,
# the mirror of the case this box exists to catch.
_RECALL_SHAPED_OPENERS = (
    "what did",
    "what was",
    "what were",
    "when did",
    "when was",
    "where did",
    "where was",
    "who said",
    "who was",
    "who did",
    "why did",
    "how did",
    "did we",
    "did she",
    "did he",
    "did they",
    "was it",
    "remind me what",
    "can you remind me what",
    "tell me what",
)


class IntentFilter:
    def __call__(self, intent: Optional[Intent], spoken: bool = False) -> Optional[Intent]:
        """`spoken=True` for the `auto` press (2026-09-23), where the
        request is a transcript rather than something typed.

        The question mark is the whole of the typed test and none of the
        spoken one: whisper punctuates by guess, so "what did she say
        about the email" arrives flat and would otherwise sail past this
        box on the strength of the word "email" and draft a message
        nobody asked for. Typed text keeps the `?` requirement, where a
        question mark is a choice the user made.
        """
        if intent is None:
            return None

        request = str(intent.payload.get("request", "")).strip()
        if not request:
            return None

        lowered = request.lower()
        if (spoken or lowered.endswith("?")) and lowered.startswith(_RECALL_SHAPED_OPENERS):
            # A question about the past is a recall moment, not an action.
            return None

        return intent
