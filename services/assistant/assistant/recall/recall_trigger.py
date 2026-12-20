"""The **Recall trigger** box -- "T1: a past-memory cue?".

Two implementations, one interface, and the v1 default is the cheap one
on purpose.

`ButtonRecallTrigger` is what the first design review asked for: "start with a
button-triggered recall, rather than full proactive recall. When
triggered, use the last X seconds of conversation as context." A button
press *is* the cue, so there is no T1 call and no judgement to get wrong
-- which isolates everything downstream. If a card is bad in v1, the
retrieval or the gate is why; the trigger cannot be.

`CueRecallTrigger` is the real T1 box: it reads the situation and decides
on its own whether this moment points backward at something. It is the
step from button-triggered to genuinely proactive, and 08-27 flagged that
deciding *when* to surface is the harder open question. It is stubbed
here deliberately -- the interface exists so the proactive version is a
swap, not a rewrite, and building it before the rest of the path works
would mean tuning a classifier against a pipeline that cannot yet show
whether its output was any good.
"""

from __future__ import annotations

from typing import Optional

from ..models import Intent, Situation


class ButtonRecallTrigger:
    """Fires whenever the user asks. The only judgement is refusing an
    empty situation -- there is nothing to build a query from.
    """

    def __call__(self, situation: Situation) -> Optional[Intent]:
        if situation.is_empty():
            return None
        return Intent(
            kind="recall",
            situation=situation,
            reason="user pressed recall",
            user_initiated=True,
        )


class CueRecallTrigger:
    """T1 -- the proactive trigger. Without a reader it is not built and
    raises, as it always has (see the module docstring), rather than
    returning None, so it can never be silently mistaken for a trigger that
    simply never fires.

    With a reader (study mode, condition "proactive", 2026-10-05) it fires
    when the reader hears someone trying to recall something
    (pipeline/proactive_loop.py `ProactiveReader`). The intent is not
    user-initiated, so the Pause gate holds its card for a pause and the
    Novelty gate's suppression applies.
    """

    def __init__(self, reader=None) -> None:
        self.reader = reader

    def __call__(self, situation: Situation) -> Optional[Intent]:
        if self.reader is None:
            raise NotImplementedError(
                "Proactive cue detection is the deliberate next step after the "
                "button-triggered path works end to end (first design review). "
                "Use ButtonRecallTrigger."
            )
        if situation.is_empty():
            return None
        reading = self.reader(situation.recent_transcript)
        if reading.kind != "offer_recall":
            return None
        return Intent(
            kind="recall",
            situation=situation,
            reason="heard someone trying to recall (unprompted)",
            user_initiated=False,
        )
