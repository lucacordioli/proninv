"""The **Pause gate** box -- "wait for silence".

Drawn on the recall diagram as its own box; the action diagram folds the
same behaviour into its Proposal queue's label ("one at a time, at a
pause"). Same behaviour either way, so it lives here once and both paths
use it.

**It is open for anything the user asked for.** A button press or a typed
request means the user is waiting for an answer right now; making them
wait for silence would be absurd. So `Intent.user_initiated` short-
circuits the gate, and in v1 -- where both triggers are explicit -- the
gate is therefore always open. That is not the gate being unnecessary: it
is the gate correctly having nothing to do until the triggers become
proactive, which is the step 08-27 flagged as the harder question. Built
now so that step is a trigger swap rather than a new stage.

**How silence is detected, and its honest limit.** The only signal this
system has is the situation-update stream, and architecture.md section 7
says those are "sent on change rather than on a timer, so an unchanging
situation costs nothing". So the available proxy for silence is *no new
situation update for a while* -- which is what `observe()`/`is_open()`
measure.

That proxy is genuinely imperfect and the imprecision is worth stating:
a person talking steadily about one unchanging topic, in one unchanging
app, produces no situation updates either (window-buffer only fires on
app change, new speaker, or topic drift). The gate would read that as
silence and interrupt mid-sentence -- exactly what it exists to prevent.
Closing that gap needs a real last-speech-turn timestamp from the capture
side, which the Situation does not currently carry.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

from ..models import Intent, Situation

DEFAULT_QUIET_SECONDS = 4.0


class PauseGate:
    def __init__(
        self,
        quiet_seconds: float = DEFAULT_QUIET_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.quiet_seconds = quiet_seconds
        self._clock = clock
        self._last_change_at: Optional[float] = None
        self._last_transcript: Optional[str] = None
        # The study's call is playing (2026-10-14): unasked cards are made and
        # queued but not shown; anything the user asks for still passes.
        self.held = False

    def observe(self, situation: Situation) -> None:
        """Called on every situation update. Resets the quiet timer only
        when the transcript actually changed -- a repeated identical
        update is not new speech.
        """
        if situation.recent_transcript != self._last_transcript:
            self._last_transcript = situation.recent_transcript
            self._last_change_at = self._clock()

    def hold(self, on: bool) -> None:
        """The study's call starts (on) or ends (off). At its end the call has
        just stopped speaking, so the cards made during it may come out at once
        rather than after the usual quiet seconds (2026-10-14)."""
        if self.held and not on:
            self._last_change_at = None
        self.held = on

    def is_open(self, intent: Optional[Intent] = None) -> bool:
        if intent is not None and intent.user_initiated:
            return True
        if self.held:
            return False
        if self._last_change_at is None:
            # Nothing observed yet: no reason to hold anything back.
            return True
        return (self._clock() - self._last_change_at) >= self.quiet_seconds

    def quiet_seconds_so_far(self) -> float:
        if self._last_change_at is None:
            return float("inf")
        return self._clock() - self._last_change_at
