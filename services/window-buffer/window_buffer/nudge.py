"""Keeping raw memory usable during a long session.

Capture runs in batch mode, which is what keeps the machine cool: one
merged long-form whisper pass per run of audio instead of a padded 30 s
encoder window per VAD segment. The price is that screenpipe's sweep
deliberately leaves the last ten minutes alone, so during a lecture the
raw store -- what "what did she just say" and "what was I just reading"
are answered from -- goes blind to the recent past.

A press pays for its own window (the assistant's retranscribe nudge).
This covers the rest: when nothing has arrived for a while, the pipeline
is deferring rather than merely quiet, and the buffer buys back a
bounded slice of the recent past.

Bounded is the whole point. The cost is fixed by the cadence -- one
span every `min_interval_seconds`, microphone only -- not by how much
audio happens to have arrived, which is exactly what realtime
transcription got wrong (2026-09-22). Raising `min_interval_seconds`
halves the cost and samples half as often; it never falls behind,
because the sweep still collects everything older.

`should_nudge` is pure so the decision can be tested without a clock,
a socket or a thread.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class NudgeState:
    """What the loop has to remember between iterations."""

    last_audio_turn_at: Optional[datetime] = None
    last_nudge_at: Optional[datetime] = None


def should_nudge(
    state: NudgeState,
    now: datetime,
    silence_seconds: float,
    min_interval_seconds: float,
    span_seconds: float,
    lag_seconds: float,
) -> Optional[tuple[datetime, datetime]]:
    """The span to transcribe now, or None.

    Three reasons to say no, and they are not the same reason:
      * speech is arriving -- the pipeline is not deferring, so there is
        nothing to buy back;
      * we bought some recently -- the cadence is the cost bound;
      * nothing has ever arrived -- capture may not be running at all,
        and a nudge would be a guess about an empty window.
    """
    if state.last_audio_turn_at is None:
        return None
    if (now - state.last_audio_turn_at).total_seconds() < silence_seconds:
        return None
    if (
        state.last_nudge_at is not None
        and (now - state.last_nudge_at).total_seconds() < min_interval_seconds
    ):
        return None
    end = now - timedelta(seconds=lag_seconds)   # the open chunk is not on disk
    start = end - timedelta(seconds=span_seconds)
    if end <= start:
        return None
    return start, end
