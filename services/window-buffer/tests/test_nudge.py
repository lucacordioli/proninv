"""The paced catch-up decision: when to buy back recent audio.

Pure, so it is tested without a clock, a socket or a thread.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from window_buffer.nudge import NudgeState, should_nudge

T0 = datetime(2026, 9, 22, 18, 0, 0, tzinfo=timezone.utc)

DEFAULTS = dict(
    silence_seconds=90.0,
    min_interval_seconds=180.0,
    span_seconds=180.0,
    lag_seconds=15.0,
)


def test_silence_long_enough_buys_back_the_recent_past() -> None:
    state = NudgeState(last_audio_turn_at=T0)
    now = T0 + timedelta(seconds=120)

    span = should_nudge(state, now, **DEFAULTS)

    assert span is not None
    start, end = span
    # Never the chunk still being written.
    assert end == now - timedelta(seconds=15)
    assert end - start == timedelta(seconds=180)


def test_speech_still_arriving_costs_nothing() -> None:
    # The pipeline is not deferring, so there is nothing to buy back.
    state = NudgeState(last_audio_turn_at=T0 + timedelta(seconds=60))
    assert should_nudge(state, T0 + timedelta(seconds=90), **DEFAULTS) is None


def test_the_cadence_is_the_cost_bound() -> None:
    state = NudgeState(
        last_audio_turn_at=T0,
        last_nudge_at=T0 + timedelta(seconds=100),
    )
    # Silent long enough, but bought some 60 s ago: too soon.
    assert should_nudge(state, T0 + timedelta(seconds=160), **DEFAULTS) is None
    # Once the interval has passed, it fires again.
    assert should_nudge(state, T0 + timedelta(seconds=281), **DEFAULTS) is not None


def test_nothing_ever_heard_is_not_silence() -> None:
    # Capture may simply not be running; nudging would be a guess about
    # an empty window.
    assert should_nudge(NudgeState(), T0 + timedelta(hours=2), **DEFAULTS) is None


def test_a_zero_span_is_never_requested() -> None:
    state = NudgeState(last_audio_turn_at=T0)
    opts = dict(DEFAULTS, span_seconds=0.0)
    assert should_nudge(state, T0 + timedelta(seconds=120), **opts) is None
