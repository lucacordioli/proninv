"""The writer policy, one mode at a time, on an injected clock."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from memory_api.writer_policy import WriterPolicy, parse_wall_clock

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, at=T0):
        self.at = at

    def __call__(self):
        return self.at

    def advance(self, **kwargs):
        self.at += timedelta(**kwargs)
        return self.at


def test_live_waits_for_the_idle_window_and_a_press_restarts_it() -> None:
    clock = Clock()
    p = WriterPolicy(mode="live", idle_seconds=120, clock=clock)
    assert p.idle_seconds() is None and p.due(queued=1, paused=False)   # a fresh start is idle

    p.note_received()
    assert not p.due(1, False)
    clock.advance(seconds=119)
    assert not p.due(1, False) and p.idle_seconds() == 119
    clock.advance(seconds=1)
    assert p.due(1, False)

    p.note_press()
    assert not p.due(1, False)
    clock.advance(seconds=120)
    assert p.due(1, False)
    assert not p.due(1, paused=True)
    assert p.next_write_at() is None


def test_hourly_by_time_and_by_queue_size() -> None:
    clock = Clock()
    p = WriterPolicy(mode="hourly", idle_seconds=120, hourly_every_seconds=3600, hourly_min_queue=30, clock=clock)
    p.note_received()
    clock.advance(seconds=120)
    assert p.due(1, False)                     # never drained: the first quiet moment
    p.note_drained()
    assert not p.due(1, False)
    assert p.next_write_at() == clock.at + timedelta(hours=1)

    clock.advance(minutes=30)
    assert not p.due(29, False)
    assert p.due(30, False)                    # a long queue does not wait the hour
    clock.advance(minutes=30)
    assert p.due(1, False)

    p.note_received()                          # but never while the user is busy
    assert not p.due(100, False)


def test_nightly_waits_for_the_wall_clock_in_the_given_zone() -> None:
    rome = ZoneInfo("Europe/Rome")
    clock = Clock(datetime(2026, 8, 22, 10, 0, tzinfo=rome))
    p = WriterPolicy(mode="nightly", nightly_at="03:00", clock=clock, tz=rome)

    assert not p.due(5, False)                 # a fresh start does not write at once
    assert p.next_write_at() == datetime(2026, 8, 23, 3, 0, tzinfo=rome)
    clock.at = datetime(2026, 8, 23, 2, 59, tzinfo=rome)
    assert not p.due(5, False)
    clock.at = datetime(2026, 8, 23, 3, 0, tzinfo=rome)
    assert p.due(5, False)
    assert p.next_write_at() == datetime(2026, 8, 23, 3, 0, tzinfo=rome)   # in the past: due now
    clock.at = datetime(2026, 8, 23, 9, 0, tzinfo=rome)
    assert p.due(5, False)                     # still due: nothing drained since 03:00

    p.note_drained()
    assert not p.due(5, False)
    assert p.next_write_at() == datetime(2026, 8, 24, 3, 0, tzinfo=rome)
    assert not p.due(5, paused=True, now=datetime(2026, 8, 24, 3, 0, tzinfo=rome))


def test_nightly_reads_the_wall_clock_of_its_zone_not_utc() -> None:
    tokyo = ZoneInfo("Asia/Tokyo")   # UTC+9: 03:00 Tokyo is 18:00 UTC the day before
    clock = Clock(datetime(2026, 8, 22, 10, 0, tzinfo=timezone.utc))
    p = WriterPolicy(mode="nightly", nightly_at="03:00", clock=clock, tz=tokyo)

    assert p.next_write_at() == datetime(2026, 8, 22, 18, 0, tzinfo=timezone.utc)


def test_a_drain_seeded_from_before_the_restart_keeps_the_window_shut() -> None:
    clock = Clock(datetime(2026, 8, 23, 9, 0, tzinfo=timezone.utc))
    p = WriterPolicy(mode="nightly", nightly_at="03:00", clock=clock, tz=timezone.utc)
    p.note_drained(datetime(2026, 8, 23, 3, 1, tzinfo=timezone.utc))
    assert not p.due(5, False)
    # ...but a night the laptop slept through is caught up at the next start
    p.note_drained(datetime(2026, 8, 22, 3, 1, tzinfo=timezone.utc))
    assert p.due(5, False)


def test_set_mode_and_state() -> None:
    p = WriterPolicy(clock=Clock())
    assert p.mode == "nightly"
    p.set_mode("LIVE")
    assert p.mode == "live"
    with pytest.raises(ValueError):
        p.set_mode("weekly")
    with pytest.raises(ValueError):
        WriterPolicy(nightly_at="3pm")
    assert parse_wall_clock("03:00") == (3, 0)

    assert p.state(queued=3, paused=True, draining=False) == "paused"
    assert p.state(queued=3, paused=False, draining=True) == "writing"
    assert p.state(queued=0, paused=False, draining=False) == "idle"
    assert p.state(queued=3, paused=False, draining=False) == "waiting"


# --- `idle`: write while the user is away (2026-09-23) -------------------------


class Machine:
    """The system-idle probe, injected. `None` is "cannot tell"."""

    def __init__(self, untouched=None):
        self.untouched = untouched
        self.asked = 0

    def __call__(self):
        self.asked += 1
        return self.untouched


def idle_policy(clock, machine, **kw):
    return WriterPolicy(
        mode="idle", idle_seconds=120, idle_batch=10, idle_cooldown_seconds=120,
        system_idle=machine, clock=clock, **kw,
    )


def test_idle_needs_the_machine_untouched_not_just_quiet_capture() -> None:
    """The distinction the mode exists for: sitting in a meeting watching a
    screen share touches no key for an hour, and capture may well be quiet
    too -- but that is the worst moment to take the GPU."""
    clock = Clock()
    machine = Machine(untouched=0)
    p = idle_policy(clock, machine)
    p.note_received()
    clock.advance(seconds=200)          # capture has been quiet a while

    assert not p.due(5, False), "the Mac is in use"

    machine.untouched = 119
    assert not p.due(5, False), "119 s is under the 120 s window"

    machine.untouched = 120
    assert p.due(5, False)


def test_idle_still_waits_for_capture_to_go_quiet() -> None:
    clock = Clock()
    p = idle_policy(clock, Machine(untouched=6000))
    p.note_received()

    assert not p.due(5, False), "a capture just arrived, whatever the keyboard says"

    clock.advance(seconds=120)
    assert p.due(5, False)


def test_idle_never_writes_when_it_cannot_read_the_machine() -> None:
    """`None` means the probe failed or this is not a Mac. Guessing the
    machine is free is the one mistake this mode must not make."""
    clock = Clock()
    p = idle_policy(clock, Machine(untouched=None))
    p.note_received()
    clock.advance(seconds=600)

    assert not p.due(5, False)


def test_a_broken_probe_is_survivable_not_fatal() -> None:
    def explode():
        raise OSError("ioreg went away")

    clock = Clock()
    p = idle_policy(clock, explode)
    p.note_received()
    clock.advance(seconds=600)

    assert p.machine_idle_seconds() is None
    assert not p.due(5, False)


def test_idle_writes_a_batch_then_stays_away_for_the_cooldown() -> None:
    clock = Clock()
    p = idle_policy(clock, Machine(untouched=6000))
    p.note_received()
    clock.advance(seconds=120)
    assert p.due(50, False) and p.batch_limit() == 10

    p.note_drained()
    assert not p.due(40, False), "just wrote a batch; leave the machine alone"
    clock.advance(seconds=119)
    assert not p.due(40, False)
    clock.advance(seconds=1)
    assert p.due(40, False), "cooldown over, the Mac is still untouched"


def test_only_idle_caps_the_batch() -> None:
    clock = Clock()
    for mode in ("live", "hourly", "nightly"):
        assert WriterPolicy(mode=mode, clock=clock).batch_limit() is None
    assert WriterPolicy(mode="idle", idle_batch=10, clock=clock).batch_limit() == 10


def test_idle_waits_on_a_condition_so_it_has_no_clock_time() -> None:
    clock = Clock()
    p = idle_policy(clock, Machine(untouched=6000))
    assert p.next_write_at() is None, "there is no hour to show the user"


def test_idle_is_never_due_while_paused() -> None:
    clock = Clock()
    p = idle_policy(clock, Machine(untouched=6000))
    p.note_received()
    clock.advance(seconds=600)
    assert not p.due(5, paused=True)


def test_hourly_shows_no_hour_when_the_queue_is_the_binding_rule() -> None:
    """The page said "next write 20:42" with 36 episodes waiting (2026-09-23)
    -- but past `hourly_min_queue` the writer fires at the next quiet
    moment, so the hour was not what it was waiting for."""
    clock = Clock()
    p = WriterPolicy(mode="hourly", idle_seconds=120, hourly_every_seconds=3600, hourly_min_queue=30, clock=clock)
    p.note_received()
    clock.advance(seconds=120)
    p.note_drained()
    assert p.next_write_at(queued=1) == clock.at + timedelta(hours=1)
    assert p.next_write_at(queued=30) is None, "the queue decides now, not the clock"
    assert p.next_write_at() == clock.at + timedelta(hours=1), "a caller that does not know the queue keeps the hour"
