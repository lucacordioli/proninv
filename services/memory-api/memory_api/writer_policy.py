"""When the writer may run. Pure: a clock in, a yes/no out.

The writer model is the expensive, GPU-hungry part of capture. Running
it the moment an episode closes (how it worked until 2026-09-22) fights
the press for the GPU and pays per slide; the three modes here are the
app's "Freshness" presets:

    live     as soon as the user has been quiet for `idle_seconds`
    hourly   when quiet, and an hour since the last write -- or the queue
             has grown past `hourly_min_queue`
    nightly  once a day at `nightly_at` local time (the default: cheapest,
             and the overview/synthesis pages carry the whole index)
    idle     while the MACHINE is untouched: a batch of `idle_batch`
             episodes, then `idle_cooldown_seconds` before looking again

`idle` is the only mode that asks the operating system anything. The
other three read "quiet" as "no capture and no press arrived recently",
which says the assistant is not busy -- it does not say the user has
stepped away. The writer is the GPU-hungry part, so the mode that exists
to stay out of the way has to know the difference between a user reading
the screen and a user who is not there (2026-09-23).

It works in batches on purpose: a drain that ran until the queue emptied
would hold the GPU for hours once the user came back, since `due()` is
only re-checked between episodes.

A press (`note_press`) is a signal like a capture (`note_received`): the
idle clock restarts from it. `due()` is never true while paused -- the
app pauses for the length of a press, whatever the mode.
"""

from __future__ import annotations

import logging
import re
import subprocess
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MODES = ("live", "hourly", "nightly", "idle")


def macos_idle_seconds() -> Optional[float]:
    """Seconds since the last keyboard or mouse event, from IOKit.

    `ioreg -c IOHIDSystem` costs ~25 ms and needs no permission, no
    dependency and no TCC prompt -- the alternatives (CGEventSource,
    a PyObjC bridge) need one of the three. `None` on anything that is
    not a Mac, or when the value cannot be read: `idle` mode treats that
    as "cannot tell" and does not write, because guessing the machine is
    free is exactly the mistake the mode exists to avoid.
    """
    try:
        out = subprocess.run(
            ["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=5
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', out)
    if match is None:
        return None
    return int(match.group(1)) / 1_000_000_000


def _aware(when: datetime) -> datetime:
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


def parse_wall_clock(text: str) -> tuple[int, int]:
    """`"HH:MM"` -> (hour, minute); ValueError otherwise."""
    try:
        hh, mm = str(text).strip().split(":")
        hour, minute = int(hh), int(mm)
    except ValueError as exc:
        raise ValueError(f"expected HH:MM, got {text!r}") from exc
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"expected HH:MM, got {text!r}")
    return hour, minute


class WriterPolicy:
    def __init__(
        self,
        mode: str = "nightly",
        idle_seconds: float = 120.0,
        nightly_at: str = "03:00",
        hourly_every_seconds: float = 3600.0,
        hourly_min_queue: int = 30,
        idle_batch: int = 10,
        idle_cooldown_seconds: float = 120.0,
        system_idle: Optional[Callable[[], Optional[float]]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        tz: Optional[tzinfo] = None,
    ) -> None:
        """`tz` is the wall clock `nightly_at` is read on; `None` means the
        machine's local zone (`datetime.astimezone()`), tests inject one."""
        self.mode = self._check_mode(mode)
        self.idle_after_seconds = float(idle_seconds)
        self.nightly_at = parse_wall_clock(nightly_at)
        self.hourly_every_seconds = float(hourly_every_seconds)
        self.hourly_min_queue = int(hourly_min_queue)
        # `idle`: how many episodes one visit writes, and how long it stays
        # away afterwards. The batch is the whole point -- see the module
        # docstring on why an unbounded drain defeats the mode.
        self.idle_batch = int(idle_batch)
        self.idle_cooldown_seconds = float(idle_cooldown_seconds)
        self.system_idle = system_idle or macos_idle_seconds
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._tz = tz
        self.last_received: Optional[datetime] = None
        self.last_press: Optional[datetime] = None
        self.last_drained: Optional[datetime] = None
        # `nightly` needs a reference before the first drain: a fresh
        # start waits for the next `nightly_at`, it does not write at once.
        self.started: datetime = _aware(self._clock())

    # -- signals -----------------------------------------------------------

    def note_received(self, when: Optional[datetime] = None) -> None:
        self.last_received = self._at(when)

    def note_press(self, when: Optional[datetime] = None) -> None:
        self.last_press = self._at(when)

    def note_drained(self, when: Optional[datetime] = None) -> None:
        self.last_drained = self._at(when)

    def set_mode(self, mode: str) -> None:
        self.mode = self._check_mode(mode)

    # -- questions ---------------------------------------------------------

    def idle_seconds(self, now: Optional[datetime] = None) -> Optional[float]:
        """Seconds since the last capture or press; `None` when neither
        has happened yet (a fresh start is as idle as it gets)."""
        marks = [m for m in (self.last_received, self.last_press) if m is not None]
        if not marks:
            return None
        return (self._at(now) - max(marks)).total_seconds()

    def machine_idle_seconds(self) -> Optional[float]:
        """Seconds the MACHINE has been untouched, or `None` when it cannot
        be read. Distinct from `idle_seconds`, which is about capture."""
        try:
            return self.system_idle()
        except Exception:  # a broken probe must never stop the writer thread
            logger.warning("writer policy: the system idle probe failed", exc_info=True)
            return None

    def due(self, queued: int, paused: bool, now: Optional[datetime] = None) -> bool:
        """May the writer run now? Never during a press. The queue length
        only matters to `hourly` (a long queue does not wait the hour)."""
        if paused:
            return False
        now = self._at(now)
        if self.mode == "live":
            return self._idle_enough(now)
        if self.mode == "idle":
            # BOTH kinds of quiet. The machine being untouched is not
            # enough on its own: sitting in a meeting watching someone
            # else's screen share touches no key for an hour, and that is
            # the worst moment to take the GPU. Capture quiet says the
            # assistant is not in the middle of something; machine quiet
            # says the user is not either.
            if not self._idle_enough(now):
                return False
            untouched = self.machine_idle_seconds()
            if untouched is None or untouched < self.idle_after_seconds:
                return False
            if self.last_drained is None:
                return True
            return now - self.last_drained >= timedelta(seconds=self.idle_cooldown_seconds)
        if self.mode == "hourly":
            if not self._idle_enough(now):
                return False
            if queued >= self.hourly_min_queue or self.last_drained is None:
                return True
            return now - self.last_drained >= timedelta(seconds=self.hourly_every_seconds)
        target = self.next_write_at(now)
        return target is not None and target <= now

    def batch_limit(self) -> Optional[int]:
        """How many episodes one drain may write, `None` for no limit.

        Only `idle` sets one: the others are allowed to empty the queue
        because they chose their moment by the clock, while `idle` chose
        it by the user being away and has to give the machine back.
        """
        return self.idle_batch if self.mode == "idle" else None

    def next_write_at(self, now: Optional[datetime] = None, queued: Optional[int] = None) -> Optional[datetime]:
        """The moment the mode is waiting for: `None` for `live` (only idle
        matters), for `idle` (it waits on a condition, not a clock) and for
        `hourly` before its first write; for `nightly` the `nightly_at`
        occurrence not yet consumed by a drain -- in the past when the
        writer is due right now.

        `queued` is for `hourly`: past `hourly_min_queue` the hour is not
        the binding rule any more (`due()` fires at the next quiet moment),
        so showing "next write 20:42" to the user would be a lie -- the
        page showed exactly that on 2026-09-23 with 36 episodes waiting."""
        now = self._at(now)
        if self.mode in ("live", "idle"):
            return None
        if self.mode == "hourly":
            if self.last_drained is None:
                return None
            if queued is not None and queued >= self.hourly_min_queue:
                return None
            return self.last_drained + timedelta(seconds=self.hourly_every_seconds)
        local = now.astimezone(self._tz)
        hour, minute = self.nightly_at
        today = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
        last = today if today <= local else today - timedelta(days=1)
        reference = self.last_drained or self.started
        if last > reference:
            return last
        return last + timedelta(days=1)

    def state(self, queued: int, paused: bool, draining: bool) -> str:
        """One word for the app: paused (a press), writing (a drain is
        running), idle (nothing queued), waiting (queued, not yet due)."""
        if paused:
            return "paused"
        if draining:
            return "writing"
        if queued <= 0:
            return "idle"
        return "waiting"

    # -- helpers -----------------------------------------------------------

    def _idle_enough(self, now: datetime) -> bool:
        idle = self.idle_seconds(now)
        return idle is None or idle >= self.idle_after_seconds

    def _at(self, when: Optional[datetime]) -> datetime:
        return _aware(when if when is not None else self._clock())

    @staticmethod
    def _check_mode(mode: str) -> str:
        mode = str(mode or "").strip().lower()
        if mode not in MODES:
            raise ValueError(f"writer mode must be one of {', '.join(MODES)}; got {mode!r}")
        return mode
