"""The window buffer's driver: owns the continuous loop, calls
turn_assembler.run_once() on an interval, feeds results into the window,
and decides what to emit.

`step()` is the pure, one-iteration core (no sleeping, no I/O beyond what
callers already fetched) — this is what tests exercise. `run_forever()` is
a thin wrapper around it: fetch, step, sink, persist, sleep, repeat. This
is also where the long-running loop enters the system; turn_assembler
itself stays a one-shot `run_once` used as a library here.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from turn_assembler import CursorState, Modality, ScreenpipeClient, Turn, run_once

from .events import IngestEvent, SituationUpdate
from .heartbeat import beat
from .sink import append_ingest, append_situation
from .change_detector import SituationState, build_situation_update, has_meaningful_change, snapshot
from .nudge import NudgeState, should_nudge
from .window_buffer import TurnWindow

logger = logging.getLogger(__name__)


class Backoff:
    """How long to wait after a poll that could not reach screenpipe.

    Until 2026-09-25 a refused connection (screenpipe off, or still
    starting) or a 403 (a fake screenpipe on the port during a test) was
    an uncaught traceback that ended the process, and the supervisor
    restarted it on ITS backoff: twenty tracebacks in a day, every one of
    them the same shape, hiding anything that mattered. Now the loop
    logs the first failure once, doubles the wait up to `cap_seconds`,
    and says so once more when the poll comes back. Pure, so it is
    tested without a clock."""

    def __init__(self, base_seconds: float, cap_seconds: float = 60.0) -> None:
        self.base = float(base_seconds)
        self.cap = max(self.base, float(cap_seconds))
        self.failures = 0

    def failed(self, exc: BaseException) -> float:
        """Record one failed poll; returns how long to sleep before the next."""
        self.failures += 1
        wait = min(self.cap, self.base * (2 ** (self.failures - 1)))
        if self.failures == 1:
            logger.warning("screenpipe unreachable (%s); retrying, backing off to %.0f s", exc, self.cap)
        else:
            logger.debug("screenpipe still unreachable (%d): %s", self.failures, exc)
        return wait

    def succeeded(self) -> None:
        if self.failures:
            logger.info("screenpipe reachable again after %d failed polls", self.failures)
        self.failures = 0


def step(
    window: TurnWindow,
    situation_state: SituationState,
    new_turns: list[Turn],
    now: datetime,
) -> tuple[list[IngestEvent], SituationUpdate | None, SituationState]:
    """One iteration's worth of logic: add new turns to the window (1:1
    ingest events), then check whether the resulting window represents a
    meaningful change worth a situation update.
    """
    ingest_events = [IngestEvent(turn=turn) for turn in new_turns]
    for turn in new_turns:
        window.add(turn, now=now)
    window.evict(now)

    if has_meaningful_change(situation_state, window):
        situation_update = build_situation_update(window, now)
        situation_state = snapshot(window)
    else:
        situation_update = None

    return ingest_events, situation_update, situation_state


def _latest_speech(turns: list[Turn]) -> Optional[datetime]:
    """When the newest speech turn in this batch started. Screen turns do
    not count: OCR keeps flowing while audio is deferred, so counting
    them would hide exactly the silence we are looking for."""
    spoken = [t.start_time for t in turns if t.modality == Modality.SPEECH]
    return max(spoken) if spoken else None


def run_forever(
    screenpipe_base_url: str,
    state_dir: Path,
    window_seconds: float = 180.0,
    poll_interval_seconds: float = 5.0,
    nudge_silence_seconds: float = 90.0,
    nudge_min_interval_seconds: float = 180.0,
    nudge_span_seconds: float = 180.0,
    nudge_lag_seconds: float = 15.0,
) -> None:
    cursor_path = state_dir / "cursor.json"
    ingest_path = state_dir / "ingest_events.jsonl"
    situation_path = state_dir / "situation_updates.jsonl"

    cursor = CursorState.load(cursor_path)
    window = TurnWindow(window_seconds=window_seconds)
    situation_state = SituationState()
    nudge_state = NudgeState()
    # One worker, and never a second call while one is in flight: the
    # cadence is the cost bound, and transcription must not pile up
    # behind itself. It runs off the loop so a slow pass never delays
    # delivering turns -- a press is waiting on those (2026-09-22).
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="raw-nudge")
    in_flight: Optional[Future] = None

    backoff = Backoff(poll_interval_seconds)
    with ScreenpipeClient(base_url=screenpipe_base_url) as client:
        while True:
            try:
                new_turns, cursor = run_once(screenpipe_base_url, cursor, client=client)
            except (httpx.HTTPError, ValueError) as exc:
                # httpx.HTTPError covers refused connections, timeouts and
                # raise_for_status(); ValueError a body that is not JSON.
                # Anything else is a bug and should still crash loudly.
                beat(state_dir, "window-buffer", ok=False, error=f"screenpipe: {type(exc).__name__}")
                time.sleep(backoff.failed(exc))
                continue
            backoff.succeeded()
            now = datetime.now(timezone.utc)

            if (spoken_at := _latest_speech(new_turns)) is not None:
                nudge_state.last_audio_turn_at = max(
                    spoken_at, nudge_state.last_audio_turn_at or spoken_at
                )
            elif nudge_state.last_audio_turn_at is None:
                # Nothing has ever been heard: start the silence clock now
                # rather than nudging into an empty window on the first pass.
                nudge_state.last_audio_turn_at = now

            if in_flight is None or in_flight.done():
                span = should_nudge(
                    nudge_state, now,
                    silence_seconds=nudge_silence_seconds,
                    min_interval_seconds=nudge_min_interval_seconds,
                    span_seconds=nudge_span_seconds,
                    lag_seconds=nudge_lag_seconds,
                )
                if span is not None:
                    nudge_state.last_nudge_at = now
                    # Microphone only: in a lecture the room mic carries the
                    # speaker, and leaving system audio to the sweep halves
                    # what this costs.
                    in_flight = pool.submit(
                        client.retranscribe, span[0], span[1], True, True
                    )

            ingest_events, situation_update, situation_state = step(
                window, situation_state, new_turns, now
            )

            if ingest_events:
                append_ingest(ingest_events, ingest_path)
            if situation_update is not None:
                append_situation([situation_update], situation_path)

            cursor.save(cursor_path)
            beat(state_dir, "window-buffer", ok=True)
            time.sleep(poll_interval_seconds)
