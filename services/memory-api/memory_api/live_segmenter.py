"""Incremental wrapper around the existing *batch* Segmenter
(memory.segmenter), which only knows how to cut a fixed list of rows —
it has no notion of "one more row just arrived."

On every new row, the whole buffer is re-segmented. `Segmenter.segment()`
only ever merges *consecutive* rows and never revisits an earlier
boundary once found, so every episode it returns except the last is
guaranteed closed — no future row can ever merge into it. Those get
flushed (distilled + written) immediately; only the still-open last
episode's rows stay buffered.

Reconstructing which original rows belong to the still-open episode uses
`segment_with_row_counts()`, not timestamp comparison: Episode doesn't
carry back a reference to its source rows, and an earlier version of
this module reconstructed the boundary by comparing `row.start_time` to
the pending episode's own start — which is wrong the moment two rows
across *different* episodes share the exact same start_time (a row
already accounted for in a closed, already-distilled episode gets
incorrectly kept in the buffer and can be distilled again later).
`segment_with_row_counts()` reports exactly how many source rows each
episode consumed, so the split is exact arithmetic, not a guess.

A stale, never-followed-up episode (nothing else ever arrives) would
otherwise never close — `flush_if_stale()` force-closes it after
`stale_after_seconds` of no new rows. The clock is injectable so tests
don't need real sleeps.
"""

from __future__ import annotations

import time
from typing import Callable

from memory.models import Episode, Record
from memory.segmenter.base import Segmenter


class LiveSegmenter:
    def __init__(
        self,
        segmenter: Segmenter,
        on_closed_episode: Callable[[Episode], None],
        stale_after_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._segmenter = segmenter
        self._on_closed_episode = on_closed_episode
        self._stale_after_seconds = stale_after_seconds
        self._clock = clock
        self._buffer: list[Record] = []
        self._last_row_received_at: float | None = None

    def add_record(self, row: Record) -> None:
        self._buffer.append(row)
        self._last_row_received_at = self._clock()
        self._flush_closed_episodes()

    def flush_if_stale(self) -> None:
        if not self._buffer or self._last_row_received_at is None:
            return
        if self._clock() - self._last_row_received_at >= self._stale_after_seconds:
            self.force_flush_all()

    def force_flush_all(self) -> None:
        """Closes every episode currently in the buffer, including the
        one that would otherwise still be considered open.
        """
        if not self._buffer:
            return
        for episode, _ in self._segmenter.segment_with_row_counts(self._buffer):
            self._on_closed_episode(episode)
        self._buffer = []
        self._last_row_received_at = None

    @property
    def pending_row_count(self) -> int:
        return len(self._buffer)

    @property
    def pending_rows(self) -> list[Record]:
        """The rows of the still-open episode: captured, not yet written."""
        return list(self._buffer)

    def _flush_closed_episodes(self) -> None:
        episodes_with_counts = self._segmenter.segment_with_row_counts(self._buffer)
        if len(episodes_with_counts) <= 1:
            return  # still just one open episode — nothing to close yet

        closed = episodes_with_counts[:-1]
        for episode, _ in closed:
            self._on_closed_episode(episode)

        closed_row_count = sum(count for _, count in closed)
        self._buffer = self._buffer[closed_row_count:]
