"""The naive baseline segmenter: cuts on a fixed wall-clock duration,
regardless of pauses, speaker changes, or topic. Exists specifically to
be compared against event_boundary (and eventually a real topic-shift
segmenter) — architecture.md section 12 explicitly calls for comparing
the full/event-aware representation against fixed-window segmentation.
"""

from __future__ import annotations

from memory.models import Episode, Record

from ._common import build_episode


class FixedWindowSegmenter:
    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds

    def segment(self, rows: list[Record]) -> list[Episode]:
        return [episode for episode, _ in self.segment_with_row_counts(rows)]

    def segment_with_row_counts(self, rows: list[Record]) -> list[tuple[Episode, int]]:
        if not rows:
            return []

        results: list[tuple[Episode, int]] = []
        current: list[Record] = []
        window_start = rows[0].start_time

        for row in rows:
            elapsed = (row.start_time - window_start).total_seconds()
            if elapsed >= self.window_seconds and current:
                results.append((build_episode(current), len(current)))
                current = []
                window_start = row.start_time
            current.append(row)

        if current:
            results.append((build_episode(current), len(current)))
        return results
