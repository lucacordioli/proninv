"""AXIS 2 — how a transcript is cut into episodes. Fixed-window and
event-boundary segmenters both implement this; more (e.g. a real
topic-shift detector) can be added later without touching the pipeline.
"""

from __future__ import annotations

from typing import Protocol

from memory.models import Episode, Record


class Segmenter(Protocol):
    def segment(self, rows: list[Record]) -> list[Episode]: ...

    def segment_with_row_counts(self, rows: list[Record]) -> list[tuple[Episode, int]]:
        """Same result as segment(), paired with how many source rows
        each episode consumed. Needed by services/memory-api's live,
        incremental use: Episode itself doesn't preserve which rows
        produced it, and reconstructing that from timestamps alone is
        unreliable if two rows across different episodes ever share an
        exact start_time. segment() stays the primary interface (used by
        the batch pipeline, which doesn't need row counts); this is
        additive.
        """
        ...
