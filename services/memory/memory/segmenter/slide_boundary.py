"""A segmenter for lectures: an episode is one slide's worth of talk.

`event_boundary` was tuned on meeting turns -- it cuts on a pause, a
speaker change plus a topic shift -- and on a lecturer's monologue it
cut five minutes into sixteen one-sentence episodes (the 063499 excerpt,
2026-09-11). A lecture has a better boundary of its own: the slide. The
capture chain delivers a screen record every time the screen changes,
so a new screen record with different text is where the next episode
starts, and everything said while a slide stays up belongs to it.

Two guards keep episodes readable without a slide signal:

- `max_seconds`: a slide that stays up for a long time (a demo, a
  discussion) is cut at this length so an episode stays a page, not a
  chapter;
- `min_seconds`: a slide flipped through in a few seconds does not get
  an episode of its own; it joins the next one, so a quick "next slide"
  never yields a one-line episode.

A speech-only stream (no screen records at all) degrades to fixed
windows of `max_seconds`.
"""

from __future__ import annotations

import re

from memory.models import Episode, Record

from ._common import build_episode

_TOKEN = re.compile(r"[a-z0-9]{2,}")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def _same_slide(a: str, b: str, threshold: float) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= threshold


class SlideBoundarySegmenter:
    def __init__(
        self,
        max_seconds: float = 300.0,
        min_seconds: float = 20.0,
        same_slide_threshold: float = 0.7,
    ) -> None:
        self.max_seconds = max_seconds
        self.min_seconds = min_seconds
        self.same_slide_threshold = same_slide_threshold

    def segment(self, rows: list[Record]) -> list[Episode]:
        return [episode for episode, _ in self.segment_with_row_counts(rows)]

    def segment_with_row_counts(self, rows: list[Record]) -> list[tuple[Episode, int]]:
        if not rows:
            return []

        results: list[tuple[Episode, int]] = []
        current: list[Record] = []
        current_slide: str | None = None
        window_start = rows[0].start_time

        for row in rows:
            elapsed = (row.start_time - window_start).total_seconds()
            new_slide = (
                row.modality == "screen"
                and current_slide is not None
                and not _same_slide(row.text, current_slide, self.same_slide_threshold)
            )
            cut = current and (
                (new_slide and elapsed >= self.min_seconds) or elapsed >= self.max_seconds
            )
            if cut:
                results.append((build_episode(current), len(current)))
                current = []
                window_start = row.start_time
            if row.modality == "screen":
                if current_slide is None or not _same_slide(row.text, current_slide, self.same_slide_threshold):
                    current_slide = row.text
            current.append(row)

        if current:
            results.append((build_episode(current), len(current)))
        return results
