"""The diagram's "Episode segmenter" ("topic + time boundary" in
memory-architecture.svg) and an approximation of event segmentation
theory's boundary signal: a discontinuity, not a fixed clock.

Two triggers, matching the diagram's label literally:

- **Time**: a long pause (temporal discontinuity) — cheap, deterministic.
- **Topic**: the accumulating episode's text and the next row's text
  stop being about the same thing (low cosine similarity via
  libs/text-similarity's hashed embedding).

Speaker identity is recorded on the resulting episode but does not
itself force a cut: real dialogue alternates speakers every turn, so
using speaker-change as a trigger too would over-segment normal
back-and-forth into one-row episodes.

The topic trigger only engages once the accumulated episode has at
least `min_words_for_topic_check` words. This is a deliberate guard, not
an arbitrary knob: the hashed bag-of-words embedding has near-zero
signal on short phrases — "agreed" and "let's ship it" share no tokens
and would score ~0 similarity despite obviously being the same exchange,
which would shatter ordinary short back-and-forth dialogue into
one-utterance episodes if checked utterance-by-utterance. Topic drift is
only a meaningful signal over a longer stretch of accumulated text.
"""

from __future__ import annotations

from text_similarity import cosine_similarity, embed

from memory.models import Episode, Record

from ._common import build_episode


class EventBoundarySegmenter:
    def __init__(
        self,
        pause_threshold_seconds: float = 30.0,
        topic_similarity_threshold: float = 0.1,
        min_words_for_topic_check: int = 12,
    ) -> None:
        self.pause_threshold_seconds = pause_threshold_seconds
        self.topic_similarity_threshold = topic_similarity_threshold
        self.min_words_for_topic_check = min_words_for_topic_check

    def segment(self, rows: list[Record]) -> list[Episode]:
        return [episode for episode, _ in self.segment_with_row_counts(rows)]

    def segment_with_row_counts(self, rows: list[Record]) -> list[tuple[Episode, int]]:
        if not rows:
            return []

        results: list[tuple[Episode, int]] = []
        current: list[Record] = [rows[0]]

        for previous, row in zip(rows, rows[1:]):
            gap_seconds = (row.start_time - previous.end_time).total_seconds()
            is_pause = gap_seconds > self.pause_threshold_seconds
            is_topic_shift = self._is_topic_shift(current, row)

            if is_pause or is_topic_shift:
                results.append((build_episode(current), len(current)))
                current = [row]
            else:
                current.append(row)

        results.append((build_episode(current), len(current)))
        return results

    def _is_topic_shift(self, current_rows: list[Record], next_row: Record) -> bool:
        accumulated_text = " ".join(row.text for row in current_rows)
        if len(accumulated_text.split()) < self.min_words_for_topic_check:
            return False
        if len(next_row.text.split()) < self.min_words_for_topic_check:
            return False

        similarity = cosine_similarity(embed(accumulated_text), embed(next_row.text))
        return similarity < self.topic_similarity_threshold
