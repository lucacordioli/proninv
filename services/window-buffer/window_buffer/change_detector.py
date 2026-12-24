"""The **Change detector** box — not yet drawn on capture-architecture.svg.

Meaningful-change detection for situation updates (architecture.md
section 7: "sent on change rather than on a timer").

This is the gate on the whole recall path: the assistant reads the
situation stream, so nothing this module declines to emit can ever be
recalled against. Leaving the one decision point that determines whether
the system ever speaks off the architecture diagram was an omission --
see docs/architecture/SERVICES.md.

Three triggers: focused app/window changes, a speaker not previously in
the window appears, or — the addition here — the recent transcript's
*subject* drifts even though neither of the above changed (someone keeps
talking in the same app, to the same people, about something new).

The topic-drift check uses libs/text-similarity's hashed embedding
(shared with services/memory's segmenter — see that package's docstring
for why it's a separate shared library rather than living in either
service). It only engages once both the previous and current recent
transcript have at least `_MIN_WORDS_FOR_TOPIC_CHECK` words — comparing
near-empty or very short transcripts against each other is noise, not
signal, with a bag-of-words stand-in embedding (two empty transcripts
would otherwise register as maximally *different*, not "unchanged",
since a zero vector's cosine similarity with itself is 0, not 1).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from text_similarity import cosine_similarity, embed

from .events import SituationUpdate
from .window_buffer import TurnWindow

# Below this similarity the topic is treated as having shifted. Tuned
# against libs/text-similarity's hashed stand-in, so it moves if that
# embedding is ever swapped for a real one -- which is why it is a
# setting rather than a constant.
_TOPIC_SIMILARITY_THRESHOLD = float(
    os.environ.get("WINDOW_BUFFER_TOPIC_SIMILARITY_THRESHOLD", "") or 0.2
)
# Too few words and the comparison is noise, so no shift is reported.
_MIN_WORDS_FOR_TOPIC_CHECK = int(
    os.environ.get("WINDOW_BUFFER_MIN_WORDS_FOR_TOPIC_CHECK", "") or 8
)


@dataclass(frozen=True)
class SituationState:
    app_name: Optional[str] = None
    window_name: Optional[str] = None
    speaker_ids: frozenset[int] = field(default_factory=frozenset)
    recent_transcript: str = ""


def snapshot(window: TurnWindow) -> SituationState:
    app_name, window_name = window.current_app_window()
    return SituationState(
        app_name=app_name,
        window_name=window_name,
        speaker_ids=frozenset(window.current_speaker_ids()),
        recent_transcript=window.recent_transcript(),
    )


def has_meaningful_change(previous: SituationState, window: TurnWindow) -> bool:
    current = snapshot(window)
    if (current.app_name, current.window_name) != (previous.app_name, previous.window_name):
        return True
    if current.speaker_ids - previous.speaker_ids:
        return True
    if _is_topic_shift(previous.recent_transcript, current.recent_transcript):
        return True
    return False


def _is_topic_shift(previous_transcript: str, current_transcript: str) -> bool:
    if len(previous_transcript.split()) < _MIN_WORDS_FOR_TOPIC_CHECK:
        return False
    if len(current_transcript.split()) < _MIN_WORDS_FOR_TOPIC_CHECK:
        return False

    similarity = cosine_similarity(embed(previous_transcript), embed(current_transcript))
    return similarity < _TOPIC_SIMILARITY_THRESHOLD


def build_situation_update(window: TurnWindow, as_of: datetime) -> SituationUpdate:
    app_name, window_name = window.current_app_window()
    return SituationUpdate(
        as_of=as_of,
        app_name=app_name,
        window_name=window_name,
        active_speaker_ids=sorted(window.current_speaker_ids()),
        recent_transcript=window.recent_transcript(),
    )
