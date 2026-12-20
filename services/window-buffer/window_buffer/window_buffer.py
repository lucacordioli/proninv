"""The **Window buffer** box — "recent turns" in capture-architecture.svg.

A bounded time-window of the turns that just happened.

Time-based, not count-based: a burst of screen turns must not evict a
recent speech turn just because it's numerous.
"""

from __future__ import annotations

import os
from collections import deque
from datetime import datetime, timedelta
from typing import Optional

from turn_assembler.models import ScreenTurn, SpeechTurn, Turn

# The transcript tail carried on a situation update. The evaluation
# harness has to shape its queries the same way, but services/memory is
# server-side and never imports this capture-side package, so it reads
# the same variable rather than importing this constant -- see
# services/memory/memory/eval/query_shape.py. Set it in one place and
# both move; leave it unset and both are 280.
DEFAULT_TRANSCRIPT_CHARS = int(os.environ.get("WINDOW_BUFFER_TRANSCRIPT_CHARS", "") or 280)


class TurnWindow:
    def __init__(self, window_seconds: float = 180.0) -> None:
        self.window_seconds = window_seconds
        self._turns: deque[Turn] = deque()

    def add(self, turn: Turn, now: Optional[datetime] = None) -> None:
        self._turns.append(turn)
        self.evict(now or turn.start_time)

    def evict(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=self.window_seconds)
        while self._turns and self._turns[0].start_time < cutoff:
            self._turns.popleft()

    def current_turns(self) -> list[Turn]:
        return list(self._turns)

    def current_app_window(self) -> tuple[Optional[str], Optional[str]]:
        """Most recent screen turn's (app_name, window_name) in the window."""
        for turn in reversed(self._turns):
            if isinstance(turn, ScreenTurn):
                return turn.app_name, turn.window_name
        return None, None

    def current_speaker_ids(self) -> set[int]:
        return {
            turn.speaker_id
            for turn in self._turns
            if isinstance(turn, SpeechTurn) and turn.speaker_id is not None
        }

    def recent_transcript(self, max_chars: int = DEFAULT_TRANSCRIPT_CHARS) -> str:
        parts = [turn.transcript for turn in self._turns if isinstance(turn, SpeechTurn)]
        joined = " ".join(parts)
        if len(joined) <= max_chars:
            return joined
        return joined[-max_chars:]

    def __len__(self) -> int:
        return len(self._turns)
