"""The last N ingested turns, kept for the button.

The second design review: "the user presses a button and keeps talking; the
question is taken from what follows the press". The situation update is
the wrong primitive for that -- it is a tail of the minutes *before* a
moment, emitted only on topic change. What the press needs is every
speech turn that started *after* a timestamp, and `POST /ingest` already
receives every turn, 1:1. So the API keeps a bounded ring of the most
recent ones and answers `GET /turns?since=...` from it.

Rebuilt from the durable ingest log at startup, the same way the dedup
set and the latest situation are (dedup.py): a restart must not make
the last minute of speech vanish. No store query, no model call.
"""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .requests import IngestRequest, SpeechTurnRequest


class RecentTurns:
    def __init__(self, max_turns: int = 500) -> None:
        self._turns: deque[dict[str, Any]] = deque(maxlen=max_turns)

    def add(self, request: IngestRequest) -> None:
        turn = request.turn
        if not isinstance(turn, SpeechTurnRequest):
            return   # screen text is not "what was said"
        self._turns.append(
            {
                "event_id": str(request.event_id),
                "start_time": _aware(turn.start_time),
                "end_time": _aware(turn.end_time),
                "speaker_id": turn.speaker_id,
                "speaker_label": turn.speaker_name or turn.speaker_label,
                "text": turn.transcript,
            }
        )

    def since(self, when: datetime) -> list[dict[str, Any]]:
        """Turns that started after `when`, oldest first. Ordered by
        start time, not arrival: the forwarder may deliver a batch."""
        when = _aware(when)
        hits = [t for t in self._turns if t["start_time"] > when]
        hits.sort(key=lambda t: t["start_time"])
        return [_wire(t) for t in hits]

    def __len__(self) -> int:
        return len(self._turns)

    @classmethod
    def from_log(cls, log_path: Path, max_turns: int = 500) -> "RecentTurns":
        recent = cls(max_turns=max_turns)
        if not log_path.exists():
            return recent
        # Only the tail can matter; the ring keeps the last `max_turns`.
        for line in _tail_lines(log_path.read_text().splitlines(), max_turns):
            try:
                recent.add(IngestRequest.model_validate_json(line))
            except Exception:
                continue   # a malformed line is not a reason to refuse the rest
        return recent


def _tail_lines(lines: Iterable[str], n: int) -> list[str]:
    kept = [line for line in lines if line.strip()]
    return kept[-n:] if n else kept


def _aware(when: datetime) -> datetime:
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


def _wire(turn: dict[str, Any]) -> dict[str, Any]:
    out = dict(turn)
    out["start_time"] = turn["start_time"].isoformat()
    out["end_time"] = turn["end_time"].isoformat()
    return out


def parse_since(value: Optional[str]) -> datetime:
    if not value:
        raise ValueError("since is required (ISO 8601)")
    return _aware(datetime.fromisoformat(value.replace("Z", "+00:00")))
