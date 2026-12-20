"""Cursor persistence.

Screenpipe's HTTP API filters by timestamp (start_time/end_time), not by
row id, so the cursor is timestamp-based. Because a re-query with an
inclusive lower bound can return the same boundary row twice, we also
keep a small "already emitted at this exact timestamp" dedup set that is
cleared whenever the cursor timestamp actually advances.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _epoch() -> datetime:
    return datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass
class CursorState:
    last_ocr_ts: datetime = field(default_factory=_epoch)
    last_audio_ts: datetime = field(default_factory=_epoch)
    # Dedup keys for rows already emitted exactly at last_ocr_ts / last_audio_ts.
    seen_frame_ids_at_cursor: frozenset[int] = field(default_factory=frozenset)
    seen_audio_keys_at_cursor: frozenset[tuple[str, str]] = field(default_factory=frozenset)

    def to_json(self) -> str:
        return json.dumps(
            {
                "last_ocr_ts": self.last_ocr_ts.isoformat(),
                "last_audio_ts": self.last_audio_ts.isoformat(),
                "seen_frame_ids_at_cursor": sorted(self.seen_frame_ids_at_cursor),
                "seen_audio_keys_at_cursor": sorted(self.seen_audio_keys_at_cursor),
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, raw: str) -> "CursorState":
        data = json.loads(raw)
        return cls(
            last_ocr_ts=datetime.fromisoformat(data["last_ocr_ts"]),
            last_audio_ts=datetime.fromisoformat(data["last_audio_ts"]),
            seen_frame_ids_at_cursor=frozenset(data.get("seen_frame_ids_at_cursor", [])),
            seen_audio_keys_at_cursor=frozenset(
                tuple(pair) for pair in data.get("seen_audio_keys_at_cursor", [])
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "CursorState":
        if not path.exists():
            return cls()
        return cls.from_json(path.read_text())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
