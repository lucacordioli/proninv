"""Episodes — "immutable text" in memory-architecture.svg. A separate,
fixed store alongside whichever Claim-index backend is active (not part
of the 3-way experiment axis).

Real from the start (`FileEpisodeStore`), not just a stub: the whole
point is auditability -- being able to trace a Claim back to the exact
Episode text it was distilled from, via `claim.episode_id`. Wired into
`distill_episode()` (pipeline.py) by default, for both the batch
pipeline and memory-api's live path, since that's the entire value of
the feature; there's no "opt-in" version of auditability.

(memory-architecture.svg's diagram also shows a "Frames" box alongside
this one, for raw visual content -- deliberately not implemented here.
This system is text-first throughout: any future visual capture gets
converted to text on the capture side, per architecture.md's own design
(§4, video captioning), not stored as bytes anywhere near memory.)

One plain JSON file per episode (not markdown+frontmatter like
keyword_files' claims) -- an Episode has no free-text body distinct
from its structured fields the way a Claim does, so there's nothing
frontmatter-style to separate out; a whole-object JSON dump is simplest
and still perfectly human-inspectable (`cat`/`jq`).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Protocol
from uuid import UUID

from memory.models import Episode


class EpisodeStore(Protocol):
    def get(self, episode_id: UUID) -> Optional[Episode]: ...
    def put(self, episode: Episode) -> None: ...


class InMemoryEpisodeStore:
    """Dict-backed, real round-trip behavior -- same role InMemoryStore
    played for MemoryStore before real backends existed. FileEpisodeStore
    is the real one, and is on by default in both callers.
    """

    def __init__(self) -> None:
        self._episodes: dict[UUID, Episode] = {}

    def get(self, episode_id: UUID) -> Optional[Episode]:
        return self._episodes.get(episode_id)

    def put(self, episode: Episode) -> None:
        self._episodes[episode.id] = episode

    def between(self, start: datetime, end: datetime) -> list[Episode]:
        """Episodes that overlap [start, end], oldest first (2026-09-28)."""
        return sorted((e for e in self._episodes.values() if _overlaps(e, start, end)), key=lambda e: e.start_time)


class FileEpisodeStore:
    """Real, persistent: one JSON file per episode, named `{id}.json`."""

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._spans: dict[str, tuple[float, Optional[tuple[datetime, datetime]]]] = {}

    def get(self, episode_id: UUID) -> Optional[Episode]:
        path = self._path_for(episode_id)
        if not path.exists():
            return None
        return Episode.model_validate_json(path.read_text())

    def put(self, episode: Episode) -> None:
        self._path_for(episode.id).write_text(episode.model_dump_json())

    def between(self, start: datetime, end: datetime) -> list[Episode]:
        """Episodes that overlap [start, end], oldest first -- "what did I
        do yesterday" (2026-09-28). Each file's time span is read once and
        remembered by mtime, so a day's question does not parse a month of
        episodes every time; only the ones in range are loaded whole."""
        hits: list[Episode] = []
        for path in self.directory.glob("*.json"):
            span = self._span_of(path)
            if span is None or span[1] < start or span[0] > end:
                continue
            try:
                hits.append(Episode.model_validate_json(path.read_text()))
            except (OSError, ValueError):
                continue
        return sorted(hits, key=lambda e: e.start_time)

    def _span_of(self, path: Path) -> Optional[tuple[datetime, datetime]]:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        cached = self._spans.get(path.name)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            raw = json.loads(path.read_text())
            span = (_aware(datetime.fromisoformat(raw["start_time"])), _aware(datetime.fromisoformat(raw["end_time"])))
        except (OSError, ValueError, KeyError, TypeError):
            span = None
        self._spans[path.name] = (mtime, span)
        return span

    def _path_for(self, episode_id: UUID) -> Path:
        return self.directory / f"{episode_id}.json"


def _aware(when: datetime) -> datetime:
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


def _overlaps(episode: Episode, start: datetime, end: datetime) -> bool:
    return _aware(episode.end_time) >= start and _aware(episode.start_time) <= end
