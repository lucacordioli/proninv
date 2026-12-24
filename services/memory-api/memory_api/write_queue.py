"""The durable queue between "an episode closed" and "it was written".

Before this, a closed episode was distilled on the spot (or, during a
press, held in a Python list that a restart lost). The writer policy
(writer_policy.py) now decides *when* the model runs, which can be hours
after capture, so what waits must survive a restart: one JSON file per
episode under `state_dir/queue/`, deleted only after the write succeeded.
Oldest first, so the wiki sees the day in order; capped, so an
unattended machine with a broken model cannot fill the disk.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import timezone
from pathlib import Path
from typing import Optional
from uuid import UUID

from memory.models import Episode

logger = logging.getLogger(__name__)


def _order_key(episode: Episode) -> tuple:
    start = episode.start_time
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return (start, str(episode.id))


class WriteQueue:
    """Closed episodes waiting for the writer, in capture order.

    `load()` rebuilds the in-memory order from the directory; every
    other operation keeps the files and the list in step under one lock.
    """

    def __init__(self, directory: Path, max_size: int = 500) -> None:
        self.directory = Path(directory)
        self.max_size = max(1, int(max_size))
        self._items: list[Episode] = []
        self._lock = threading.Lock()
        # How many times each queued episode has failed to write, kept in
        # `failures.json` beside the episodes: the counter used to live in
        # the drain's own dict, so a restart reset it and one episode was
        # seen logging "(1/3)" twice across restarts (2026-09-24). Three
        # strikes means three real attempts, not three since the last launch.
        self._failures: dict[str, int] = {}

    def load(self) -> int:
        """Read what a previous process left behind. A file that does not
        parse is logged and skipped, never deleted: it may still be
        salvageable by hand. Returns how many episodes are queued."""
        self.directory.mkdir(parents=True, exist_ok=True)
        loaded: list[Episode] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                loaded.append(Episode.model_validate_json(path.read_text()))
            except (OSError, ValueError) as exc:
                logger.warning("write queue: skipping malformed %s (%s)", path.name, exc)
        loaded.sort(key=_order_key)
        failures: dict[str, int] = {}
        try:
            raw = json.loads(self._failures_path().read_text())
            queued = {str(e.id) for e in loaded}
            failures = {k: int(v) for k, v in raw.items() if k in queued and int(v) > 0}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("write queue: ignoring unreadable failures.json (%s)", exc)
        with self._lock:
            self._items = loaded
            self._failures = failures
        return len(loaded)

    def push(self, episode: Episode) -> None:
        """Persist first, then enqueue; the file is what a restart trusts."""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(episode.id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(episode.model_dump_json())
        os.replace(tmp, path)
        with self._lock:
            self._items.append(episode)
            while len(self._items) > self.max_size:
                oldest = self._items.pop(0)
                # Moved aside, NOT unlinked (2026-09-24). Replaying one day
                # into this queue produced 724 episodes against a cap of
                # 500, and the overflow path deleted the oldest 224 --
                # the same day that had just been rebuilt. The cap bounds
                # what the writer will attempt, not what the app may keep.
                self._set_aside(oldest.id, "overflow")
                logger.warning(
                    "write queue: full (%d), set aside the oldest episode %s from %s (queue/overflow/)",
                    self.max_size, oldest.id, oldest.start_time.isoformat(),
                )

    def peek(self, skip: Optional[set[str]] = None) -> Optional[Episode]:
        """The oldest episode, or the oldest one not in `skip`.

        `skip` is how one drain steps past an episode that just failed
        without acking it: the episode stays queued for the next drain,
        but this pass carries on with the rest (2026-09-23).
        """
        with self._lock:
            for episode in self._items:
                if not skip or str(episode.id) not in skip:
                    return episode
            return None

    def between(self, start, end) -> list[Episode]:
        """Queued episodes that overlap [start, end], oldest first: the part
        of "today" the nightly writer has not reached yet (2026-09-28)."""
        with self._lock:
            items = list(self._items)
        out = []
        for e in items:
            s_ = e.start_time if e.start_time.tzinfo else e.start_time.replace(tzinfo=timezone.utc)
            t_ = e.end_time if e.end_time.tzinfo else e.end_time.replace(tzinfo=timezone.utc)
            if t_ >= start and s_ <= end:
                out.append(e)
        return sorted(out, key=lambda e: e.start_time)

    def ack(self, episode_id) -> None:
        """The episode was written: forget it, on disk and in memory."""
        wanted = str(episode_id)
        with self._lock:
            self._items = [e for e in self._items if str(e.id) != wanted]
            forgotten = self._failures.pop(wanted, None) is not None
        self._unlink(wanted)
        if forgotten:
            self._save_failures()

    def note_failure(self, episode_id) -> int:
        """One more failed write for this episode; returns the new count.
        Persisted at once, so the count survives a restart."""
        wanted = str(episode_id)
        with self._lock:
            self._failures[wanted] = self._failures.get(wanted, 0) + 1
            count = self._failures[wanted]
        self._save_failures()
        return count

    def failures(self, episode_id) -> int:
        with self._lock:
            return self._failures.get(str(episode_id), 0)

    def _failures_path(self) -> Path:
        return self.directory / "failures.json"

    def _save_failures(self) -> None:
        with self._lock:
            snapshot = dict(self._failures)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = self._failures_path().with_suffix(".json.tmp")
            tmp.write_text(json.dumps(snapshot, sort_keys=True))
            os.replace(tmp, self._failures_path())
        except OSError as exc:
            logger.warning("write queue: could not save failures.json (%s)", exc)

    def quarantine(self, episode_id) -> Optional[Path]:
        """Take an episode out of the queue WITHOUT destroying it.

        `load()` above already promises that a file the queue cannot parse
        is "never deleted: it may still be salvageable by hand". The
        give-up path broke that promise: it called `ack`, which unlinks.
        On 2026-09-23 a bug in a diagnostic made every model call raise,
        so fifty-eight episodes went through their three strikes and were
        erased in eighteen minutes -- a whole day of capture, gone to what
        was really one line of broken code.

        The file moves to `failed/` instead. `load()` globs this directory
        only, so a quarantined episode does not come back on its own; it
        is there to be looked at, fixed, or moved back.
        """
        wanted = str(episode_id)
        with self._lock:
            self._items = [e for e in self._items if str(e.id) != wanted]
            self._failures.pop(wanted, None)
        self._save_failures()
        return self._set_aside(wanted, "failed")

    def _set_aside(self, episode_id, subdir: str) -> Optional[Path]:
        """Move an episode's file into `<queue>/<subdir>/`. `load()` reads the
        top level only, so it does not come back by itself; it is there to
        be looked at, fixed, or moved back. The one thing this never does
        is delete."""
        source = self._path(episode_id)
        if not source.exists():
            return None
        aside = self.directory / subdir
        aside.mkdir(parents=True, exist_ok=True)
        destination = aside / source.name
        source.replace(destination)
        logger.warning("write queue: episode %s moved to %s, not deleted", episode_id, destination)
        return destination

    def ids(self) -> list[str]:
        with self._lock:
            return [str(e.id) for e in self._items]

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def _path(self, episode_id: UUID | str) -> Path:
        return self.directory / f"{episode_id}.json"

    def _unlink(self, episode_id: UUID | str) -> None:
        try:
            self._path(episode_id).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("write queue: could not remove %s.json (%s)", episode_id, exc)
