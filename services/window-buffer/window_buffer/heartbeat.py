"""The **Heartbeat** of the capture daemons (capture-architecture.svg:
none -- it is the daemons' own report; architecture.md section 7), written
by window-buffer's poll loop and ingest-forwarder's drain loop.

Neither daemon has a port, so the app's supervisor could only see "the
process is alive", and a poll that stopped reaching screenpipe or a push
that stopped reaching memory-api looked exactly like one that worked. After
every cycle each writes `<CAPTURE_STATE_DIR>/heartbeat/<name>.json`:

    {"last_ok_at": ..., "last_ok_ms": ..., "last_attempt_at": ..., "last_error": ..., "backlog": ...}

(`last_ok_ms` is the same instant in epoch milliseconds, for a reader with
no date parser -- the app.)

`last_ok_at` only moves on a cycle that did its whole job, so the app shows
"memory writing" only while it is really happening (2026-09-28). The write
is atomic (a temporary file renamed over the old one), and a failed write
never fails the cycle: it warns once per process.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_warned = False


def heartbeat_path(state_dir: Path, name: str) -> Path:
    return state_dir / "heartbeat" / f"{name}.json"


def beat(
    state_dir: Path,
    name: str,
    ok: bool,
    error: Optional[str] = None,
    backlog: Optional[int] = None,
    now: Optional[datetime] = None,
) -> None:
    """Record one cycle. A failed cycle keeps the previous `last_ok_at`."""
    global _warned
    now = now or datetime.now(timezone.utc)
    path = heartbeat_path(state_dir, name)
    try:
        previous: dict = {}
        if not ok and path.exists():
            previous = json.loads(path.read_text() or "{}")
        record = {
            "last_ok_at": now.isoformat() if ok else previous.get("last_ok_at"),
            "last_ok_ms": int(now.timestamp() * 1000) if ok else previous.get("last_ok_ms"),
            "last_attempt_at": now.isoformat(),
            "last_error": None if ok else (error or "failed"),
            "backlog": backlog,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record))
        os.replace(tmp, path)
    except Exception as exc:  # a diagnostic must not fail the cycle
        if not _warned:
            _warned = True
            logger.warning("heartbeat %s could not be written to %s: %s", name, path, exc)
