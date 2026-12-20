"""Idempotent dedup by event_id (architecture.md section 7: a retry
must not be processed twice — this is the server-side half of the
contract `ingest-forwarder` already assumes: it never dedups
client-side, it always resends whatever its cursor says is
unacknowledged, and relies on the server to treat a repeat as a no-op).

Reuses the durable outbox logs as the source of truth for "have I seen
this event_id before" — no separate storage needed, since every
request is already logged there before processing.

Known, deliberate limitation: the returned set (and the caller's
in-memory copy built from it) grows for the life of the process —
mirrors the outbox log's own already-unbounded growth. Only worth
bounding/pruning (a TTL, a rolling window) if this ever runs long
enough for it to matter in practice; not a concern at the scale this
has been exercised at so far.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from uuid import UUID


def load_seen_event_ids(*log_paths: Path) -> set[UUID]:
    seen: set[UUID] = set()
    for path in log_paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            seen.add(UUID(json.loads(line)["event_id"]))
    return seen


def load_latest_situation(log_path: Path) -> Optional["SituationRequest"]:
    """The last situation update in the durable log, or None.

    Lives beside `load_seen_event_ids` because it is the same idea: the
    outbox log is already the durable record, so rebuilding in-memory
    state from it at startup needs no separate storage. Reads the whole
    file, which is fine at the scale this has run at and is the same
    trade the seen-set already makes.
    """
    from .requests import SituationRequest

    if not log_path.exists():
        return None
    lines = [line for line in log_path.read_text().splitlines() if line.strip()]
    if not lines:
        return None
    try:
        return SituationRequest.model_validate_json(lines[-1])
    except Exception:
        return None
