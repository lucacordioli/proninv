"""The read half of the **Turn stream** box (capture-architecture.svg: "the
shared output"): drains window-buffer's outbox toward services/memory-api.

The box spans two packages on purpose — window_buffer/sink.py writes the
outbox, this reads it — because the durable files between them are what
make the stream resumable across a restart or a network outage.

NOTE ON THE DIAGRAM: capture-architecture.svg draws the Turn stream fanning
out to three consumers (Memory layer, Recall path, Action path). It does
not. It has exactly one peer, memory-api, and the recall and action paths
read from memory-api in turn (GET /search, GET /situation/latest). See
docs/architecture/SERVICES.md open question 3.

`step()` is the pure core (what tests exercise): given already-read lines
and a client, POST each in order and stop at the first failure per
stream, so the caller only advances its cursor past what was actually
acknowledged — a dropped connection naturally retries from the same
point next call, matching architecture.md section 7.
"""

from __future__ import annotations

import time
from pathlib import Path

from window_buffer.events import IngestEvent, SituationUpdate
from window_buffer.heartbeat import beat

from .client import ForwarderClient
from .cursor import ForwarderCursor
from .outbox import read_new_lines


def step(
    ingest_lines: list[str],
    situation_lines: list[str],
    client: ForwarderClient,
) -> tuple[int, int]:
    """Returns (ingest_advanced_count, situation_advanced_count)."""
    ingest_advanced = 0
    for line in ingest_lines:
        event = IngestEvent.model_validate_json(line)
        if not client.post_ingest(event):
            break
        ingest_advanced += 1

    situation_advanced = 0
    for line in situation_lines:
        event = SituationUpdate.model_validate_json(line)
        if not client.post_situation(event):
            break
        situation_advanced += 1

    return ingest_advanced, situation_advanced


def run_once(
    state_dir: Path,
    cursor: ForwarderCursor,
    client: ForwarderClient,
) -> ForwarderCursor:
    ingest_lines = read_new_lines(state_dir / "ingest_events.jsonl", cursor.ingest_line)
    situation_lines = read_new_lines(state_dir / "situation_updates.jsonl", cursor.situation_line)

    ingest_advanced, situation_advanced = step(ingest_lines, situation_lines, client)

    return ForwarderCursor(
        ingest_line=cursor.ingest_line + ingest_advanced,
        situation_line=cursor.situation_line + situation_advanced,
    )


def run_forever(
    state_dir: Path,
    base_url: str,
    poll_interval_seconds: float = 5.0,
) -> None:
    cursor_path = state_dir / "forwarder_cursor.json"
    cursor = ForwarderCursor.load(cursor_path)

    with ForwarderClient(base_url) as client:
        while True:
            cursor = run_once(state_dir, cursor, client)
            cursor.save(cursor_path)
            left = backlog(state_dir, cursor)
            # A cycle did its whole job when nothing it read is still owed:
            # step() stops at the first push memory-api did not acknowledge.
            beat(state_dir, "ingest-forwarder", ok=left == 0, error=None if left == 0 else "memory-api did not take every event", backlog=left)
            time.sleep(poll_interval_seconds)


def backlog(state_dir: Path, cursor: ForwarderCursor) -> int:
    """How many outbox lines are not yet acknowledged by memory-api."""
    return len(read_new_lines(state_dir / "ingest_events.jsonl", cursor.ingest_line)) + len(
        read_new_lines(state_dir / "situation_updates.jsonl", cursor.situation_line)
    )
