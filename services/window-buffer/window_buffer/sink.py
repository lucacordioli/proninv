"""The write half of the **Turn stream** box: append events to local
append-only JSONL files.

The box is deliberately split. This side writes; services/ingest-forwarder
reads the same files and pushes them to services/memory-api (see that
package's turn_stream.py). Keeping the outbox on disk between the two is
what makes the stream durable and resumable — a capture daemon that cannot
reach the server keeps recording, and the forwarder catches up from its
line cursor when it can.
"""

from __future__ import annotations

from pathlib import Path

from .events import IngestEvent, SituationUpdate


def append_ingest(events: list[IngestEvent], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for event in events:
            f.write(event.model_dump_json())
            f.write("\n")


def append_situation(events: list[SituationUpdate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for event in events:
            f.write(event.model_dump_json())
            f.write("\n")
