"""Durable append-only log of raw incoming requests, written *before*
any processing — same principle as the outbox pattern already used on
the capture side (window-buffer's sink.py / ingest-forwarder's outbox):
even if live segmentation's in-memory buffer is lost on a crash, the
raw Ingest/Situation-update events themselves aren't.
"""

from __future__ import annotations

from pathlib import Path

from .requests import IngestRequest, SituationRequest


def append_ingest_log(request: IngestRequest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(request.model_dump_json())
        f.write("\n")


def append_situation_log(request: SituationRequest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(request.model_dump_json())
        f.write("\n")
