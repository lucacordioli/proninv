"""Picks a DataSource by name (env var MEMORY_DATASET). Real corpora (AMI,
QMSum, eventually a POLIMI lecture transcript) get added here one at a
time — this is the mechanism, not the full set of sources yet.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from memory.models import Record

from .ami import AmiDataSource
from .base import DataSource
from .meetingbank import MeetingBankDataSource
from .qmsum import QMSumDataSource
from .stub import StubDataSource

_SAMPLE_ROWS = [
    Record.speech(
        "let's ship the turn assembler this week",
        datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 8, 22, 10, 0, 4, tzinfo=timezone.utc),
        speaker="alice", system="stub", meeting_id="stub", turn_index=0,
    ),
    Record.speech(
        "agreed, i'll review the pull request tomorrow",
        datetime(2026, 8, 22, 10, 0, 5, tzinfo=timezone.utc),
        datetime(2026, 8, 22, 10, 0, 9, tzinfo=timezone.utc),
        speaker="bob", system="stub", meeting_id="stub", turn_index=1,
    ),
]


def _build_stub() -> DataSource:
    return StubDataSource(rows=list(_SAMPLE_ROWS))


_REGISTRY: dict[str, Callable[[], DataSource]] = {
    "stub": _build_stub,
    "ami": AmiDataSource,
    "qmsum": QMSumDataSource,
    "meetingbank": MeetingBankDataSource,
}


def get_datasource(name: str) -> DataSource:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown MEMORY_DATASET {name!r}; available: {available}") from None
    return factory()
