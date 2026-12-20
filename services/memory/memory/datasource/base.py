"""AXIS 1 — where the transcript comes from. Real corpora (AMI, QMSum) and
eventually a POLIMI lecture transcript all implement this same protocol,
so swapping the input is a config change, not a pipeline rewrite.
"""

from __future__ import annotations

from typing import Protocol

from memory.models import Record


class DataSource(Protocol):
    def load(self) -> list[Record]: ...
