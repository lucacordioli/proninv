"""In-memory DataSource: wraps a fixed list of rows. Used for wiring and
testing the pipeline before any real corpus loader exists.
"""

from __future__ import annotations

from memory.models import Record


class StubDataSource:
    def __init__(self, rows: list[Record]) -> None:
        self._rows = rows

    def load(self) -> list[Record]:
        return list(self._rows)
