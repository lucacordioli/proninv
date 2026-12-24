"""Forwarder cursor: how many lines of each outbox file have been
successfully acknowledged by the (eventual) memory server.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ForwarderCursor:
    ingest_line: int = 0
    situation_line: int = 0

    def to_json(self) -> str:
        return json.dumps({"ingest_line": self.ingest_line, "situation_line": self.situation_line}, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "ForwarderCursor":
        data = json.loads(raw)
        return cls(ingest_line=data["ingest_line"], situation_line=data["situation_line"])

    @classmethod
    def load(cls, path: Path) -> "ForwarderCursor":
        if not path.exists():
            return cls()
        return cls.from_json(path.read_text())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
