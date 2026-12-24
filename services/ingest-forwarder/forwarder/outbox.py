"""Reads new lines from window-buffer's append-only JSONL outbox files.

The outbox is append-only and never rewritten, so a line-number cursor is
a safe, unambiguous resume point — simpler than the timestamp-boundary
dedup turn_assembler needs against screenpipe's time-filtered API.

Returns raw lines as-is (one JSON object per line, trusting sink.py's own
writer, which never emits blank lines) so the cursor's line count always
matches the file's actual line count exactly — no filtering that could
desync "lines read" from "lines advanced".
"""

from __future__ import annotations

from pathlib import Path


def read_new_lines(path: Path, since_line: int) -> list[str]:
    if not path.exists():
        return []
    with path.open() as f:
        lines = f.readlines()
    return lines[since_line:]
