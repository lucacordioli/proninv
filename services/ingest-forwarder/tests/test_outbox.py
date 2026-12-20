from __future__ import annotations

from pathlib import Path

from forwarder.outbox import read_new_lines


def test_read_new_lines_returns_empty_for_missing_file(tmp_path: Path) -> None:
    assert read_new_lines(tmp_path / "nope.jsonl", since_line=0) == []


def test_read_new_lines_returns_lines_after_cursor(tmp_path: Path) -> None:
    path = tmp_path / "outbox.jsonl"
    path.write_text("line-a\nline-b\nline-c\n")

    assert read_new_lines(path, since_line=0) == ["line-a\n", "line-b\n", "line-c\n"]
    assert read_new_lines(path, since_line=1) == ["line-b\n", "line-c\n"]
    assert read_new_lines(path, since_line=3) == []



