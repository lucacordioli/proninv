"""What the wheel must carry besides code.

The bundle installs this package with `uv pip install` from the source
tree; setuptools ships only .py files unless pyproject says otherwise. On
2026-09-27 the built app had no wiki/conventions-lecture.md and memory-api
crashed at start on any fresh wiki. This pins the declaration, so the
next data file added next to the code gets the same treatment on purpose.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_ships_the_wiki_conventions_variants() -> None:
    text = (ROOT / "pyproject.toml").read_text()
    assert "[tool.setuptools.package-data]" in text
    assert 'memory = ["wiki/*.md"]' in text


def test_every_data_file_next_to_the_code_is_covered_by_the_declaration() -> None:
    """A new .md/.json/.txt inside the package must be either declared or
    deliberately absent from the wheel."""
    declared = {"wiki/*.md"}
    data = sorted(
        p.relative_to(ROOT / "memory").as_posix()
        for p in (ROOT / "memory").rglob("*")
        if p.is_file() and p.suffix in {".md", ".json", ".txt", ".yaml", ".yml"} and "__pycache__" not in p.parts
    )
    import fnmatch
    uncovered = [f for f in data if not any(fnmatch.fnmatch(f, pat) for pat in declared)]
    assert not uncovered, f"data files the wheel would not ship: {uncovered} -- add them to [tool.setuptools.package-data] in pyproject.toml"
