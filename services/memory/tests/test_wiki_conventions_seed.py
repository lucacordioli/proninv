"""conventions.md is seeded from the variant MEMORY_WIKI_CONVENTIONS names."""

from __future__ import annotations

from pathlib import Path

from memory.wiki import conventions


def test_default_seed_is_the_meeting_schema(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MEMORY_WIKI_CONVENTIONS", raising=False)
    text = conventions.ensure(tmp_path)
    assert "meeting transcripts" in text
    assert (tmp_path / "conventions.md").read_text() == text


def test_the_lecture_variant_seeds_one_page_per_topic(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_WIKI_CONVENTIONS", "lecture")
    text = conventions.ensure(tmp_path)
    assert "One page per topic taught" in text
    assert "recordings of a university course" in text


def test_a_path_seeds_from_that_file(tmp_path: Path, monkeypatch) -> None:
    own = tmp_path / "mine.md"
    own.write_text("# Conventions\n\nmy own rules\n")
    monkeypatch.setenv("MEMORY_WIKI_CONVENTIONS", str(own))
    assert conventions.ensure(tmp_path / "wiki") == own.read_text()


def test_an_existing_file_is_never_overwritten(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "conventions.md").write_text("edited by hand")
    monkeypatch.setenv("MEMORY_WIKI_CONVENTIONS", "lecture")
    assert conventions.ensure(tmp_path) == "edited by hand"


def test_a_missing_variant_says_so_instead_of_failing_on_a_bare_name(monkeypatch) -> None:
    """The bundle once shipped without conventions-lecture.md; the error was
    "No such file or directory: 'lecture'" with the reason nowhere in it."""
    import pytest
    from memory.wiki.conventions import seed_text
    monkeypatch.setenv("MEMORY_WIKI_CONVENTIONS", "no-such-variant")
    with pytest.raises(FileNotFoundError, match="conventions-no-such-variant.md.*shipped variants.*lecture"):
        seed_text()
