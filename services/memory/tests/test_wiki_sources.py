"""A wiki page's Sources line and a source page carry who spoke: the
citation says whose turns, and the source page keeps the rendered
transcript so a reader can check a page against it."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from memory.wiki.page import Source, SourcePage, WikiPage

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_sources_line_names_the_speakers_and_parses_back() -> None:
    eid = uuid4()
    page = WikiPage(subject="the deploy window", slug="the-deploy-window", created=T0, updated=T0)
    page.apply("The deploy is friday.", [], Source(eid, "Bed002", 12, 19, ["Professor C", "Grad A"]), now=T0)

    text = page.to_markdown()
    assert f"- [Bed002](../sources/{eid}.md) — turns 12–19 (Professor C, Grad A)" in text

    back = WikiPage.from_markdown(text)
    assert back.sources == [Source(eid, "Bed002", 12, 19, ["Professor C", "Grad A"])]


def test_sources_line_without_speakers_is_unchanged_and_still_parses() -> None:
    eid = uuid4()
    page = WikiPage(subject="x", slug="x", created=T0, updated=T0)
    page.apply("body", [], Source(eid, "m1", 1, 2), now=T0)
    assert f"- [m1](../sources/{eid}.md) — turns 1–2\n" in page.to_markdown()
    assert WikiPage.from_markdown(page.to_markdown()).sources == [Source(eid, "m1", 1, 2)]


def test_source_page_keeps_the_rendered_transcript() -> None:
    transcript = "[0] Professor C: we should move the deploy\n[1] Grad A: to friday then"
    source = SourcePage(episode_id=uuid4(), summary="The deploy moves to friday.", meeting_id="Bed002",
                        start=T0, end=T0, turn_start=12, turn_end=13, speakers=["Professor C", "Grad A"],
                        ingested=T0, pages=["the-deploy-window"], transcript=transcript)

    text = source.to_markdown()
    assert "## Transcript" in text and "[1] Grad A: to friday then" in text

    back = SourcePage.from_markdown(text)
    assert back.transcript == transcript
    assert back.summary == "The deploy moves to friday."       # the transcript did not leak into the summary
    assert back.speakers == ["Professor C", "Grad A"]
    assert back.pages == ["the-deploy-window"]
    assert back.as_source().speakers == ["Professor C", "Grad A"]
