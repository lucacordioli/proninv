"""`index.md` — the wiki's catalog.

    "A catalog of everything in the wiki — each page listed with a link,
     a one-line summary, and optionally metadata like date or source
     count. Organized by category."

Derived, never authored: rebuilt from the files on every ingest, so it
cannot drift from what is on disk. Grouped by page kind (entity / concept
/ analysis) and followed by the source pages, so it really is a catalog
of *everything* -- an earlier version listed only `pages/`, which left
the source summaries invisible to anyone navigating from the index.

It is also what the routing step of ingest reads -- the LLM decides which
pages a source touches from this list, not by reading every page, which
is what keeps ingest cheap as the wiki grows.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .page import KINDS, SPECIAL_KINDS, SourcePage, WikiPage

_MIN = datetime(1970, 1, 1, tzinfo=timezone.utc)

_HEADINGS = {"entity": "Entities", "concept": "Concepts", "analysis": "Analyses"}


def render(
    pages: list[WikiPage],
    sources: list[SourcePage] | None = None,
    special: list[WikiPage] | None = None,
    dated: bool = True,
    ids: bool = True,
) -> str:
    """`dated=False, ids=False` is the copy shown to the model: same
    catalog, no "updated" dates and no source-page file names (episode
    ids are fresh every ingest), so a rerun on another day -- or from a
    wiped run directory -- produces the same prompt and hits the same
    cache. The source label (meeting, date, turns) still identifies each
    source."""
    sources = sources or []
    special = special or []
    lines = ["# Index", "", f"{len(pages)} pages, {len(sources)} sources.", ""]
    if special:
        lines += ["## Start here", ""]
        for page in sorted(special, key=lambda p: SPECIAL_KINDS.index(p.kind) if p.kind in SPECIAL_KINDS else 9):
            lines.append(f"- [{page.subject}](pages/{page.slug}.md) — {one_line(page.body)}")
        lines.append("")
    for kind in KINDS:
        group = sorted((p for p in pages if p.kind == kind), key=lambda p: p.subject.lower())
        if not group:
            continue
        lines += [f"## {_HEADINGS[kind]}", ""]
        for page in group:
            updated = page.updated.date().isoformat() if page.updated else "—"
            meta = f"{len(page.sources)} sources, updated {updated}" if dated else f"{len(page.sources)} sources"
            lines.append(f"- [{page.subject}](pages/{page.slug}.md) — {one_line(page.body)} _({meta})_")
        lines.append("")
    if sources:
        lines += ["## Sources", ""]
        for source in sorted(sources, key=lambda s: (s.start or s.ingested or _MIN, str(s.episode_id))):
            name = f"[{source.label}](sources/{source.episode_id}.md)" if ids else source.label
            lines.append(f"- {name} — {one_line(source.summary)}")
        lines.append("")
    if not dated:
        lines += ["", f"{len(pages)} pages, {len(sources)} sources."]
    return "\n".join(lines).rstrip("\n") + "\n"


def listing(pages: list[WikiPage]) -> str:
    """The compact form the router is shown: subject and kind only. What
    the gist calls "reading the index first"."""
    if not pages:
        return "(the wiki is empty)"
    return "\n".join(
        f"- {p.subject} ({p.kind})" for p in sorted(pages, key=lambda p: (p.kind, p.subject.lower()))
    )


def write(
    index_path: Path,
    pages: list[WikiPage],
    sources: list[SourcePage] | None = None,
    special: list[WikiPage] | None = None,
) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(render(pages, sources, special))


def one_line(text: str, limit: int = 100) -> str:
    first = " ".join(text.split())
    if not first:
        return "_empty_"
    return first if len(first) <= limit else first[: limit - 3] + "..."
