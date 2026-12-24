"""A wiki **page**: one subject, written by the LLM, rewritten as sources
arrive. Plus the **source page** that records one ingested episode.

The page body is prose the LLM wrote and rewrites -- it states what is
*currently* true about its subject. It is not a log of claims. When a new
source changes something, the page says the new thing and the old wording
is gone; the previous body is kept in `log.md` (a `supersede` entry) and
in git, exactly as the gist describes.

## Format

    ---
    subject: the deploy window
    slug: the-deploy-window
    kind: concept
    created: ...
    updated: ...
    sources: 2
    ---

    # the deploy window

    The deploy window is friday at 3pm, moved from monday. The PM owns
    the call -- see [[the project manager]].

    ## Links

    - [release notes ownership](release-notes-ownership.md)

    ## Sources

    - [EN2001a](../sources/<episode-id>.md) — turns 12–19

`kind` is the gist's page type (entity / concept / analysis) -- see
`conventions.py`. `Links` are the gist's cross-references, which make
the wiki a graph rather than a pile of pages; a `[[wikilink]]` written
inline in the body counts too, and is merged into the list. `Sources`
are what let a synthesised answer carry citations, and what the
provenance judge scores against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import UUID

Kind = Literal["entity", "concept", "analysis", "overview", "synthesis"]
KINDS: tuple[Kind, ...] = ("entity", "concept", "analysis")
# The two special pages the gist names ("an overview, a synthesis").
# Files in pages/ like any other so links resolve, but kept out of
# search and lint, and rewritten after every ingest -- see the store.
SPECIAL_KINDS: tuple[Kind, ...] = ("overview", "synthesis")

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
_SOURCE_RE = re.compile(
    r"^- \[(?P<meeting>[^\]]*)\]\(\.\./sources/(?P<eid>[^)]+)\.md\)"
    r"(?: — turns (?P<t0>\d+)–(?P<t1>\d+))?(?: \((?P<who>[^)\n]*)\))?",
    re.M,
)
_LINK_RE = re.compile(r"^- \[[^\]]+\]\((?P<slug>[^)/]+)\.md\)", re.M)
_PAGE_LINK_RE = re.compile(r"^- \[[^\]]+\]\(\.\./pages/(?P<slug>[^)/]+)\.md\)", re.M)
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    """
    a an the and or but if so to of in on at for from with without by
    is are was were be been being am i you he she it we they this that
    these those have has had do does did will would should can could
    not no yes also very just about anyway what when who how why
    """.split()
)


# How much of a page's score comes from its subject rather than its body.
# See WikiPage.score() for why this is definitional, not a knob.
SUBJECT_WEIGHT = 0.6


def keywords(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def slugify(subject: str) -> str:
    return _SLUG_STRIP_RE.sub("-", subject.lower()).strip("-")[:80] or "untitled"


def mentions(subject_keys: set[str], text_keys: set[str]) -> bool:
    """Does a text talk about a subject? At least half of the subject's
    keywords, and at least two of them unless the subject has only one.
    The second clause exists because two-keyword subjects are common
    ("deploy timing") and one shared word ("deploy") made every page
    about deployment look like a mention of every other -- found by
    reading a lint report, not by a test.
    """
    if not subject_keys:
        return False
    shared = len(subject_keys & text_keys)
    if shared / len(subject_keys) < 0.5:
        return False
    return shared >= 2 or len(subject_keys) == 1


def wikilinks(body: str) -> list[str]:
    """Slugs of every `[[subject]]` written inline in a body, in order,
    de-duplicated. The model links naturally in prose; this is how that
    becomes part of the graph.
    """
    out: list[str] = []
    for target in _WIKILINK_RE.findall(body):
        slug = slugify(target)
        if slug not in out:
            out.append(slug)
    return out


@dataclass
class Source:
    """One ingested episode this page draws on -- a citation. `speakers`
    is who spoke in that episode, so a page's Sources line says not only
    which turns but whose."""

    episode_id: UUID
    meeting_id: Optional[str] = None
    turn_start: Optional[int] = None
    turn_end: Optional[int] = None
    speakers: list[str] = field(default_factory=list)


@dataclass
class WikiPage:
    subject: str
    slug: str
    kind: Kind = "concept"
    body: str = ""
    links: list[str] = field(default_factory=list)   # slugs
    sources: list[Source] = field(default_factory=list)
    created: Optional[datetime] = None
    updated: Optional[datetime] = None

    @classmethod
    def new(cls, subject: str, kind: Kind = "concept") -> "WikiPage":
        now = datetime.now(timezone.utc)
        return cls(subject=subject, slug=slugify(subject), kind=kind, created=now, updated=now)

    def apply(self, body: str, link_slugs: list[str], source: Optional[Source], now: Optional[datetime] = None) -> None:
        """The result of one rewrite: the page now says this.

        Links are *replaced*, not unioned: a rewrite that no longer
        depends on a page drops the link, otherwise the graph only ever
        grows and lint's orphan/dangling checks measure history rather
        than the current wiki. Inline `[[wikilinks]]` in the body are
        merged in.
        """
        self.body = body.strip()
        merged: list[str] = []
        for slug in [*link_slugs, *wikilinks(self.body)]:
            if slug and slug != self.slug and slug not in merged:
                merged.append(slug)
        self.links = merged
        if source is not None and not any(s.episode_id == source.episode_id for s in self.sources):
            self.sources.append(source)
        self.updated = now or datetime.now(timezone.utc)

    def score(self, query_keywords: set[str]) -> float:
        """Page-level relevance. The gist's query step is "search for
        relevant pages, read them", so the page is the retrieval unit.

        The subject is weighted above the body, and that is not a tuning
        knob -- it is what a wiki *is*. A page is keyed by its subject, so
        a page ABOUT the deploy window must outrank one that merely
        mentions it in passing.

        Found the hard way: scoring body and subject alike saturated at
        1.0 for every page containing all the query terms anywhere, so
        "release notes ownership" -- which mentioned the deploy window in
        one clause -- tied with the deploy window's own page and won on
        the recency tie-break.
        """
        if not query_keywords:
            return 1.0
        subject_hit = len(query_keywords & keywords(self.subject)) / len(query_keywords)
        body_hit = len(query_keywords & keywords(self.body)) / len(query_keywords)
        return SUBJECT_WEIGHT * subject_hit + (1.0 - SUBJECT_WEIGHT) * body_hit

    def newest_source(self) -> Optional[Source]:
        return self.sources[-1] if self.sources else None

    def cites(self, episode_id: UUID) -> bool:
        return any(s.episode_id == episode_id for s in self.sources)

    # -- serialisation -------------------------------------------------

    def to_markdown(self) -> str:
        lines = [
            "---",
            f"subject: {self.subject}",
            f"slug: {self.slug}",
            f"kind: {self.kind}",
            f"created: {self.created.isoformat() if self.created else ''}",
            f"updated: {self.updated.isoformat() if self.updated else ''}",
            f"sources: {len(self.sources)}",
            "---",
            "",
            f"# {self.subject}",
            "",
            self.body or "_Nothing recorded yet._",
            "",
        ]
        if self.links:
            lines += ["## Links", ""]
            lines += [f"- [{slug.replace('-', ' ')}]({slug}.md)" for slug in self.links]
            lines.append("")
        if self.sources:
            lines += ["## Sources", ""]
            for source in self.sources:
                turns = (
                    f" — turns {source.turn_start}–{source.turn_end}"
                    if source.turn_start is not None and source.turn_end is not None
                    else ""
                )
                who = f" ({', '.join(source.speakers)})" if source.speakers else ""
                lines.append(f"- [{source.meeting_id or 'source'}](../sources/{source.episode_id}.md){turns}{who}")
        return "\n".join(lines).rstrip("\n") + "\n"

    @classmethod
    def from_markdown(cls, raw: str) -> "WikiPage":
        meta = _frontmatter(raw)

        body_region = raw.split("\n# ", 1)[1] if "\n# " in raw else raw
        body_region = body_region.split("\n", 1)[1] if "\n" in body_region else ""
        body = body_region.split("\n## Links")[0].split("\n## Sources")[0].strip()
        if body == "_Nothing recorded yet._":
            body = ""

        # The Links section is authoritative once a page has been saved:
        # apply() already merged the body's [[wikilinks]] into it, after
        # the store resolved them to real pages. Re-deriving them here
        # would resurrect the unresolved slug next to the resolved one.
        # A page with no Links section (hand-written) falls back to its
        # wikilinks.
        if "\n## Links" in raw:
            links = _LINK_RE.findall(raw.split("\n## Links")[1].split("\n## Sources")[0])
        else:
            links = wikilinks(body)

        sources = []
        if "\n## Sources" in raw:
            for m in _SOURCE_RE.finditer(raw.split("\n## Sources", 1)[1]):
                try:
                    sources.append(
                        Source(
                            episode_id=UUID(m.group("eid")),
                            meeting_id=None if m.group("meeting") == "source" else m.group("meeting"),
                            turn_start=int(m.group("t0")) if m.group("t0") else None,
                            turn_end=int(m.group("t1")) if m.group("t1") else None,
                            speakers=[w.strip() for w in (m.group("who") or "").split(",") if w.strip()],
                        )
                    )
                except ValueError:
                    continue

        kind = meta.get("kind", "concept")
        slug = meta.get("slug") or slugify(meta.get("subject", "untitled"))
        return cls(
            subject=meta.get("subject", "untitled"),
            slug=slug,
            kind=kind if kind in KINDS or kind in SPECIAL_KINDS else "concept",  # type: ignore[arg-type]
            body=body,
            links=[s for s in links if s != slug],
            sources=sources,
            created=_parse_ts(meta.get("created")),
            updated=_parse_ts(meta.get("updated")),
        )


@dataclass
class SourcePage:
    """`sources/<episode-id>.md` -- the wiki's own record of one ingested
    episode: the gist's "summary page in the wiki" for a raw source. The
    raw text stays in the EpisodeStore; this is what page citations point
    at, what the index lists, and what the staleness check reads.
    """

    episode_id: UUID
    summary: str = ""
    meeting_id: Optional[str] = None
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    turn_start: Optional[int] = None
    turn_end: Optional[int] = None
    speakers: list[str] = field(default_factory=list)
    ingested: Optional[datetime] = None
    pages: list[str] = field(default_factory=list)   # slugs this source updated, once committed
    transcript: str = ""                              # the episode's rendered text: who said what, indexed

    @property
    def label(self) -> str:
        day = self.start.date().isoformat() if self.start else "undated"
        turns = f" turns {self.turn_start}–{self.turn_end}" if self.turn_start is not None and self.turn_end is not None else ""
        return f"{self.meeting_id or 'session'} {day}{turns}"

    @property
    def slug(self) -> str:
        return str(self.episode_id)

    def as_source(self) -> Source:
        return Source(self.episode_id, self.meeting_id, self.turn_start, self.turn_end, list(self.speakers))

    def to_markdown(self) -> str:
        lines = [
            "---",
            f"episode_id: {self.episode_id}",
            f"meeting_id: {self.meeting_id or ''}",
            f"start: {self.start.isoformat() if self.start else ''}",
            f"end: {self.end.isoformat() if self.end else ''}",
            f"turns: {self.turn_start}-{self.turn_end}" if self.turn_start is not None else "turns:",
            f"ingested: {self.ingested.isoformat() if self.ingested else ''}",
            "---",
            "",
            f"# {self.label}",
            "",
            self.summary or "_No summary._",
            "",
            "## Speakers",
            "",
        ]
        lines += [f"- {name}" for name in self.speakers] or ["- (unknown)"]
        if self.pages:
            lines += ["", "## Pages updated", ""]
            lines += [f"- [{slug.replace('-', ' ')}](../pages/{slug}.md)" for slug in self.pages]
        if self.transcript:
            # Last, and fenced: a reader checks a page against who said
            # what here; nothing parses it back except from_markdown.
            lines += ["", "## Transcript", "", "```text", *self.transcript.splitlines(), "```"]
        return "\n".join(lines) + "\n"

    @classmethod
    def from_markdown(cls, raw: str) -> "SourcePage":
        meta = _frontmatter(raw)
        body_region = raw.split("\n# ", 1)[1] if "\n# " in raw else raw
        body_region = body_region.split("\n", 1)[1] if "\n" in body_region else ""
        summary = body_region.split("\n## Speakers")[0].strip()
        if summary == "_No summary._":
            summary = ""
        transcript = ""
        if "\n## Transcript" in raw:
            raw, transcript_region = raw.split("\n## Transcript", 1)
            fenced = transcript_region.split("```text\n", 1)
            transcript = fenced[1].rsplit("\n```", 1)[0] if len(fenced) == 2 else transcript_region.strip()
        speakers = []
        if "\n## Speakers" in raw:
            for line in raw.split("\n## Speakers", 1)[1].split("\n## Pages updated")[0].splitlines():
                if line.startswith("- ") and line[2:].strip() != "(unknown)":
                    speakers.append(line[2:].strip())
        pages = _PAGE_LINK_RE.findall(raw.split("\n## Pages updated", 1)[1]) if "\n## Pages updated" in raw else []
        t0 = t1 = None
        turns = meta.get("turns", "")
        if "-" in turns:
            a, _, b = turns.partition("-")
            try:
                t0, t1 = int(a), int(b)
            except ValueError:
                t0 = t1 = None
        return cls(
            episode_id=UUID(meta["episode_id"]),
            summary=summary,
            meeting_id=meta.get("meeting_id") or None,
            start=_parse_ts(meta.get("start")),
            end=_parse_ts(meta.get("end")),
            turn_start=t0,
            turn_end=t1,
            speakers=speakers,
            ingested=_parse_ts(meta.get("ingested")),
            pages=pages,
            transcript=transcript,
        )


def _frontmatter(raw: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    match = _FRONTMATTER_RE.match(raw)
    if match:
        for line in match.group(1).splitlines():
            if ":" in line:
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip()
    return meta


def _parse_ts(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None
