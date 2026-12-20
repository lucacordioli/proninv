"""Karpathy's LLM wiki, as the gist describes it.

https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f

Three layers: **raw sources** (episodes in the EpisodeStore, never
modified) · **the wiki** (LLM-written pages under this directory) · **the
schema** (`conventions.md`, read by the model on every call).
Three operations: **ingest** (`ingest_episode`), **query** (`search` for
the harness, `answer` for a synthesised reply with citations), **lint**
(`lint`).

    wiki/
      conventions.md            the schema -- edit it to steer the model
      index.md                  catalog: start-here pages, by kind, every source
      log.md                    append-only: ingest · supersede · query · lint
      pages/overview.md         what the wiki covers -- rewritten every ingest,
      pages/synthesis.md        what the wiki concludes    or at their own cadence
                                (MEMORY_WIKI_SPECIAL_EVERY_SECONDS; see below)
      pages/<slug>.md           LLM-written; states current truth
      sources/<episode-id>.md   one summary page per ingested source

## Query is index-first, on the one endpoint everyone uses

`search()` is the gist's query step one: the model reads `index.md`
(plus the recent log) and names the pages to open; those pages come
back in that order, scored 1.0 -- the model has already judged them
relevant, so any floor passes them. If that call fails, the keyword
ranking over pages is the fallback, with its own scores, and
`last_selected_by` says which happened. There is no second endpoint:
the recall path calls `GET /search` for every backend and gets pages
from a wiki the same way it gets claims from the others. `answer()` is
step two -- synthesis with citations -- kept as a library method for
the evaluation's *native* row; the deployed card never synthesises.

The cost of the method is one model call per query when the store is a
wiki (the claim stores pay nothing); the cache makes it free in the
evaluation, and the cost column shows it in deployment.

## This is NOT a MemoryStore, and that is the finding

The other four backends implement `MemoryStore`: `write(claim)` in,
`list[Claim]` out. This one cannot, and the reason is the point of
building it.

  - **Its ingest unit is a source, not a claim.** The gist reads a whole
    document and updates ten to fifteen pages from it. Per-claim writes
    have no equivalent.
  - **Its retrieval unit is a page, not a claim.** "The LLM searches for
    relevant pages, reads them, and synthesizes an answer." A page is a
    synthesis over many claims from many sources; there is no claim to
    return.
  - **It does not keep superseded claims in the index.** A page states
    what is currently true. When a source changes something the page
    says the new thing and the old wording moves to `log.md` (a
    `supersede` entry) and git. The store contract's `include_superseded`
    has nothing to point at.

So it is a fourth **representation**, not a fourth index, and it sits
beside `MemoryStore` rather than inside it. `search()` returns pages
shaped as `Claim`s only so the existing evaluation harness can score them
-- see `_as_claim` for exactly what that costs.

## The two special pages have their own cadence

`overview.md` and `synthesis.md` are rewritten from the whole index, so
they cost the same two calls whether one source or twenty came in. The
batch pipeline keeps them per ingest (`special_every_seconds=0`, the
default); the live app sets an hour: `commit()` parks the source summary
in a pending batch, `flush_special_pages()` folds the batch in when the
hour is up -- or at the end of a drain, forced, when memory-api asks.

## Subjects are matched, not string-compared

The router is asked to reuse an existing subject "exactly as written",
and a model mostly does -- but "Deploy window" and "the deploy window"
are one page, not two, and a wiki that fragments on the first rewording
is unusable. So a routed subject goes through the same **Subject
matcher** the flat stores use (`store/subject_matcher.py`, token-overlap
F1, same threshold) before a page is created. The other backends do
this at claim-write time; here it happens at page-routing time, which
is the same decision one layer up.
"""

from __future__ import annotations

import re
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import NAMESPACE_URL, uuid5

from memory.eval.hits import Provenance, SearchHit
from memory.models import Claim, Episode

from ..wiki import conventions as wiki_conventions
from ..wiki import index_page
from ..wiki import lint as wiki_lint
from ..wiki import log
from ..wiki.fold import Folder, RoutedPage
from ..wiki.review import Reviewer, Takeaways, approve_all
from ..wiki.page import SPECIAL_KINDS, Kind, Source, SourcePage, WikiPage, keywords, slugify
from .subject_matcher import DEFAULT_SUBJECT_SIMILARITY_THRESHOLD, subject_similarity

logger = logging.getLogger(__name__)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _aware(when: datetime) -> datetime:
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


@dataclass
class WikiAnswer:
    """The gist's query result: an answer, the pages it relied on, and
    the sources those pages cite -- so the reply carries citations all
    the way back to transcript turns."""

    text: str
    pages: list[WikiPage] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    filed_as: Optional[str] = None  # slug of the analysis page, if filed
    failed: Optional[str] = None    # why synthesis produced nothing, if it did
    selected_by: str = "index"      # "index" (model read the index) or "keywords" (fallback)


class KarpathyLLMWikiStore:
    def __init__(
        self,
        directory: str,
        folder: Optional[Folder] = None,
        subject_similarity_threshold: float = DEFAULT_SUBJECT_SIMILARITY_THRESHOLD,
        clock: Optional[Callable[[], datetime]] = None,
        reviewer: Optional[Reviewer] = None,
        special_every_seconds: Optional[float] = None,
    ) -> None:
        self.root = Path(directory)
        self.pages_dir = self.root / "pages"
        self.sources_dir = self.root / "sources"
        self.index_path = self.root / "index.md"
        self.log_path = self.root / "log.md"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.sources_dir.mkdir(parents=True, exist_ok=True)
        self.folder = folder or Folder()
        # The gist's "discusses key takeaways with you": who looks at the
        # proposal between propose() and commit(). Default approves all.
        self.reviewer: Reviewer = reviewer or approve_all
        self.subject_similarity_threshold = subject_similarity_threshold
        # How many pages the index-first selection may open per query.
        self.select_k = int(os.environ.get("MEMORY_WIKI_SELECT_K", "5"))
        self.last_selected_by = "index"
        self._now = clock or (lambda: datetime.now(timezone.utc))
        # How often overview.md / synthesis.md are rewritten: 0 = after
        # every ingest (the batch pipeline); the app sets an hour and the
        # summaries that arrived meanwhile are folded in together.
        self.special_every_seconds = (
            float(os.environ.get("MEMORY_WIKI_SPECIAL_EVERY_SECONDS", "") or 0)
            if special_every_seconds is None else float(special_every_seconds)
        )
        self._special_pending: list[str] = []      # summaries not yet shown to the special pages
        self._special_dirty = False                # a commit happened since the last rewrite
        self._special_last_at: Optional[datetime] = None
        # The schema layer: seeded on first open, re-read on every
        # operation so an edit takes effect on the next call.
        self.conventions_path = wiki_conventions.path_for(self.root)
        self._load_conventions()

    def _load_conventions(self) -> str:
        text = wiki_conventions.ensure(self.root)
        self.folder.conventions = text
        return text

    # -- ingest --------------------------------------------------------

    def ingest_episode(self, episode: Episode, reviewer: Optional[Reviewer] = None) -> list[str]:
        """The gist's ingest, in two halves with the reviewer between:
        `propose()` reads and routes, the reviewer (default: approve all)
        may edit the takeaways, `commit()` rewrites, logs and reindexes.
        Returns the slugs rewritten.
        """
        takeaways = self.propose(episode)
        if takeaways is None:
            return []
        reviewed = (reviewer or self.reviewer)(takeaways)
        if reviewed is None:
            now = self._now()
            log.append(self.log_path, "ingest", takeaways.label, detail="- skipped by the reviewer", now=now)
            self._rebuild_index()
            return []
        return self.commit(episode, reviewed)

    def propose(self, episode: Episode) -> Optional[Takeaways]:
        """Read the source, write its summary page, ask which pages it
        touches -- and stop there. What comes back is what a reviewer
        sees. `None` when routing failed (logged); nothing else has been
        changed except the source page and the index."""
        self._load_conventions()
        now = self._now()
        label = _episode_label(episode)

        summary = self.folder.summarise_source(episode)
        if summary is None:
            logger.warning("wiki ingest %s: summary %s", label, _why(self.folder))
        self._write_source_page(episode, summary or "", now)

        pages = self._all_pages()
        routed = self.folder.route(episode, pages, recent=log.recent(self.log_path))
        if routed is None:
            log.append(self.log_path, "ingest", label, detail=f"- FAILED: routing {_why(self.folder)}", now=now)
            self._rebuild_index()
            return None
        by_slug = {p.slug: p for p in pages}
        return Takeaways(
            episode_id=episode.id,
            label=label,
            summary=summary or "",
            pages=list(routed),
            existing={r.subject.lower() for r in routed if self._resolve(r, by_slug)[1]},
        )

    def commit(self, episode: Episode, takeaways: Takeaways) -> list[str]:
        """Rewrite every page the (reviewed) takeaways name, log what
        happened and what the reviewer changed, rebuild the index,
        refresh the two special pages. Returns the slugs rewritten."""
        self._load_conventions()
        now = self._now()
        label = takeaways.label
        review_line = f"- reviewed: {takeaways.describe_changes()}" if takeaways.changed else ""

        if not takeaways.pages:
            detail = "\n".join(x for x in ["- no pages affected", review_line] if x)
            log.append(self.log_path, "ingest", label, detail=detail, now=now)
            self._rebuild_index()
            self._special_after_ingest(takeaways.summary, now)
            return []

        pages = {p.slug: p for p in self._all_pages()}
        source = Source(
            episode_id=episode.id,
            meeting_id=episode.meeting_id,
            turn_start=episode.turn_start,
            turn_end=episode.turn_end,
            speakers=list(episode.speakers),
        )
        touched: list[str] = []
        notes: dict[str, str] = {}
        failed: list[str] = []
        superseded: list[tuple[str, str]] = []   # (subject, old body) -- logged after the ingest entry
        for wanted in takeaways.pages:
            page, existed = self._resolve(wanted, pages)
            if page.slug in touched:
                continue  # two routed subjects resolved to one page
            update = self.folder.rewrite(page.subject, page.body, episode, kind=page.kind, emphasis=takeaways.emphasis)
            if update is None:
                failed.append(f"- FAILED: `{page.slug}` {_why(self.folder)}")
                continue
            old_body = page.body
            page.apply(update.body, [], source, now=now)
            # Link targets are subjects the model wrote; a reworded one
            # ("Deploy Window") must land on the existing page, exactly
            # as routed subjects do, or the graph fragments into
            # dangling links. Inline [[wikilinks]] parsed by apply() get
            # the same treatment.
            page.links = self._resolve_links([*update.links, *page.links], pages, page.slug)
            if existed and page.body != old_body:
                superseded.append((page.subject, old_body))
            self._save(page)
            pages[page.slug] = page
            touched.append(page.slug)
            if update.contradicted:
                notes[page.slug] = " (contradiction noted)"

        lines = [*(f"- updated `{slug}`{notes.get(slug, '')}" for slug in touched), *failed]
        if review_line:
            lines.append(review_line)
        log.append(self.log_path, "ingest", label, detail="\n".join(lines) or "- no pages affected", now=now)
        for subject, old_body in superseded:
            log.append(
                self.log_path,
                "supersede",
                subject,
                detail=f"replaced by `{label}` ({episode.id}). Previous body:\n{log.quote(old_body)}",
                now=now,
            )
        self._note_pages_on_source(episode.id, touched)
        self._rebuild_index()
        self._special_after_ingest(takeaways.summary, now)
        return touched

    def _resolve_links(self, targets: list[str], pages: dict[str, WikiPage], own_slug: str) -> list[str]:
        """Subjects or slugs the model linked to -> slugs of real pages
        where one matches (by slug, then by the Subject matcher), else
        the slug as written (lint reports it as dangling)."""
        out: list[str] = []
        for target in targets:
            slug = slugify(target)
            if slug not in pages:
                best, best_score = None, self.subject_similarity_threshold
                for page in pages.values():
                    score = subject_similarity(target.replace("-", " "), page.subject)
                    if score >= best_score:
                        best, best_score = page, score
                if best is not None:
                    slug = best.slug
            if slug and slug != own_slug and slug not in out:
                out.append(slug)
        return out

    def _note_pages_on_source(self, episode_id, slugs: list[str]) -> None:
        """The source page lists the pages it updated -- a reviewer's way
        from a source to its consequences, and the reverse of a page's
        Sources section."""
        path = self.sources_dir / f"{episode_id}.md"
        if not path.exists():
            return
        record = SourcePage.from_markdown(path.read_text())
        record.pages = list(slugs)
        path.write_text(record.to_markdown())

    # -- the special pages' cadence -------------------------------------

    def _special_after_ingest(self, summary: str, now: datetime) -> None:
        """Every commit ends here: the source summary joins the pending
        batch (the last five; the index carries the rest) and the special
        pages are rewritten now, or left for `flush_special_pages`."""
        if summary and summary.strip():
            self._special_pending = [*self._special_pending, summary.strip()][-5:]
        self._special_dirty = True
        if self._special_due(now):
            self.flush_special_pages(now=now)
            return
        nxt = self.next_special_at()
        logger.info(
            "wiki: special pages deferred (%d summaries pending, next rewrite %s)",
            len(self._special_pending), nxt.isoformat(timespec="minutes") if nxt else "at the end of the drain",
        )

    def _special_last_rewrite(self) -> Optional[datetime]:
        """When the special pages were last rewritten: the overview's own
        `updated` (survives a restart) or this process's last flush (a
        rewrite the model answered with the same text leaves the file
        untouched)."""
        marks = [self._special_last_at]
        marks += [_aware(p.updated) for p in self._special_pages() if p.kind == "overview" and p.updated]
        marks = [m for m in marks if m is not None]
        return max(marks) if marks else None

    def _special_due(self, now: datetime) -> bool:
        if self.special_every_seconds <= 0:
            return True
        last = self._special_last_rewrite()
        return last is None or (_aware(now) - last).total_seconds() >= self.special_every_seconds

    def flush_special_pages(self, force: bool = False, now: Optional[datetime] = None) -> bool:
        """Rewrite overview/synthesis from what is pending. False when no
        commit happened since the last rewrite (forced or not: there is
        nothing new to fold in) or when the cadence is not up and `force`
        is off. memory-api calls this at the end of every drain."""
        if not self._special_dirty:
            return False
        now = now or self._now()
        if not force and not self._special_due(now):
            return False
        summary = "\n\n".join(self._special_pending)
        self._special_pending = []
        self._special_dirty = False
        self._special_last_at = _aware(now)
        self._rewrite_special_pages(summary, now)
        return True

    def next_special_at(self) -> Optional[datetime]:
        """When the pending batch will be folded in on its own; None when
        nothing is pending or the cadence is per ingest."""
        if not self._special_dirty or self.special_every_seconds <= 0:
            return None
        last = self._special_last_rewrite()
        return None if last is None else last + timedelta(seconds=self.special_every_seconds)

    def _rewrite_special_pages(self, source_summary: str, now: datetime) -> None:
        """`overview.md` and `synthesis.md` -- the gist's "an overview, a
        synthesis" -- brought up to date after every ingest, from the
        index and the source just filed. Not logged as `supersede`: they
        change on every ingest by design, and the page history that
        matters is the subject pages'. A failed call leaves the page as
        it was and is logged."""
        special = {p.kind: p for p in self._special_pages()}
        for kind in SPECIAL_KINDS:
            page = special.get(kind) or WikiPage(subject=kind, slug=kind, kind=kind, created=now, updated=now)
            update = self.folder.special(kind, page.body, self._index_for_model(), source_summary)
            if update is None:
                log.append(self.log_path, "ingest", f"{kind}.md", detail=f"- FAILED: {_why(self.folder)}", now=now)
                continue
            if update.body.strip() != page.body:
                lost = _links_lost(page.body, update.body, update.links)
                if lost:
                    # A small model handed one screen's summary back as "the
                    # overview" (2026-09-20: the course map became a description
                    # of the capturing app). A rewrite that forgets most of what
                    # the page linked to is not an update; the page stands.
                    log.append(self.log_path, "ingest", f"{kind}.md", detail=f"- REFUSED: the rewrite dropped {lost}", now=now)
                    continue
                page.apply(update.body, [slugify(s) for s in update.links], None, now=now)
                self._save(page)
        self._rebuild_index()

    def _resolve(self, wanted: RoutedPage, pages: dict[str, WikiPage]) -> tuple[WikiPage, bool]:
        """The routed subject's page: an existing one when the slug or
        the Subject matcher says so, else a new one. Returns (page,
        existed)."""
        slug = slugify(wanted.subject)
        if slug in pages:
            return pages[slug], True
        best: Optional[WikiPage] = None
        best_score = self.subject_similarity_threshold
        for page in pages.values():
            score = subject_similarity(wanted.subject, page.subject)
            if score >= best_score:
                best, best_score = page, score
        if best is not None:
            return best, True
        subject = wanted.subject
        if slug in SPECIAL_KINDS:
            # "overview" / "synthesis" are the two special pages' slugs;
            # a routed subject with that name must not overwrite them.
            subject = f"{subject} (topic)"
        page = WikiPage.new(subject, kind=wanted.kind)
        page.created = page.updated = self._now()
        return page, False

    def _write_source_page(self, episode: Episode, summary: str, now: datetime) -> None:
        """The gist's "writes a summary page in the wiki" -- the raw
        source stays untouched in the EpisodeStore; this is the wiki's
        own record of it, and what page citations point at.
        """
        record = SourcePage(
            episode_id=episode.id,
            summary=summary,
            meeting_id=episode.meeting_id,
            start=episode.start_time,
            end=episode.end_time,
            turn_start=episode.turn_start,
            turn_end=episode.turn_end,
            speakers=list(episode.speakers),
            ingested=now,
            transcript=episode.text,
        )
        (self.sources_dir / f"{episode.id}.md").write_text(record.to_markdown())

    # -- query ---------------------------------------------------------

    def search(
        self,
        query: str,
        filters: Optional[dict[str, Any]] = None,
        include_sources: bool = False,
    ) -> list[Claim]:
        """Score pages, return them best-first. The page is the unit.

        `include_sources=True` also scores the per-episode summary pages
        -- each cites exactly one episode, so those carry exact
        provenance where a synthesised page cannot. Off by default so
        the evaluated representation is the page graph, not the
        summaries.
        """
        merged = dict(filters or {})
        if include_sources:
            merged["include_sources"] = True
        return [claim for claim, _ in self.search_scored(query, merged)]

    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[tuple[Claim, float]]:
        return [(_as_claim(page), score) for page, score in self._scored_pages(query, filters)]

    def claims(self) -> list[Claim]:
        """Every subject page in `Claim` shape, unranked: memory-api's
        `GET /versions` reads a page's id and its last rewrite from it."""
        return [_as_claim(page) for page in self._all_pages()]

    def search_hits(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[SearchHit]:
        """The harness's view: the same pages, but each carries **all** of
        its sources, so the provenance judge can credit a page for any
        episode it was built from."""
        return [_as_hit(page, score) for page, score in self._scored_pages(query, filters)]

    def _scored_pages(self, query: str, filters: Optional[dict[str, Any]]) -> list[tuple[WikiPage, float]]:
        """Index-first selection (score 1.0, the model's judgement), else
        the keyword fallback (its own scores). `filters["k"]` caps the
        selection; `filters["keywords_only"]` forces the fallback --
        the harness's no-model baseline, never the deployed path."""
        filters = filters or {}
        include_sources = bool(filters.get("include_sources"))
        k = int(filters.get("k") or self.select_k)
        query_keywords = keywords(query)
        if not filters.get("keywords_only") and query_keywords:
            pages, how = self._select(query, k)
            self.last_selected_by = how
            if how == "index":
                scored = [(page, 1.0) for page in pages]
                # The model reads one-line summaries, so a detail that lives
                # in a page's body (the helper that caches, the number on a
                # slide) is invisible to it. The remaining slots go to the
                # pages whose text scores on the query's keywords, below the
                # model's picks: they never displace a pick, they are the
                # next answers a second press can show (course memory,
                # 2026-09-14: "which Nuxt helper caches" opened nuxt.js and
                # never the composition API page that holds the answer).
                if len(scored) < k:
                    for page in self._ranked(query):
                        if len(scored) >= k:
                            break
                        if page not in pages:
                            scored.append((page, 0.9))
                return scored
        else:
            self.last_selected_by = "keywords"
        return [(page, page.score(query_keywords)) for page in self._ranked(query, include_sources)]

    def _ranked(self, query: str, include_sources: bool = False) -> list[WikiPage]:
        query_keywords = keywords(query)
        candidates = self._all_pages()
        if include_sources:
            candidates += [_source_as_page(s) for s in self._all_sources()]
        scored = [(p.score(query_keywords), p) for p in candidates]
        scored = [(s, p) for s, p in scored if s > 0.0]
        scored.sort(key=lambda pair: (pair[0], pair[1].updated or _EPOCH), reverse=True)
        return [page for _, page in scored]

    def answer(self, query: str, k: int = 5, file_as: Optional[str] = None,
               log_query: bool = True) -> WikiAnswer:
        """The gist's query, in full: read the index, pick pages, read
        them, synthesise an answer with citations, log it -- and, if
        `file_as` names a subject, file the answer as an `analysis` page
        so the exploration compounds into the wiki instead of
        disappearing into chat history.

        `log_query=False` leaves log.md untouched: the evaluation asks
        hundreds of questions and must not change the wiki (or the
        "recent log" the next selection is shown) by measuring it.
        """
        self._load_conventions()
        now = self._now()
        selected, selected_by = self._select(query, k, include_special=True)
        reply = self.folder.synthesise(query, selected)
        if reply is None:
            why = _why(self.folder)
            if log_query:
                log.append(self.log_path, "query", query, detail=f"- FAILED: synthesis {why}", now=now)
            return WikiAnswer(text="", pages=selected, failed=why)

        by_subject = {p.subject.lower(): p for p in selected}
        cited = [by_subject[c.lower()] for c in reply.cited if c.lower() in by_subject]
        if not cited and reply.cited:
            # The model cited subjects it was not shown; fall back to the
            # pages it was shown rather than claiming no provenance.
            cited = selected
        sources: list[Source] = []
        for page in cited:
            for s in page.sources:
                if not any(x.episode_id == s.episode_id for x in sources):
                    sources.append(s)

        result = WikiAnswer(text=reply.text.strip(), pages=cited, sources=sources, selected_by=selected_by)
        detail = f"- selected by {selected_by}\n" + ("\n".join(f"- cited `{p.slug}`" for p in cited) or "- cited nothing")

        if file_as:
            existing = {p.slug: p for p in self._read_pages()}
            slug = slugify(file_as)
            if slug in SPECIAL_KINDS:
                slug = f"{slug}-analysis"
            page = existing.get(slug) or WikiPage(subject=file_as, slug=slug, kind="analysis", created=now)
            old_body = page.body
            page.apply(result.text, [p.slug for p in cited], None, now=now)
            page.sources = list(sources)
            self._save(page)
            self._rebuild_index()
            result.filed_as = page.slug
            detail += f"\n- filed as `{page.slug}`"
            if old_body and old_body != page.body:
                log.append(self.log_path, "supersede", page.subject,
                           detail=f"replaced by query `{query}`. Previous body:\n{log.quote(old_body)}", now=now)

        if log_query or file_as:
            log.append(self.log_path, "query", query, detail=detail, now=now)
        return result

    def _select(self, query: str, k: int, include_special: bool = False) -> tuple[list[WikiPage], str]:
        """The gist's step one: the model reads the index and names the
        pages to open. Falls back to keyword ranking when the call fails
        or the index is empty; the caller records which happened.

        `include_special` lets `answer()` open `overview` / `synthesis`
        for a broad question. `search()` never gets them: they cite no
        source, so as hits they score as irrelevant and, worse, they won
        the top rank for "the kinetic battery decision" and a recall card
        went out with no citation (demo, 2026-09-10; pre-registration
        amendment 3.8)."""
        pages = self._all_pages()
        if not pages:
            return [], "index"
        subjects = self.folder.select(query, self._index_for_model(), k, recent=log.recent(self.log_path))
        if subjects is None:
            fallback = self._ranked(query)[:k]
            logger.info("wiki select: model gave no page list (%s); keyword fallback over %d pages -> %s",
                        _why(self.folder), len(pages), [p.slug for p in fallback])
            return fallback, "keywords"
        logger.info("wiki select: read the index (%d pages, %d sources), k=%d, query=%r -> model named %s",
                    len(pages), len(self._all_sources()), k, query[:90], subjects)
        # The two special pages may be opened for a question -- a broad
        # one is best answered from the synthesis -- though they carry no
        # citations of their own. Never for a search hit.
        by_slug = {p.slug: p for p in [*pages, *(self._special_pages() if include_special else [])]}
        chosen: list[WikiPage] = []
        for subject in subjects:
            page = by_slug.get(slugify(subject))
            if page is None:
                best, best_score = None, self.subject_similarity_threshold
                for candidate in pages:
                    score = subject_similarity(subject, candidate.subject)
                    if score >= best_score:
                        best, best_score = candidate, score
                page = best
            if page is not None and page not in chosen:
                chosen.append(page)
        logger.info("wiki select: opened %s", [(p.slug, p.kind) for p in chosen[:k]])
        return chosen[:k], "index"

    # -- lint ----------------------------------------------------------

    def lint(self, check_contradictions: bool = True) -> wiki_lint.LintReport:
        """All of the gist's checks, and the pass is logged. Pass
        `check_contradictions=False` to skip the two that need the model:
        the contradiction verdicts (one call per candidate pair) and the
        gaps / questions / sources call (one call over the index).
        """
        self._load_conventions()
        now = self._now()
        pages = self._all_pages()
        report = wiki_lint.lint(
            pages,
            sources=self._all_sources(),
            now=now,
            folder=self.folder if check_contradictions else None,
        )
        extra: list[str] = []
        if report.contradictions_checked:
            extra.append(f"- {report.pairs_compared} pairs compared" + (
                f", {report.pairs_skipped} candidate pairs unchecked" if report.pairs_skipped else ""))
            suggestions = self.folder.suggest(self._index_for_model(), log.recent(self.log_path))
            if suggestions is None:
                extra.append(f"- FAILED: suggestions {_why(self.folder)}")
            else:
                by_subject = {p.subject.lower(): p for p in pages}
                for gap in suggestions.gaps:
                    page = by_subject.get(gap.subject.strip().lower())
                    if page is not None:  # a gap on a page the wiki does not have is not a gap in the wiki
                        report.findings.append(wiki_lint.Finding("gap", page.slug, page.subject, gap.missing.strip()))
                report.suggested_questions = list(suggestions.questions)
                report.suggested_sources = list(suggestions.sources)
                extra.append(f"- {len(suggestions.questions)} questions, {len(suggestions.sources)} sources suggested")
        else:
            extra.append("- contradictions not checked, no gaps or suggestions")

        counts = ", ".join(f"{kind} {n}" for kind, n in report.counts().items()) or "clean"
        detail = "\n".join([f"- {report.pages_checked} pages, {report.sources_checked} sources: {counts}", *extra])
        log.append(self.log_path, "lint", f"{len(report)} finding(s)", detail=detail, now=now)
        return report

    # -- files ---------------------------------------------------------

    @property
    def conventions(self) -> str:
        return self._load_conventions()

    def _all_pages(self) -> list[WikiPage]:
        """The subject pages -- what search, lint and routing see. The two
        special pages are excluded: an overview mentions everything and
        would win every keyword query for the wrong reason."""
        return [p for p in self._read_pages() if p.kind not in SPECIAL_KINDS]

    def overview_text(self) -> str:
        """`overview.md`: the map of the wiki (the course, the lecturers,
        the topics by lecture). Never a search hit -- it cites no source --
        but the assistant's answer step reads it as context so a question
        about the whole ("who teaches this course") does not depend on
        which topic page ranked first (2026-09-15)."""
        for page in self._special_pages():
            if page.kind == "overview":
                return page.body
        return ""

    def _special_pages(self) -> list[WikiPage]:
        return [p for p in self._read_pages() if p.kind in SPECIAL_KINDS]

    def _read_pages(self) -> list[WikiPage]:
        return [WikiPage.from_markdown(p.read_text()) for p in sorted(self.pages_dir.glob("*.md"))]

    def _all_sources(self) -> list[SourcePage]:
        out: list[SourcePage] = []
        for path in sorted(self.sources_dir.glob("*.md")):
            try:
                out.append(SourcePage.from_markdown(path.read_text()))
            except (KeyError, ValueError):
                logger.warning("wiki: unreadable source page %s", path.name)
        return out

    def _save(self, page: WikiPage) -> None:
        (self.pages_dir / f"{page.slug}.md").write_text(page.to_markdown())

    def _rebuild_index(self) -> None:
        index_page.write(self.index_path, self._all_pages(), self._all_sources(), self._special_pages())

    def _index_for_model(self) -> str:
        """The catalog as the model sees it: same content as `index.md`,
        no run dates and no episode ids, so prompts -- and cache keys --
        are stable across reruns and across wiped run directories."""
        return index_page.render(self._all_pages(), self._all_sources(), self._special_pages(),
                                 dated=False, ids=False)


def _episode_label(episode: Episode) -> str:
    turns = (
        f" turns {episode.turn_start}–{episode.turn_end}"
        if episode.turn_start is not None and episode.turn_end is not None
        else ""
    )
    return f"{episode.meeting_id or 'session'} {episode.start_time.date().isoformat()}{turns}"


def _links_lost(old_body: str, new_body: str, new_links: list[str]) -> str:
    """Non-empty when the new text keeps fewer than half of the pages the
    old text linked to (`[[subject]]`): what was dropped, for the log."""
    before = {m.strip().lower() for m in re.findall(r"\[\[([^\]]+)\]\]", old_body)}
    if len(before) < 2:
        return ""
    after = {m.strip().lower() for m in re.findall(r"\[\[([^\]]+)\]\]", new_body)} | {str(l).strip().lower() for l in new_links}
    kept = before & after
    if len(kept) * 2 >= len(before):
        return ""
    dropped = sorted(before - after)
    return f"{len(dropped)} of {len(before)} links: {', '.join(dropped[:6])}"


def _why(folder) -> str:
    return getattr(folder, "last_failure", None) or "returned nothing"


def _source_as_page(source: SourcePage) -> WikiPage:
    page = WikiPage(
        subject=source.label,
        slug=source.slug,
        kind="concept",
        body=source.summary,
        sources=[source.as_source()],
        created=source.ingested,
        updated=source.ingested,
    )
    return page


def _as_hit(page: WikiPage, score: float = 0.0) -> SearchHit:
    return SearchHit(
        id=uuid5(NAMESPACE_URL, f"wiki:{page.slug}"),
        text=page.body,
        subject=page.subject,
        sources=[Provenance(s.meeting_id, s.turn_start, s.turn_end) for s in page.sources],
        score=score,
    )


def _as_claim(page: WikiPage) -> Claim:
    """A page in `Claim` shape, so `evaluate.py` can score it unchanged.

    Two things this costs, both real and both worth reporting rather than
    hiding:

      - **`id` is derived from the slug**, not random, so it is stable
        across runs -- a page is a durable thing, unlike a freshly
        extracted claim.
      - **Provenance collapses.** A page draws on many sources, but
        `Claim` carries one `meeting_id` and one turn range, so only the
        newest source's is reported. `provenance_overlap_f1` will
        therefore under-score this backend structurally: it can only ever
        match a page against one of the meetings that page synthesises.
        That is a property of comparing a page-shaped representation
        under a claim-shaped judge, not a retrieval failure.
    """
    newest = page.newest_source()
    return Claim(
        id=uuid5(NAMESPACE_URL, f"wiki:{page.slug}"),
        episode_id=newest.episode_id if newest else uuid5(NAMESPACE_URL, f"wiki-src:{page.slug}"),
        text=page.body,
        subject=page.subject,
        type="context",
        timestamp=page.updated or _EPOCH,
        meeting_id=newest.meeting_id if newest else None,
        turn_start=newest.turn_start if newest else None,
        turn_end=newest.turn_end if newest else None,
    )
