"""Karpathy's LLM wiki: ingest, query, lint.

The LLM is faked at the `Folder` boundary — no network, same rule as
`LLMClaimExtractor`'s suite (`test_wiki_fold.py` covers the real
`Folder` against a mocked `litellm.completion`). What is tested here is
that pages are *rewritten* rather than appended to, that the graph is
real, that history survives a rewrite, and that the three operations do
what the gist describes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from memory.models import Episode
from memory.store import KarpathyLLMWikiStore
from memory.wiki import SourcePage, WikiPage, conventions, lint, log
from memory.wiki.review import Takeaways, cli_reviewer
from memory.wiki.fold import Answer, ContradictionVerdict, Gap, PageUpdate, RoutedPage, Suggestions
from memory.wiki.page import Source, slugify, wikilinks

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def episode(text, meeting_id="EN2001a", t=T0, turns=(12, 19)):
    return Episode(
        text=text, speakers=["PM", "ME"], start_time=t, end_time=t + timedelta(minutes=5),
        meeting_id=meeting_id, turn_start=turns[0], turn_end=turns[1],
    )


def routed(*subjects, kind="concept"):
    return [RoutedPage(subject=s, kind=kind) for s in subjects]


class FakeFolder:
    """Scripted stand-in for the LLM. `routes` maps episode text to the
    subjects it touches (a list, or `None` to simulate a failed call);
    `bodies` maps subject (or (subject, text)) to the rewritten body;
    `answers` maps a query to an `Answer`.
    """

    def __init__(self, routes=None, bodies=None, links=None, verdicts=None, answers=None, summaries=None,
                 selections=None, specials=None, suggestions=None, contradicted=()):
        self.routes = routes or {}
        self.bodies = bodies or {}
        self.links = links or {}
        self.verdicts = verdicts or {}
        self.answers = answers or {}
        self.summaries = summaries or {}
        self.selections = selections          # None -> pick every page shown; {query: [...]} otherwise
        self.specials = specials or {}        # kind -> body, or None for "call failed"
        self.suggestions = suggestions
        self.contradicted = set(contradicted)  # (subject, text) pairs that report a contradiction
        self.rewrites = []
        self.synthesised = []
        self.selected = []
        self.special_calls = []
        self.conventions = ""
        self.last_failure = None

    def route(self, ep, existing, recent=""):
        self.seen_subjects = [p.subject for p in existing]
        self.seen_conventions = self.conventions
        self.seen_recent = recent
        result = self.routes.get(ep.text, [])
        if result is None:
            self.last_failure = "unparseable AffectedPages"
            return None
        return [RoutedPage(subject=s) if isinstance(s, str) else s for s in result]

    def rewrite(self, subject, current_body, ep, kind="concept", emphasis=""):
        self.rewrites.append((subject, current_body, ep.text))
        self.emphases = getattr(self, "emphases", []) + [emphasis]
        body = self.bodies.get((subject, ep.text), self.bodies.get(subject, f"{subject}: {ep.text}"))
        if body is None:
            self.last_failure = "unparseable PageUpdate"
            return None
        return PageUpdate(body=body, links=self.links.get(subject, []),
                          contradicted=(subject, ep.text) in self.contradicted)

    def special(self, kind, current_body, index_listing, source_summary):
        self.special_calls.append((kind, current_body, index_listing, source_summary))
        body = self.specials.get(kind, f"{kind} after: {source_summary}")
        if body is None:
            self.last_failure = "unparseable PageUpdate"
            return None
        return PageUpdate(body=body, links=[])

    def select(self, query, index_text, k, recent=""):
        """`selections=None` (the default) plays a failed call, so a test
        that scripts no selection exercises the keyword fallback; a test
        about index-first selection scripts it explicitly."""
        self.selected.append((query, index_text, k, recent))
        if self.selections is None or "FAIL" in query:
            return None
        return self.selections.get(query, [])

    def suggest(self, index_listing, recent):
        return self.suggestions

    def summarise_source(self, ep):
        return self.summaries.get(ep.text, f"Summary of {ep.text}")

    def synthesise(self, query, pages):
        self.synthesised.append((query, [p.subject for p in pages]))
        if query in self.answers:
            return self.answers[query]
        return Answer(text=f"Answer to {query}", cited=[p.subject for p in pages])

    def contradiction(self, sa, ba, sb, bb):
        self.compared = getattr(self, "compared", [])
        self.compared.append((sa, sb))
        return self.verdicts.get(tuple(sorted((sa, sb))))


@pytest.fixture
def wiki(tmp_path):
    def build(folder, **kwargs):
        return KarpathyLLMWikiStore(directory=str(tmp_path / "wiki"), folder=folder, **kwargs)
    return build


def page_text(tmp_path, slug):
    return (tmp_path / "wiki" / "pages" / f"{slug}.md").read_text()


def subject_pages(tmp_path):
    """pages/ minus the two special pages every ingest maintains."""
    return sorted(p.name for p in (tmp_path / "wiki" / "pages").glob("*.md") if p.stem not in ("overview", "synthesis"))


# --- ingest -----------------------------------------------------------

def test_ingest_writes_a_page_the_llm_wrote(wiki, tmp_path) -> None:
    ep = episode("deploy moved to friday")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]},
                            bodies={"the deploy window": "The deploy window is friday at 3pm."}))

    store.ingest_episode(ep)

    assert "The deploy window is friday at 3pm." in page_text(tmp_path, "the-deploy-window")


def test_a_second_source_rewrites_the_page_rather_than_appending(wiki, tmp_path) -> None:
    """The difference between a wiki and a log. The page states what is
    currently true; the old wording is gone.
    """
    first, second = episode("deploy is monday"), episode("deploy moved to friday", t=T0 + timedelta(hours=2))
    folder = FakeFolder(
        routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
        bodies={("the deploy window", first.text): "The deploy window is monday.",
                ("the deploy window", second.text): "The deploy window is friday."},
    )
    store = wiki(folder)

    store.ingest_episode(first)
    store.ingest_episode(second)

    page = page_text(tmp_path, "the-deploy-window")
    assert "friday" in page
    assert "monday" not in page


def test_a_rewrite_that_changes_a_page_is_logged_with_the_old_body(wiki, tmp_path) -> None:
    """The page holds current truth; the log holds what it used to say.
    Without this the representation is lossy — an earlier version
    declared the `supersede` operation and never emitted it.
    """
    first, second = episode("deploy is monday"), episode("deploy moved to friday", t=T0 + timedelta(hours=2))
    store = wiki(FakeFolder(
        routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
        bodies={("the deploy window", first.text): "The deploy window is monday.",
                ("the deploy window", second.text): "The deploy window is friday."},
    ))

    store.ingest_episode(first)
    store.ingest_episode(second)

    supersedes = [e for e in log.read_entries(tmp_path / "wiki" / "log.md") if "] supersede |" in e]
    assert len(supersedes) == 1
    assert "> The deploy window is monday." in supersedes[0]
    assert str(second.id) in supersedes[0]


def test_an_unchanged_rewrite_is_not_logged_as_a_supersession(wiki, tmp_path) -> None:
    first, second = episode("deploy is monday"), episode("nothing new", t=T0 + timedelta(hours=2))
    store = wiki(FakeFolder(
        routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
        bodies={"the deploy window": "The deploy window is monday."},
    ))

    store.ingest_episode(first)
    store.ingest_episode(second)

    assert not any("] supersede |" in e for e in log.read_entries(tmp_path / "wiki" / "log.md"))


def test_the_rewrite_is_given_the_current_page_body(wiki) -> None:
    """It is a rewrite, not a fresh generation — the LLM sees what the
    page already says.
    """
    first, second = episode("deploy is monday"), episode("deploy moved", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
                        bodies={"the deploy window": "The deploy window is monday."})
    store = wiki(folder)

    store.ingest_episode(first)
    store.ingest_episode(second)

    assert folder.rewrites[1][1] == "The deploy window is monday."


def test_one_source_updates_several_pages(wiki, tmp_path) -> None:
    """The gist's "updates relevant entity and concept pages across the
    wiki" — one source, many pages.
    """
    ep = episode("deploy moved, sarah owns the notes")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "release notes ownership"]}))

    store.ingest_episode(ep)

    assert len(subject_pages(tmp_path)) == 2


def test_routing_sees_the_existing_page_list(wiki) -> None:
    """Routing reads the index, not every page — what keeps ingest cheap
    as the wiki grows.
    """
    first, second = episode("a"), episode("b", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["the deploy window"], second.text: []})
    store = wiki(folder)

    store.ingest_episode(first)
    store.ingest_episode(second)

    assert folder.seen_subjects == ["the deploy window"]


def test_a_reworded_subject_lands_on_the_existing_page(wiki, tmp_path) -> None:
    """The router is asked to reuse subjects exactly, but "Deploy window"
    and "the deploy window" are one page. Same Subject matcher the flat
    stores use, one layer up.
    """
    first, second = episode("deploy is monday"), episode("deploy moved to friday", t=T0 + timedelta(hours=1))
    folder = FakeFolder(
        routes={first.text: ["the deploy window"], second.text: ["Deploy Window"]},
        bodies={("the deploy window", first.text): "Monday.", ("the deploy window", second.text): "Friday."},
    )
    store = wiki(folder)

    store.ingest_episode(first)
    touched = store.ingest_episode(second)

    assert touched == ["the-deploy-window"]
    assert len(subject_pages(tmp_path)) == 1
    assert folder.rewrites[1][0] == "the deploy window"   # rewritten under the page's own subject


def test_a_genuinely_different_subject_gets_its_own_page(wiki, tmp_path) -> None:
    ep = episode("deploy and catering")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "catering for the offsite"]}))

    store.ingest_episode(ep)

    assert len(subject_pages(tmp_path)) == 2


def test_two_routed_subjects_resolving_to_one_page_rewrite_it_once(wiki) -> None:
    ep = episode("deploy")
    folder = FakeFolder(routes={ep.text: ["the deploy window", "deploy window"]})
    store = wiki(folder)

    touched = store.ingest_episode(ep)

    assert touched == ["the-deploy-window"]
    assert len(folder.rewrites) == 1


def test_a_routed_kind_is_kept(wiki, tmp_path) -> None:
    ep = episode("sarah joins")
    store = wiki(FakeFolder(routes={ep.text: [RoutedPage(subject="sarah", kind="entity")]}))

    store.ingest_episode(ep)

    assert "kind: entity" in page_text(tmp_path, "sarah")


def test_every_source_gets_its_own_summary_page(wiki, tmp_path) -> None:
    ep = episode("deploy moved to friday")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))

    store.ingest_episode(ep)

    raw = (tmp_path / "wiki" / "sources" / f"{ep.id}.md").read_text()
    assert "Summary of deploy moved to friday" in raw
    assert "EN2001a" in raw
    restored = SourcePage.from_markdown(raw)
    assert restored.episode_id == ep.id
    assert restored.turn_start == 12 and restored.turn_end == 19
    assert restored.ingested is not None


def test_a_page_cites_the_sources_it_was_built_from(wiki, tmp_path) -> None:
    ep = episode("deploy moved to friday")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))

    store.ingest_episode(ep)

    page = page_text(tmp_path, "the-deploy-window")
    assert f"../sources/{ep.id}.md" in page
    assert "turns 12–19" in page


def test_a_source_that_says_nothing_updates_no_page(wiki, tmp_path) -> None:
    ep = episode("uh, right, ok")
    store = wiki(FakeFolder(routes={ep.text: []}))

    store.ingest_episode(ep)

    assert subject_pages(tmp_path) == []
    assert "no pages affected" in (tmp_path / "wiki" / "log.md").read_text()


def test_a_failed_routing_call_is_logged_as_a_failure_not_as_silence(wiki, tmp_path) -> None:
    """"The model said nothing here matters" and "the model's output could
    not be read" are different facts. An earlier version logged both as
    "no pages affected", so a broken model produced a clean-looking empty
    wiki.
    """
    ep = episode("deploy moved")
    store = wiki(FakeFolder(routes={ep.text: None}))

    assert store.ingest_episode(ep) == []

    entry = log.read_entries(tmp_path / "wiki" / "log.md")[0]
    assert "FAILED" in entry and "unparseable" in entry
    assert "no pages affected" not in entry


def test_a_failed_rewrite_skips_that_page_and_says_so(wiki, tmp_path) -> None:
    ep = episode("deploy and notes")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "release notes"]},
                            bodies={"release notes": None}))

    touched = store.ingest_episode(ep)

    assert touched == ["the-deploy-window"]
    entry = log.read_entries(tmp_path / "wiki" / "log.md")[0]
    assert "updated `the-deploy-window`" in entry
    assert "FAILED: `release-notes`" in entry


# --- the schema layer -------------------------------------------------

def test_conventions_are_seeded_and_shown_to_the_model(wiki, tmp_path) -> None:
    ep = episode("deploy")
    folder = FakeFolder(routes={ep.text: []})
    store = wiki(folder)

    store.ingest_episode(ep)

    path = tmp_path / "wiki" / "conventions.md"
    assert path.exists()
    assert folder.seen_conventions == path.read_text() == conventions.DEFAULT_CONVENTIONS


def test_an_edited_conventions_file_reaches_the_next_call(wiki, tmp_path) -> None:
    """The gist's third layer only exists if a person can change it
    without touching code."""
    first, second = episode("a"), episode("b", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: [], second.text: []})
    store = wiki(folder)
    store.ingest_episode(first)

    (tmp_path / "wiki" / "conventions.md").write_text("# Conventions\n\nAlways write in Italian.\n")
    store.ingest_episode(second)

    assert "Italian" in folder.seen_conventions


# --- the graph --------------------------------------------------------

def test_pages_cross_reference_each_other(wiki, tmp_path) -> None:
    ep = episode("deploy and notes")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "release notes"]},
                            links={"the deploy window": ["release notes"]}))

    store.ingest_episode(ep)

    assert "(release-notes.md)" in page_text(tmp_path, "the-deploy-window")


def test_inline_wikilinks_become_links(wiki, tmp_path) -> None:
    ep = episode("deploy")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]},
                            bodies={"the deploy window": "Owned by [[the project manager]] since june."}))

    store.ingest_episode(ep)

    page = WikiPage.from_markdown(page_text(tmp_path, "the-deploy-window"))
    assert page.links == ["the-project-manager"]
    assert wikilinks("see [[A b]] and [[a-b|alias]] and [[c]]") == ["a-b", "c"]


def test_a_rewrite_replaces_links_rather_than_accumulating_them(wiki, tmp_path) -> None:
    """A page that no longer depends on another drops the link; otherwise
    the graph only ever grows and lint measures history, not the wiki."""
    first, second = episode("deploy depends on notes"), episode("deploy no longer depends", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
                        links={"the deploy window": ["release notes"]})
    store = wiki(folder)
    store.ingest_episode(first)
    assert "(release-notes.md)" in page_text(tmp_path, "the-deploy-window")

    folder.links = {}
    store.ingest_episode(second)

    assert "(release-notes.md)" not in page_text(tmp_path, "the-deploy-window")


def test_a_page_round_trips_through_markdown() -> None:
    page = WikiPage.new("the deploy window", kind="entity")
    page.apply("The deploy window is friday, see [[the pm]].", ["release-notes"],
               Source(episode_id=uuid4(), meeting_id="EN2001a", turn_start=12, turn_end=19))

    restored = WikiPage.from_markdown(page.to_markdown())

    assert restored.subject == page.subject
    assert restored.kind == "entity"
    assert restored.body == page.body
    assert restored.links == ["release-notes", "the-pm"]
    assert restored.sources[0].meeting_id == "EN2001a"
    assert restored.sources[0].turn_start == 12


# --- the two special files -------------------------------------------

def test_the_index_is_derived_on_every_ingest(wiki, tmp_path) -> None:
    ep = episode("deploy moved")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))
    store.ingest_episode(ep)
    (tmp_path / "wiki" / "index.md").write_text("stale nonsense")

    second = episode("notes", t=T0 + timedelta(hours=1))
    store.folder.routes[second.text] = ["release notes"]
    store.ingest_episode(second)

    index = (tmp_path / "wiki" / "index.md").read_text()
    assert "stale nonsense" not in index
    assert "pages/the-deploy-window.md" in index and "pages/release-notes.md" in index


def test_the_index_lists_sources_and_groups_by_kind(wiki, tmp_path) -> None:
    ep = episode("sarah and deploy")
    store = wiki(FakeFolder(routes={ep.text: [RoutedPage(subject="sarah", kind="entity"),
                                              RoutedPage(subject="the deploy window")]}))

    store.ingest_episode(ep)

    index = (tmp_path / "wiki" / "index.md").read_text()
    assert index.index("## Start here") < index.index("pages/overview.md") < index.index("## Entities")
    assert index.index("## Entities") < index.index("pages/sarah.md") < index.index("## Concepts")
    assert index.index("## Concepts") < index.index("pages/the-deploy-window.md") < index.index("## Sources")
    assert f"sources/{ep.id}.md" in index


def test_the_log_names_every_page_an_ingest_touched(wiki, tmp_path) -> None:
    ep = episode("deploy moved")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))

    store.ingest_episode(ep)

    entries = log.read_entries(tmp_path / "wiki" / "log.md")
    assert len(entries) == 1
    assert "ingest" in entries[0] and "the-deploy-window" in entries[0]


# --- query ------------------------------------------------------------

def test_search_returns_pages_not_claims(wiki) -> None:
    """"The LLM searches for relevant pages, reads them." The page is the
    retrieval unit; its text is the synthesis, not one claim.
    """
    ep = episode("deploy moved to friday")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]},
                            bodies={"the deploy window": "The deploy window is friday at 3pm."}))
    store.ingest_episode(ep)

    hits = store.search("deploy window")

    assert len(hits) == 1
    assert hits[0].text == "The deploy window is friday at 3pm."
    assert hits[0].subject == "the deploy window"


def test_search_can_include_source_summaries(wiki) -> None:
    ep = episode("deploy moved to friday")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]},
                            summaries={ep.text: "The deploy was moved to friday."}))
    store.ingest_episode(ep)

    assert len(store.search("deploy")) == 1
    hits = store.search("deploy", include_sources=True)
    assert len(hits) == 2
    assert any(h.episode_id == ep.id and h.text == "The deploy was moved to friday." for h in hits)


def test_a_page_keeps_a_stable_id_across_runs(wiki) -> None:
    """A page is durable, unlike a freshly extracted claim whose id is a
    fresh UUID every run — which was a real non-determinism bug in
    keyword_files' ranking.
    """
    ep = episode("deploy moved")
    ids = []
    for _ in range(2):
        store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))
        store.ingest_episode(ep)
        ids.append(store.search("deploy")[0].id)

    assert ids[0] == ids[1]


def test_a_page_carries_its_newest_source_provenance(wiki) -> None:
    ep = episode("deploy moved", turns=(12, 19))
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))
    store.ingest_episode(ep)

    hit = store.search("deploy")[0]

    assert (hit.meeting_id, hit.turn_start, hit.turn_end) == ("EN2001a", 12, 19)


def test_a_page_about_the_subject_outranks_one_that_merely_mentions_it(wiki) -> None:
    """A wiki is keyed by subject, so a page ABOUT something must beat a
    page that references it in one clause. Without weighting the subject,
    both score 1.0 and the tie-break decides — which it got wrong.
    """
    ep = episode("deploy and notes")
    store = wiki(FakeFolder(
        routes={ep.text: ["the deploy window", "release notes ownership"]},
        bodies={"the deploy window": "The deploy window is friday, moved from monday.",
                "release notes ownership": "Sarah owns the notes, agreed after the deploy window moved."},
    ))
    store.ingest_episode(ep)

    assert store.search("deploy window")[0].subject == "the deploy window"


def test_an_empty_query_returns_every_page(wiki) -> None:
    ep = episode("deploy and notes")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "release notes"]}))
    store.ingest_episode(ep)

    assert len(store.search("")) == 2


def test_answer_reads_the_selected_pages_and_cites_them(wiki, tmp_path) -> None:
    """The gist's query in full: pick pages, read them, answer with
    citations that reach back to the transcript."""
    ep = episode("deploy and notes", turns=(12, 19))
    folder = FakeFolder(
        routes={ep.text: ["the deploy window", "release notes"]},
        bodies={"the deploy window": "Friday at 3pm.", "release notes": "Sarah owns them."},
        selections={"when is the deploy?": ["the deploy window"]},
        answers={"when is the deploy?": Answer(text="Friday at 3pm.", cited=["the deploy window"])},
    )
    store = wiki(folder)
    store.ingest_episode(ep)

    reply = store.answer("when is the deploy?")

    assert reply.text == "Friday at 3pm."
    assert reply.selected_by == "index"
    assert [p.slug for p in reply.pages] == ["the-deploy-window"]
    assert reply.sources[0].episode_id == ep.id and reply.sources[0].turn_start == 12
    assert folder.synthesised[0][1] == ["the deploy window"]   # only the selected page was read
    assert "pages/the-deploy-window.md" in folder.selected[0][1]  # the model was shown the index
    assert "query | when is the deploy?" in (tmp_path / "wiki" / "log.md").read_text()


def test_answer_reads_the_index_first_and_opens_only_what_it_names(wiki) -> None:
    """The gist's query: index first, then drill in. The synthesis call
    never sees pages the selection step did not name."""
    ep = episode("deploy, notes, catering")
    folder = FakeFolder(
        routes={ep.text: ["the deploy window", "release notes", "catering"]},
        selections={"who owns the notes?": ["Release Notes"]},   # reworded: matched, not string-compared
    )
    store = wiki(folder)
    store.ingest_episode(ep)

    reply = store.answer("who owns the notes?")

    assert folder.synthesised[0][1] == ["release notes"]
    assert reply.selected_by == "index"


def test_a_failed_selection_falls_back_to_keywords_and_says_so(wiki, tmp_path) -> None:
    ep = episode("deploy")
    folder = FakeFolder(routes={ep.text: ["the deploy window"]}, selections={})   # "FAIL" in query -> None
    store = wiki(folder)
    store.ingest_episode(ep)

    reply = store.answer("FAIL: when is the deploy?")

    assert reply.selected_by == "keywords"
    assert [p.slug for p in reply.pages] == ["the-deploy-window"]
    assert "selected by keywords" in (tmp_path / "wiki" / "log.md").read_text()


def test_answer_can_be_filed_as_an_analysis_page(wiki, tmp_path) -> None:
    """"Exploration compounds into the knowledge base rather than
    disappearing into chat history."""
    ep = episode("deploy")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]},
                            bodies={"the deploy window": "Friday."}))
    store.ingest_episode(ep)

    store.folder.selections = {"when is the deploy?": ["the deploy window"]}
    reply = store.answer("when is the deploy?", file_as="deploy timing question")

    assert reply.filed_as == "deploy-timing-question"
    filed = WikiPage.from_markdown(page_text(tmp_path, "deploy-timing-question"))
    assert filed.kind == "analysis"
    assert filed.links == ["the-deploy-window"]
    assert filed.sources[0].episode_id == ep.id
    assert "pages/deploy-timing-question.md" in (tmp_path / "wiki" / "index.md").read_text()


def test_answer_on_an_empty_wiki_does_not_call_the_model(wiki) -> None:
    folder = FakeFolder()
    store = wiki(folder)

    reply = store.answer("anything?")

    assert reply.pages == [] and reply.failed is None


# --- lint -------------------------------------------------------------

def test_lint_finds_a_missing_cross_reference() -> None:
    """The gist's "missing cross-references": a page names another page's
    subject in its body and does not link to it."""
    deploy = WikiPage.new("the deploy window")
    notes = WikiPage.new("release notes ownership")
    catering = WikiPage.new("catering")
    deploy.apply("Friday. Sarah writes the release notes after the deploy.", [], Source(episode_id=uuid4()))
    notes.apply("Sarah owns them. See [[the deploy window]].", [], Source(episode_id=uuid4()))
    catering.apply("Pizza.", [], Source(episode_id=uuid4()))

    missing = lint.lint([deploy, notes, catering]).of_kind("missing-link")

    assert [(f.slug, f.detail.split("`")[1]) for f in missing] == [("the-deploy-window", "release-notes-ownership")]


def test_lint_finds_a_dangling_link() -> None:
    """The gist's "important concepts mentioned but lacking their own
    page" — a link pointing at nothing.
    """
    page = WikiPage.new("the deploy window")
    page.apply("Depends on the release process.", ["release-process"], Source(episode_id=uuid4()))

    assert len(lint.lint([page]).of_kind("dangling")) == 1


def test_lint_finds_an_orphan_page() -> None:
    linked = WikiPage.new("a")
    orphan = WikiPage.new("b")
    linked.apply("x", [], Source(episode_id=uuid4()))
    orphan.apply("y", ["a"], Source(episode_id=uuid4()))

    orphans = {f.slug for f in lint.lint([linked, orphan]).of_kind("orphan")}

    assert orphans == {"b"}


def test_lint_finds_a_page_that_cites_nothing() -> None:
    page = WikiPage.new("the deploy window")
    page.body = "Something, from nowhere."

    assert len(lint.lint([page]).of_kind("sourceless")) == 1


def test_lint_finds_a_page_a_newer_source_has_passed_by() -> None:
    """The gist's "stale claims that newer sources have superseded". A
    source ingested after the page's last update, about the page's
    subject, that the page does not cite — the page may now be wrong.
    Not a calendar check: an untouched page is only stale if something
    newer says otherwise.
    """
    page = WikiPage.new("the deploy window")
    page.apply("The deploy is monday.", [], Source(episode_id=uuid4()), now=T0)
    newer = SourcePage(episode_id=uuid4(), summary="The deploy window moved to friday.",
                       meeting_id="EN2001b", ingested=T0 + timedelta(days=1))
    older = SourcePage(episode_id=uuid4(), summary="The deploy window was discussed.",
                       ingested=T0 - timedelta(days=1))
    unrelated = SourcePage(episode_id=uuid4(), summary="Catering for the offsite.", ingested=T0 + timedelta(days=1))

    stale = lint.lint([page], sources=[newer, older, unrelated], now=T0 + timedelta(days=2)).of_kind("stale")

    assert len(stale) == 1
    assert "EN2001b" in stale[0].detail


def test_a_page_that_cites_the_newer_source_is_not_stale() -> None:
    eid = uuid4()
    page = WikiPage.new("the deploy window")
    page.apply("Friday.", [], Source(episode_id=eid), now=T0)
    newer = SourcePage(episode_id=eid, summary="The deploy window moved to friday.", ingested=T0 + timedelta(days=1))

    assert lint.lint([page], sources=[newer]).of_kind("stale") == []


def test_an_untouched_page_is_not_stale_by_age_alone() -> None:
    page = WikiPage.new("old business")
    page.apply("Decided ages ago.", [], Source(episode_id=uuid4()), now=T0 - timedelta(days=400))

    assert lint.lint([page], now=T0).of_kind("stale") == []


# --- lint: contradictions (the one check that needs the model) --------

def test_lint_reports_a_contradiction_between_two_pages() -> None:
    """The gist's first lint check. Not decidable from structure — two
    pages can be perfectly well-formed and still disagree.
    """
    a, b = WikiPage.new("the deploy window"), WikiPage.new("the deploy schedule")
    a.apply("The deploy is friday.", [], Source(episode_id=uuid4()))
    b.apply("The deploy is monday.", [], Source(episode_id=uuid4()))
    folder = FakeFolder(verdicts={("the deploy schedule", "the deploy window"):
                                  ContradictionVerdict(contradicts=True, detail="friday vs monday")})

    report = lint.lint([a, b], folder=folder)
    findings = report.of_kind("contradiction")

    assert len(findings) == 1
    assert "friday vs monday" in findings[0].detail
    assert report.pairs_compared == 1 and report.pairs_skipped == 0


def test_lint_stays_quiet_when_two_pages_merely_differ() -> None:
    a, b = WikiPage.new("the deploy window"), WikiPage.new("the deploy schedule")
    a.apply("The deploy is friday.", [], Source(episode_id=uuid4()))
    b.apply("Deploys are announced a week ahead.", [], Source(episode_id=uuid4()))
    folder = FakeFolder(verdicts={("the deploy schedule", "the deploy window"):
                                  ContradictionVerdict(contradicts=False)})

    assert lint.lint([a, b], folder=folder).of_kind("contradiction") == []


def test_only_plausibly_related_pages_are_compared() -> None:
    """Every pair is quadratic and most pairs share nothing. Only pages
    that link to each other or share subject vocabulary are candidates.
    """
    a, b, c = WikiPage.new("the deploy window"), WikiPage.new("the deploy schedule"), WikiPage.new("catering")
    for page in (a, b, c):
        page.apply("x", [], Source(episode_id=uuid4()))
    folder = FakeFolder()

    lint.lint([a, b, c], folder=folder)

    assert folder.compared == [("the deploy window", "the deploy schedule")]


def test_linked_pages_are_compared_even_without_shared_words() -> None:
    a, b = WikiPage.new("the deploy window"), WikiPage.new("catering")
    a.apply("x", ["catering"], Source(episode_id=uuid4()))
    b.apply("y", [], Source(episode_id=uuid4()))
    folder = FakeFolder()

    lint.lint([a, b], folder=folder)

    assert folder.compared == [("the deploy window", "catering")]


def test_pairs_beyond_the_cap_are_reported_as_unchecked_not_clean() -> None:
    pages = [WikiPage.new(f"deploy step {i}") for i in range(4)]   # 6 candidate pairs
    for page in pages:
        page.apply("x", [], Source(episode_id=uuid4()))
    folder = FakeFolder()

    report = lint.lint(pages, folder=folder, max_pairs=2)

    assert (report.pairs_compared, report.pairs_skipped) == (2, 4)
    assert "4 candidate pairs left unchecked" in lint.render(report)


def test_contradiction_checking_is_opt_in() -> None:
    """Structural checks alone cost nothing; the model is asked only when
    a folder is passed.
    """
    a, b = WikiPage.new("the deploy window"), WikiPage.new("the deploy schedule")
    for page in (a, b):
        page.apply("x", [], Source(episode_id=uuid4()))
    folder = FakeFolder()

    report = lint.lint([a, b])

    assert not hasattr(folder, "compared")
    assert not report.contradictions_checked


def test_the_store_runs_all_six_checks_and_logs_the_pass(wiki, tmp_path) -> None:
    ep = episode("deploy and release date")
    store = wiki(FakeFolder(
        routes={ep.text: ["the deploy window", "the release date"]},
        bodies={"the deploy window": "Friday.", "the release date": "Monday."},
        links={"the deploy window": ["the release date"]},
        verdicts={("the deploy window", "the release date"):
                  ContradictionVerdict(contradicts=True, detail="friday vs monday")},
        suggestions=Suggestions(
            gaps=[Gap(subject="The Release Date", missing="no date has been given"),
                  Gap(subject="a page that does not exist", missing="ignored")],
            questions=["Who signs off the release?"], sources=["the release checklist"]),
    ))
    store.ingest_episode(ep)

    full = store.lint()
    assert len(full.of_kind("contradiction")) == 1
    gaps = full.of_kind("gap")
    assert [(g.slug, g.detail) for g in gaps] == [("the-release-date", "no date has been given")]
    assert full.suggested_questions == ["Who signs off the release?"]
    assert "- source: the release checklist" in lint.render(full)
    quick = store.lint(check_contradictions=False)
    assert quick.of_kind("contradiction") == [] and quick.of_kind("gap") == [] and quick.suggested_questions is None
    lint_entries = [e for e in log.read_entries(tmp_path / "wiki" / "log.md") if "] lint |" in e]
    assert len(lint_entries) == 2
    assert "contradiction 1, gap 1" in lint_entries[0] and "1 questions, 1 sources suggested" in lint_entries[0]
    assert "contradictions not checked" in lint_entries[1]


def test_a_single_well_sourced_page_lints_clean() -> None:
    page = WikiPage.new("the deploy window")
    page.apply("The deploy window is friday.", [], Source(episode_id=uuid4()))

    report = lint.lint([page])

    assert len(report) == 0
    assert "Nothing to report" in lint.render(report)


def test_slugify_is_stable() -> None:
    assert slugify("The Deploy Window!") == "the-deploy-window"


# --- the gist's ingest details ----------------------------------------

def test_a_contradicting_rewrite_is_flagged_in_the_ingest_log(wiki, tmp_path) -> None:
    """The gist's "noting where new data contradicts old claims": the page
    keeps one line about the earlier statement (the model's job, via the
    rewrite rules) and the ingest entry flags the page (the store's job)."""
    first, second = episode("deploy is monday"), episode("deploy moved to friday", t=T0 + timedelta(hours=1))
    store = wiki(FakeFolder(
        routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
        bodies={("the deploy window", first.text): "Monday.",
                ("the deploy window", second.text): "Friday. (Earlier: monday -- superseded.)"},
        contradicted={("the deploy window", second.text)},
    ))

    store.ingest_episode(first)
    store.ingest_episode(second)

    entries = [e for e in log.read_entries(tmp_path / "wiki" / "log.md") if "] ingest |" in e]
    assert "(contradiction noted)" not in entries[0]
    assert "updated `the-deploy-window` (contradiction noted)" in entries[1]
    assert "(Earlier: monday -- superseded.)" in page_text(tmp_path, "the-deploy-window")


def test_routing_is_shown_the_recent_log(wiki) -> None:
    """The gist: the log helps the LLM understand what's been done recently."""
    first, second = episode("a"), episode("b", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["the deploy window"], second.text: []})
    store = wiki(folder)

    store.ingest_episode(first)
    assert folder.seen_recent == "(nothing yet)"
    store.ingest_episode(second)

    assert "ingest | EN2001a 2026-08-22" in folder.seen_recent


def test_overview_and_synthesis_are_rewritten_after_every_ingest(wiki, tmp_path) -> None:
    """The gist lists "an overview, a synthesis" among the wiki's pages."""
    ep = episode("deploy moved")
    folder = FakeFolder(routes={ep.text: ["the deploy window"]},
                        specials={"overview": "Covers [[the deploy window]].", "synthesis": "Deploy is friday."})
    store = wiki(folder)

    store.ingest_episode(ep)

    assert [c[0] for c in folder.special_calls] == ["overview", "synthesis"]
    assert "pages/the-deploy-window.md" in folder.special_calls[0][2]       # shown the index (undated)
    assert "updated" not in folder.special_calls[0][2]
    assert folder.special_calls[0][3] == f"Summary of {ep.text}"           # and the new source
    overview = WikiPage.from_markdown(page_text(tmp_path, "overview"))
    assert overview.kind == "overview" and overview.links == ["the-deploy-window"]
    assert "Deploy is friday." in page_text(tmp_path, "synthesis")
    assert "pages/overview.md" in (tmp_path / "wiki" / "index.md").read_text()


def test_an_overview_rewrite_that_drops_the_map_is_refused(wiki, tmp_path) -> None:
    """2026-09-20: Gemma 3 4B returned a summary of one screen as the whole
    overview; the course map (its links) was gone. Fewer than half of the
    links kept = refused, the page stands, the log says why."""
    first = episode("deploy moved")
    folder = FakeFolder(routes={first.text: ["the deploy window"]},
                        specials={"overview": "Map: [[the deploy window]], [[sarah]], [[the budget]], [[lunch]].", "synthesis": "x"})
    store = wiki(folder)
    store.ingest_episode(first)

    folder.specials["overview"] = "The session began with an overview of the capture process."
    second = episode("lunch is at noon")
    folder.routes[second.text] = ["lunch"]
    store.ingest_episode(second)

    overview = page_text(tmp_path, "overview")
    assert "[[sarah]]" in overview and "capture process" not in overview
    assert "REFUSED: the rewrite dropped 4 of 4 links" in (tmp_path / "wiki" / "log.md").read_text()

    folder.specials["overview"] = "Map: [[the deploy window]], [[sarah]] and now [[lunch]]."   # keeps half: an update
    store.ingest_episode(episode("a third thing"))
    assert "now [[lunch]]" in page_text(tmp_path, "overview")


def test_special_pages_stay_out_of_search_and_lint(wiki) -> None:
    ep = episode("deploy moved")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]},
                            specials={"overview": "deploy deploy deploy", "synthesis": "deploy"}))
    store.ingest_episode(ep)

    assert [c.subject for c in store.search("deploy")] == ["the deploy window"]
    assert store.lint(check_contradictions=False).pages_checked == 1


def test_a_failed_special_rewrite_keeps_the_old_page_and_is_logged(wiki, tmp_path) -> None:
    first, second = episode("a"), episode("b", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["x"], second.text: ["x"]}, specials={"synthesis": "First."})
    store = wiki(folder)
    store.ingest_episode(first)

    folder.specials = {"synthesis": None}
    store.ingest_episode(second)

    assert "First." in page_text(tmp_path, "synthesis")
    assert "ingest | synthesis.md" in (tmp_path / "wiki" / "log.md").read_text()


# --- review: the gist's "discusses key takeaways with you" -------------

def test_propose_returns_the_takeaways_without_touching_pages(wiki, tmp_path) -> None:
    ep = episode("deploy and notes")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "release notes"]}))
    first = episode("deploy", t=T0 - timedelta(hours=1))
    store.folder.routes[first.text] = ["the deploy window"]
    store.ingest_episode(first)

    takeaways = store.propose(ep)

    assert takeaways.summary == f"Summary of {ep.text}"
    assert [p.subject for p in takeaways.pages] == ["the deploy window", "release notes"]
    assert takeaways.existing == {"the deploy window"}
    assert "release-notes.md" not in subject_pages(tmp_path)              # nothing rewritten yet
    assert (tmp_path / "wiki" / "sources" / f"{ep.id}.md").exists()      # but the summary page is there
    assert "(new)" in takeaways.render() and "the deploy window (concept)" in takeaways.render()


def test_the_reviewer_can_drop_add_and_emphasise(wiki, tmp_path) -> None:
    """The gist: "I read the summaries, check the updates, and guide the
    LLM on what to emphasize." What the reviewer changed is on record."""
    ep = episode("deploy, notes, and a joke")
    folder = FakeFolder(routes={ep.text: ["the deploy window", "the joke"]})

    def reviewer(t):
        t.drop("the joke")
        t.add("release notes", "concept")
        t.emphasise("who owns the follow-up")
        return t

    store = wiki(folder, reviewer=reviewer)
    touched = store.ingest_episode(ep)

    assert touched == ["the-deploy-window", "release-notes"]
    assert set(folder.emphases) == {"who owns the follow-up"}
    entry = log.read_entries(tmp_path / "wiki" / "log.md")[0]
    assert 'reviewed: dropped `the joke`; added `release notes`; emphasis: "who owns the follow-up"' in entry


def test_the_reviewer_can_skip_a_source(wiki, tmp_path) -> None:
    ep = episode("small talk")
    store = wiki(FakeFolder(routes={ep.text: ["small talk"]}), reviewer=lambda t: None)

    assert store.ingest_episode(ep) == []
    assert subject_pages(tmp_path) == []
    assert "skipped by the reviewer" in (tmp_path / "wiki" / "log.md").read_text()
    assert f"sources/{ep.id}.md" in (tmp_path / "wiki" / "index.md").read_text()


def test_the_default_reviewer_approves_everything_and_leaves_no_trace(wiki, tmp_path) -> None:
    ep = episode("deploy")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}))

    store.ingest_episode(ep)

    entry = log.read_entries(tmp_path / "wiki" / "log.md")[0]
    assert "reviewed" not in entry
    assert store.folder.emphases == [""]


def test_a_per_call_reviewer_overrides_the_store_default(wiki) -> None:
    ep = episode("deploy")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}), reviewer=lambda t: None)

    assert store.ingest_episode(ep, reviewer=lambda t: t) == ["the-deploy-window"]


def test_the_cli_reviewer_parses_one_line_of_instructions() -> None:
    import io
    t = Takeaways(episode_id=uuid4(), label="EN2001a", summary="Deploy moved.",
                  pages=[RoutedPage(subject="the deploy window"), RoutedPage(subject="the joke")])

    out = cli_reviewer(t, stdin=io.StringIO("- the joke; + sarah entity; ! the owner\n"), stdout=io.StringIO())

    assert [p.subject for p in out.pages] == ["the deploy window", "sarah"]
    assert out.pages[1].kind == "entity" and out.emphasis == "the owner"
    assert cli_reviewer(t, stdin=io.StringIO("skip\n"), stdout=io.StringIO()) is None
    assert cli_reviewer(t, stdin=io.StringIO("\n"), stdout=io.StringIO()) is t


# --- found by reading a simulated wiki end to end ----------------------

def test_a_two_keyword_subject_is_not_mentioned_by_one_shared_word() -> None:
    """"deploy timing" was flagged as mentioned by every page containing
    the word "deploy". Half the keywords is not enough when half is one."""
    timing = WikiPage.new("deploy timing")
    sarah = WikiPage.new("sarah", kind="entity")
    sarah.apply("Sarah owns the release notes for the deploy window.", [], Source(episode_id=uuid4()))
    timing.apply("Friday.", [], Source(episode_id=uuid4()))

    assert lint.lint([timing, sarah]).of_kind("missing-link") == []


def test_unlinked_is_not_repeated_when_missing_links_are_named() -> None:
    a, b = WikiPage.new("the deploy window"), WikiPage.new("sarah", kind="entity")
    a.apply("Sarah runs it.", [], Source(episode_id=uuid4()))
    b.apply("x", [], Source(episode_id=uuid4()))

    report = lint.lint([a, b])

    assert [f.slug for f in report.of_kind("missing-link")] == ["the-deploy-window"]
    assert [f.slug for f in report.of_kind("unlinked")] == ["sarah"]


def test_a_reworded_link_target_lands_on_the_existing_page(wiki, tmp_path) -> None:
    """Links fragment exactly the way routed subjects did: "Deploy
    Window" must resolve to the-deploy-window, not dangle."""
    first, second = episode("deploy"), episode("notes", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["the deploy window"], second.text: ["release notes"]},
                        links={"release notes": ["Deploy Window"]},
                        bodies={"release notes": "See [[deploy window]] for timing."})
    store = wiki(folder)
    store.ingest_episode(first)
    store.ingest_episode(second)

    page = WikiPage.from_markdown(page_text(tmp_path, "release-notes"))
    assert page.links == ["the-deploy-window"]
    assert store.lint(check_contradictions=False).of_kind("dangling") == []


def test_a_routed_subject_cannot_overwrite_a_special_page(wiki, tmp_path) -> None:
    ep = episode("let's write an overview")
    store = wiki(FakeFolder(routes={ep.text: ["overview"]}, specials={"overview": "The map."}))

    touched = store.ingest_episode(ep)

    assert touched == ["overview-topic"]
    assert "The map." in page_text(tmp_path, "overview")


def test_filing_an_answer_under_an_existing_name_supersedes_it(wiki, tmp_path) -> None:
    ep = episode("deploy")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window"]}, selections={"q": ["the deploy window"]},
                            answers={"q": Answer(text="Monday.", cited=["the deploy window"])}))
    store.ingest_episode(ep)
    store.answer("q", file_as="deploy timing")
    store.folder.answers["q"] = Answer(text="Friday.", cited=["the deploy window"])

    store.answer("q", file_as="deploy timing")

    assert "Friday." in page_text(tmp_path, "deploy-timing") and "Monday." not in page_text(tmp_path, "deploy-timing")
    assert any("] supersede | deploy timing" in e and "> Monday." in e
               for e in log.read_entries(tmp_path / "wiki" / "log.md"))


def test_supersede_entries_follow_their_ingest_entry(wiki, tmp_path) -> None:
    first, second = episode("deploy is monday"), episode("deploy moved", t=T0 + timedelta(hours=1))
    store = wiki(FakeFolder(routes={first.text: ["the deploy window"], second.text: ["the deploy window"]},
                            bodies={("the deploy window", first.text): "Monday.", ("the deploy window", second.text): "Friday."}))
    store.ingest_episode(first)
    store.ingest_episode(second)

    heads = [e.splitlines()[0] for e in log.read_entries(tmp_path / "wiki" / "log.md")]
    assert [h.split("] ")[1].split(" |")[0] for h in heads] == ["ingest", "ingest", "supersede"]


def test_the_recent_log_shown_to_the_model_carries_no_run_dates(wiki) -> None:
    """Otherwise a rerun on another day changes every prompt and misses
    every cache entry."""
    first, second = episode("a"), episode("b", t=T0 + timedelta(hours=1))
    folder = FakeFolder(routes={first.text: ["x"], second.text: []})
    store = wiki(folder)
    store.ingest_episode(first)
    store.ingest_episode(second)

    assert folder.seen_recent.startswith("ingest | EN2001a 2026-08-22 turns 12–19")
    assert "[20" not in folder.seen_recent


def test_the_source_page_lists_the_pages_it_updated(wiki, tmp_path) -> None:
    ep = episode("deploy and notes")
    store = wiki(FakeFolder(routes={ep.text: ["the deploy window", "release notes"]}))

    store.ingest_episode(ep)

    record = SourcePage.from_markdown((tmp_path / "wiki" / "sources" / f"{ep.id}.md").read_text())
    assert record.pages == ["the-deploy-window", "release-notes"]
    assert record.turn_start == 12


def test_the_reviewer_sees_a_reworded_subject_as_existing(wiki) -> None:
    first, second = episode("deploy"), episode("more deploy", t=T0 + timedelta(hours=1))
    store = wiki(FakeFolder(routes={first.text: ["the deploy window"], second.text: ["Deploy Window", "catering"]}))
    store.ingest_episode(first)

    takeaways = store.propose(second)

    assert takeaways.existing == {"deploy window"}
    assert "catering (concept)  (new)" in takeaways.render()


def test_a_broad_question_may_open_the_synthesis_page(wiki) -> None:
    ep = episode("deploy")
    folder = FakeFolder(routes={ep.text: ["the deploy window"]}, specials={"synthesis": "Deploy is friday."},
                        selections={"where are we?": ["synthesis"]})
    store = wiki(folder)
    store.ingest_episode(ep)

    store.answer("where are we?")

    assert folder.synthesised[0][1] == ["synthesis"]


def test_search_is_the_index_first_selection_with_a_keyword_fallback(wiki) -> None:
    """One endpoint for every backend: `search()` on a wiki is the gist's
    step one -- the model reads the index and names pages -- and falls
    back to keyword scoring only when that call fails."""
    ep = episode("deploy and notes")
    folder = FakeFolder(routes={ep.text: ["the deploy window", "release notes"]},
                        bodies={"the deploy window": "Friday.", "release notes": "Sarah owns them, after the deploy."},
                        selections={"who owns the notes?": ["release notes"]})
    store = wiki(folder)
    store.ingest_episode(ep)

    chosen = store.search_scored("who owns the notes?")
    assert [(c.subject, s) for c, s in chosen] == [("release notes", 1.0)]
    assert store.last_selected_by == "index"

    fallback = store.search_scored("FAIL deploy")
    assert [c.subject for c, _ in fallback][0] == "the deploy window" and all(s < 1.0 for _, s in fallback)
    assert store.last_selected_by == "keywords"

    forced = store.search_scored("who owns the notes?", {"keywords_only": True})
    assert store.last_selected_by == "keywords" and [c.subject for c, _ in forced] == ["release notes"]


def test_search_never_returns_the_special_pages_even_when_the_model_names_them(tmp_path) -> None:
    """The model reads the index, which lists overview and synthesis, and
    may name them; a search hit must be a subject page with sources."""
    from memory.store.karpathy_llm_wiki import KarpathyLLMWikiStore
    from memory.wiki.page import WikiPage
    from datetime import datetime, timezone

    class Folder:
        conventions = ""
        last_failure = None
        def select(self, query, index_text, k, recent=""):
            return ["synthesis", "overview", "the deploy window"]

    store = KarpathyLLMWikiStore(directory=str(tmp_path / "wiki"), folder=Folder())
    now = datetime(2026, 8, 22, tzinfo=timezone.utc)
    for subject, kind in (("the deploy window", "concept"), ("overview", "overview"), ("synthesis", "synthesis")):
        page = WikiPage(subject=subject, slug=subject.replace(" ", "-"), kind=kind, created=now, updated=now)
        page.apply(f"{subject} body", [], None, now=now)
        store._save(page)
    store._rebuild_index()

    hits = store.search_hits("deploy", {"k": 5})
    assert [h.subject for h in hits] == ["the deploy window"]

    opened, _ = store._select("deploy", 5, include_special=True)
    assert [p.slug for p in opened] == ["synthesis", "overview", "the-deploy-window"]   # answer() may open them


# --- the special pages' own cadence (2026-09-22) ----------------------------


def test_special_pages_are_deferred_to_their_cadence_and_batched(wiki, tmp_path, caplog) -> None:
    """The live app rewrites overview/synthesis at most hourly: the two
    calls cost the same whether one source or twenty came in."""
    import logging

    now = {"t": T0}
    first, second, third = episode("a"), episode("b", t=T0 + timedelta(minutes=10)), episode("c", t=T0 + timedelta(minutes=90))
    folder = FakeFolder(routes={first.text: ["x"], second.text: ["y"], third.text: ["z"]})
    store = wiki(folder, clock=lambda: now["t"], special_every_seconds=3600)

    store.ingest_episode(first)
    assert [c[0] for c in folder.special_calls] == ["overview", "synthesis"]   # no overview yet: written at once
    assert store.next_special_at() is None                                     # nothing pending

    now["t"] = T0 + timedelta(minutes=10)
    with caplog.at_level(logging.INFO, logger="memory.store.karpathy_llm_wiki"):
        store.ingest_episode(second)
    assert len(folder.special_calls) == 2                                      # deferred
    assert "special pages deferred (1 summaries pending" in caplog.text
    assert store.next_special_at() == T0 + timedelta(hours=1)
    assert f"Summary of {first.text}" in page_text(tmp_path, "synthesis")
    assert f"Summary of {second.text}" not in page_text(tmp_path, "synthesis")

    now["t"] = T0 + timedelta(minutes=90)
    store.ingest_episode(third)                                                # the hour is up: both summaries, one call pair
    assert [c[0] for c in folder.special_calls[2:]] == ["overview", "synthesis"]
    assert folder.special_calls[2][3] == f"Summary of {second.text}\n\nSummary of {third.text}"
    assert store.next_special_at() is None
    overview = WikiPage.from_markdown(page_text(tmp_path, "overview"))
    assert overview.updated == T0 + timedelta(minutes=90)


def test_flush_special_pages_is_the_forced_rewrite_the_drain_asks_for(wiki, tmp_path) -> None:
    now = {"t": T0}
    first, second = episode("a"), episode("b", t=T0 + timedelta(minutes=10))
    folder = FakeFolder(routes={first.text: ["x"], second.text: ["y"]})
    store = wiki(folder, clock=lambda: now["t"], special_every_seconds=3600)
    store.ingest_episode(first)
    now["t"] = T0 + timedelta(minutes=10)
    store.ingest_episode(second)
    assert len(folder.special_calls) == 2

    assert store.flush_special_pages() is False               # not due, not forced
    assert store.flush_special_pages(force=True) is True
    assert len(folder.special_calls) == 4 and folder.special_calls[2][3] == f"Summary of {second.text}"
    assert store.flush_special_pages(force=True) is False     # nothing new since: no call spent
    assert len(folder.special_calls) == 4


def test_special_every_zero_keeps_the_per_ingest_rewrite(wiki, monkeypatch) -> None:
    monkeypatch.delenv("MEMORY_WIKI_SPECIAL_EVERY_SECONDS", raising=False)
    first, second = episode("a"), episode("b", t=T0 + timedelta(minutes=1))
    folder = FakeFolder(routes={first.text: ["x"], second.text: ["y"]})
    store = wiki(folder)
    assert store.special_every_seconds == 0

    store.ingest_episode(first)
    store.ingest_episode(second)

    assert [c[0] for c in folder.special_calls] == ["overview", "synthesis"] * 2
    assert store.flush_special_pages(force=True) is False and store.next_special_at() is None

    monkeypatch.setenv("MEMORY_WIKI_SPECIAL_EVERY_SECONDS", "3600")
    assert wiki(FakeFolder()).special_every_seconds == 3600
