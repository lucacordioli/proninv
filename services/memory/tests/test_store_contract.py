"""One shared write/search contract, run against every real MemoryStore
backend via parametrization — catches a backend silently diverging from
what the others (and the pipeline) expect.

`karpathy_llm_wiki` is deliberately NOT in this suite, and that is a
result rather than an omission. It is a different *representation*, not
a different index, and it fails this contract on three counts that are
all definitional rather than fixable:

  - its ingest unit is a source, not a claim, so there is no
    `write(claim)` to test;
  - its retrieval unit is a page synthesised over many claims, so
    `write(c)` then `search()` cannot return `c`;
  - a page states current truth and does not retain superseded wording,
    so `include_superseded` has nothing to point at.

Forcing it in would have meant loosening these assertions for every
backend. See `tests/test_karpathy_llm_wiki.py` and
`store/karpathy_llm_wiki.py`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import uuid4

import pytest

from memory.models import Claim
from memory.store import HybridStore, KeywordFilesStore, ScreenpipeStore, VectorOnlyStore

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _make_keyword_files(tmp_path):
    return KeywordFilesStore(directory=str(tmp_path / "karpathy"))


def _make_vector_only(tmp_path):
    return VectorOnlyStore(db_path=str(tmp_path / "vector.db"))


def _make_hybrid(tmp_path):
    return HybridStore(directory=str(tmp_path / "karpathy"), db_path=str(tmp_path / "vector.db"))


def _make_screenpipe(tmp_path):
    return ScreenpipeStore(db_path=str(tmp_path / "screenpipe.db"))


@pytest.fixture(
    params=[_make_keyword_files, _make_vector_only, _make_hybrid, _make_screenpipe],
    ids=["keyword_files", "vector_only", "hybrid", "screenpipe"],
)
def store(request, tmp_path):
    return request.param(tmp_path)


def _claim(
    text: str,
    subject: Optional[str] = None,
    timestamp: datetime = T0,
    role: Optional[str] = None,
) -> Claim:
    return Claim(episode_id=uuid4(), text=text, subject=subject, timestamp=timestamp, role=role)


def test_write_then_search_round_trips(store) -> None:
    claim = _claim("the deploy window is friday 3pm", subject="the friday deploy window")
    store.write(claim)

    results = store.search("deploy")
    assert any(c.id == claim.id for c in results)


def test_provenance_fields_round_trip(store) -> None:
    """Every backend must preserve meeting_id/turn_start/turn_end -- these
    feed memory.evaluate.provenance_overlap_f1, and a backend that
    silently drops them (found once: keyword_files' hand-maintained
    frontmatter field whitelist) would make every claim it returns
    unscoreable by that judge without ever raising an error.
    """
    claim = Claim(episode_id=uuid4(), text="deploy moved to friday", timestamp=T0, meeting_id="m1", turn_start=32, turn_end=35)
    store.write(claim)

    result = next(c for c in store.search("deploy") if c.id == claim.id)

    assert result.meeting_id == "m1"
    assert result.turn_start == 32
    assert result.turn_end == 35


def test_search_with_empty_query_returns_everything_active(store) -> None:
    a = _claim("alpha claim")
    b = _claim("beta claim")
    store.write(a)
    store.write(b)

    assert {c.id for c in store.search("")} == {a.id, b.id}


def test_a_later_claim_with_the_same_subject_supersedes_the_earlier_one(store) -> None:
    earlier = _claim("deploy window is friday 3pm", subject="the friday deploy window", timestamp=T0)
    later = _claim(
        "deploy window moved to monday 10am",
        subject="the friday deploy window",
        timestamp=T0 + timedelta(hours=1),
    )

    store.write(earlier)
    result = store.write(later)

    assert result.superseded == earlier.id
    assert later.supersedes == earlier.id

    active_ids = {c.id for c in store.search("deploy window")}
    assert earlier.id not in active_ids
    assert later.id in active_ids

    all_ids = {c.id for c in store.search("deploy window", filters={"include_superseded": True})}
    assert earlier.id in all_ids


def test_a_near_duplicate_subject_worded_differently_still_supersedes(store) -> None:
    """The point of similarity-based (not exact-string) subject matching:
    LLMClaimExtractor won't always phrase the same real subject
    identically across calls. This pair is calibrated to clear both
    keyword_files' token-overlap threshold and vector_only/hybrid's BGE
    threshold (verified empirically, not assumed) — see each store
    module's own docstring for the underlying mechanism and its limits.
    """
    earlier = _claim(
        "the project alpha launch is scheduled for march",
        subject="the project alpha launch timeline",
        timestamp=T0,
    )
    later = _claim(
        "the project alpha launch slipped to april",
        subject="the project alpha launch deadline",
        timestamp=T0 + timedelta(hours=1),
    )

    store.write(earlier)
    result = store.write(later)

    assert result.superseded == earlier.id
    assert later.supersedes == earlier.id


def test_an_attributed_claim_is_not_superseded_by_an_unattributed_one(store) -> None:
    """Role-based conflict resolution's one rule (no ranking hierarchy --
    see store/conflict_resolver.py): an existing claim with a role is never
    silently overridden by a same-subject claim that has none, even if
    the new one is later. Both stay active -- surfacing the conflict
    rather than picking a side (recall-architecture.svg's own
    "Candidate ranking" step is where disambiguating between live
    candidates is meant to happen, not here at write-time).
    """
    earlier = _claim(
        "the deploy window is friday 3pm",
        subject="the friday deploy window",
        timestamp=T0,
        role="PM",
    )
    later = _claim(
        "the deploy window is monday 10am",
        subject="the friday deploy window",
        timestamp=T0 + timedelta(hours=1),
        role=None,
    )

    store.write(earlier)
    result = store.write(later)

    assert result.superseded is None
    assert later.supersedes is None

    active_ids = {c.id for c in store.search("deploy window")}
    assert earlier.id in active_ids
    assert later.id in active_ids


def test_two_attributed_claims_with_different_roles_still_fall_back_to_recency(store) -> None:
    """No ranking hierarchy exists between roles -- two different
    attributed roles are treated exactly like two unattributed claims:
    recency decides.
    """
    earlier = _claim(
        "the deploy window is friday 3pm",
        subject="the friday deploy window",
        timestamp=T0,
        role="PM",
    )
    later = _claim(
        "the deploy window is monday 10am",
        subject="the friday deploy window",
        timestamp=T0 + timedelta(hours=1),
        role="ME",
    )

    store.write(earlier)
    result = store.write(later)

    assert result.superseded == earlier.id
    assert later.supersedes == earlier.id


def test_an_attributed_claim_still_supersedes_an_unattributed_earlier_one(store) -> None:
    """The asymmetric case: only the *new* claim is attributed -- role
    doesn't block anything here, recency proceeds exactly as it always
    has.
    """
    earlier = _claim(
        "the deploy window is friday 3pm",
        subject="the friday deploy window",
        timestamp=T0,
        role=None,
    )
    later = _claim(
        "the deploy window is monday 10am",
        subject="the friday deploy window",
        timestamp=T0 + timedelta(hours=1),
        role="PM",
    )

    store.write(earlier)
    result = store.write(later)

    assert result.superseded == earlier.id
    assert later.supersedes == earlier.id


def test_claims_without_a_shared_subject_do_not_supersede_each_other(store) -> None:
    # Deliberately two clearly-different real-world subjects, not just
    # two different arbitrary strings -- a short placeholder pair like
    # "fact-a"/"fact-b" would (verified empirically) score as a false
    # match under real BGE, since generic sentence embeddings don't
    # discriminate well on very short strings. See vector_only.py's
    # docstring.
    a = _claim("first fact", subject="the friday afternoon deploy window")
    b = _claim("second fact", subject="the office lunch and coffee plans")

    store.write(a)
    result = store.write(b)

    assert result.superseded is None
    assert {c.id for c in store.search("")} == {a.id, b.id}


def test_claims_without_a_subject_never_supersede(store) -> None:
    a = _claim("some general remark, no subject")
    b = _claim("another general remark, no subject")

    store.write(a)
    result = store.write(b)

    assert result.superseded is None
    assert {c.id for c in store.search("")} == {a.id, b.id}


def test_search_scored_gives_every_hit_a_score_in_order(store) -> None:
    """The score is what a similarity floor applies to and what candidate
    ranking orders by, so every backend must return one, in [0, 1],
    non-increasing, in the same order as `search()`."""
    store.write(_claim("the deploy moves to friday", subject="the deploy window"))
    store.write(_claim("lunch is at noon on friday", subject="lunch plans"))

    scored = store.search_scored("deploy friday")

    assert scored and all(0.0 <= s <= 1.0 for _, s in scored)
    assert [s for _, s in scored] == sorted((s for _, s in scored), reverse=True)
    assert [c.id for c, _ in scored] == [c.id for c in store.search("deploy friday")]


def test_record_ids_and_speaker_round_trip(store) -> None:
    """The records a claim cites (and the speaker derived from them) are
    the turn-level provenance every backend must keep -- a store that
    drops them silently sends "who said it" back to the episode level."""
    cited = [uuid4(), uuid4()]
    claim = Claim(episode_id=uuid4(), text="deploy moved to friday", timestamp=T0, speaker="Professor C",
                  meeting_id="m1", turn_start=32, turn_end=33, record_ids=cited)
    store.write(claim)

    result = next(c for c in store.search("deploy") if c.id == claim.id)

    assert result.record_ids == cited
    assert result.speaker == "Professor C"


def test_a_claim_citing_no_records_round_trips_as_an_empty_list(store) -> None:
    claim = _claim("nothing cited here")
    store.write(claim)
    result = next(c for c in store.search("cited") if c.id == claim.id)
    assert result.record_ids == []


def test_speaker_and_meeting_filters_restrict_the_search(store) -> None:
    """`filters={"speaker": ...}` / `{"meeting_id": ...}` are what a recall
    query becomes once it can name the person or the meeting; every
    backend must honour them the same way (indexed columns on the sqlite
    stores, a frontmatter check on the files)."""
    c = Claim(episode_id=uuid4(), text="the deploy moves to friday", timestamp=T0, speaker="Professor C", meeting_id="m1")
    a = Claim(episode_id=uuid4(), text="the deploy needs a form", timestamp=T0, speaker="Grad A", meeting_id="m1")
    b = Claim(episode_id=uuid4(), text="the deploy budget", timestamp=T0, speaker="Grad A", meeting_id="m2")
    for claim in (c, a, b):
        store.write(claim)

    assert {x.id for x in store.search("deploy", {"speaker": "Grad A"})} == {a.id, b.id}
    assert {x.id for x in store.search("deploy", {"meeting_id": "m1"})} == {c.id, a.id}
    assert {x.id for x in store.search("deploy", {"speaker": "Grad A", "meeting_id": "m2"})} == {b.id}
    assert store.search("deploy", {"speaker": "nobody"}) == []
