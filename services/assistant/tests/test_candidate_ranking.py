"""Candidate ranking -- shared by both paths."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from conftest import make_claim

from assistant.models import Intent, Situation
from assistant.pipeline import CandidateRanking


def intent_for(situation: Situation) -> Intent:
    return Intent(kind="recall", situation=situation, reason="test")


def test_real_scores_are_used_when_the_api_gives_them(situation) -> None:
    low = {**make_claim(text="low"), "score": 0.1}
    high = {**make_claim(text="high"), "score": 0.9}

    ranked = CandidateRanking()(intent_for(situation), [low, high])

    assert [candidate.text for candidate in ranked] == ["high", "low"]
    assert ranked[0].rank == 1


def test_store_order_is_trusted_when_no_scores_are_returned(situation) -> None:
    """GET /search returns bare claims today. Falling back to the store's
    own ordering keeps ranking meaningful until scores land.
    """
    ranked = CandidateRanking()(
        intent_for(situation), [make_claim(text="first"), make_claim(text="second")]
    )

    assert [candidate.text for candidate in ranked] == ["first", "second"]
    assert ranked[0].score > ranked[1].score


def test_a_superseded_claim_ranks_below_an_active_one(situation) -> None:
    """The Conflict resolver deliberately lets both stay active and
    points here to disambiguate -- see store/_role_priority.py.
    """
    superseded = {**make_claim(text="old"), "score": 0.9, "status": "superseded"}
    active = {**make_claim(text="current"), "score": 0.6, "status": "active"}

    ranked = CandidateRanking()(intent_for(situation), [superseded, active])

    assert ranked[0].text == "current"


def test_recency_breaks_a_tie(situation) -> None:
    now = datetime.now(timezone.utc)
    older = {**make_claim(text="older", timestamp=(now - timedelta(days=2)).isoformat()), "score": 0.5}
    newer = {**make_claim(text="newer", timestamp=now.isoformat()), "score": 0.5}

    ranked = CandidateRanking()(intent_for(situation), [older, newer])

    assert ranked[0].text == "newer"


def test_a_malformed_timestamp_does_not_crash_ranking(situation) -> None:
    broken = {**make_claim(text="broken"), "score": 0.5, "timestamp": "not-a-date"}

    assert len(CandidateRanking()(intent_for(situation), [broken])) == 1


def test_no_candidates_ranks_to_nothing(situation) -> None:
    assert CandidateRanking()(intent_for(situation), []) == []


def test_query_overlap_breaks_a_tie_between_equal_scores(situation) -> None:
    """The wiki returns its pages all scored 1.0; the one that shares the
    query's words comes first, whatever its timestamp."""
    from assistant.models import MemoryQuery
    intent = Intent(kind="recall", situation=situation, user_initiated=True)
    claims = [
        {"id": "out", "text": "Output modalities include visual displays, tactile, olfactory, audio.", "score": 1.0, "timestamp": "2026-09-12T11:29:00Z"},
        {"id": "h2h", "text": "Speech is about 39 bps and reading about 65 bps; Coupe et al. 2019 on information rates across languages.", "score": 1.0, "timestamp": "2026-09-12T10:57:00Z"},
    ]
    ranked = CandidateRanking()(intent, claims, MemoryQuery(text="the information rates of speech and reading and the paper about languages", k=3))
    assert [r.claim["id"] for r in ranked] == ["h2h", "out"]


def test_a_subject_said_out_loud_breaks_a_tie_before_query_overlap() -> None:
    """The speakers said "error handling"; the query drafter guessed
    "speech recognition". Among pages the wiki scored equal, the one whose
    subject was actually said comes first, even though the guessed one
    shares more words with the query."""
    from assistant.models import MemoryQuery
    situation = Situation(
        as_of=datetime.now(timezone.utc),
        recent_transcript="She said error handling in a conversational agent is central. What were the four kinds?",
    )
    intent = Intent(kind="recall", situation=situation, user_initiated=True)
    claims = [
        {"id": "sr", "subject": "speech recognition", "text": "Speech recognition converts speech to text; errors of recognition are common.", "score": 1.0, "timestamp": "2026-09-13T11:00:00Z"},
        {"id": "eh", "subject": "error handling", "text": "Four error types: no speech detected, nothing recognized, wrong action on a correct recognition, wrong recognition.", "score": 1.0, "timestamp": "2026-09-13T10:00:00Z"},
    ]
    ranked = CandidateRanking()(intent, claims, MemoryQuery(text="the taxonomy of what can go wrong in speech recognition, four kinds", k=3))
    assert [r.claim["id"] for r in ranked] == ["eh", "sr"]
