"""Speaker attribution (pre-registration amendment 1, section 4): does a
returned unit carry a speaker, and is it the person the query asks
about? Mechanical, so it is a property of the stores, not of a model."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from memory.datasource.evaluation import EvaluationQuery
from memory.eval import judges
from memory.eval.hits import SearchHit
from memory.evaluate import evaluate
from memory.models import Claim

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


class _KeywordStore:
    """Returns every claim sharing a word with the query -- enough store
    to exercise the metric (InMemoryStore matches the whole query as a
    substring, which no question ever is)."""

    def __init__(self) -> None:
        self._claims: list[Claim] = []

    def write(self, claim: Claim) -> None:
        self._claims.append(claim)

    def search_scored(self, query: str, filters=None) -> list[tuple[Claim, float]]:
        words = set(query.lower().split())
        return [(c, 1.0) for c in self._claims if words & set(c.text.lower().split())]

    def search(self, query: str, filters=None) -> list[Claim]:
        return [c for c, _ in self.search_scored(query, filters)]


def test_query_speaker_finds_the_person_a_qmsum_question_names() -> None:
    assert judges.query_speaker("What did C think about setting up the recording equipment?") == "C"
    assert judges.query_speaker("Why did the PM reject the design?") == "PM"
    assert judges.query_speaker("What was A's opinion on the remote?") == "A"
    assert judges.query_speaker("What did Vaughan Gething think of the mental health recovery plan?") == "Vaughan Gething"
    assert judges.query_speaker("What did Tracey Breheny respond to Sian Gwenllian when discussing x?") == "Tracey Breheny"
    assert judges.query_speaker("Summarize Tracey Breheny's view on the plan") == "Tracey Breheny"
    assert judges.query_speaker("Summarize the discussion about the experimental setup") is None
    assert judges.query_speaker("What did the group decide?") is None


def test_speaker_matches_by_letter_last_token_or_full_name() -> None:
    assert judges.speaker_matches("C", "Professor C")
    assert judges.speaker_matches("c", "Grad C")
    assert judges.speaker_matches("Professor C", "Professor C")
    assert judges.speaker_matches("Vaughan Gething", "Vaughan Gething AM")
    assert judges.speaker_matches("Gething", "Vaughan Gething AM")
    assert not judges.speaker_matches("Vaughan Gething", "Lynne Neagle AM")
    assert not judges.speaker_matches("C", "Grad A")
    assert not judges.speaker_matches("C", None)


def test_provenance_containment_scores_the_claims_own_turns() -> None:
    from memory.eval.hits import Provenance
    q = EvaluationQuery(query="x", relevant_text="y", meeting_id="m1", relevant_spans=[(10, 49)])
    inside = SearchHit(id=uuid4(), text="a", sources=[Provenance("m1", 12, 13)])
    half = SearchHit(id=uuid4(), text="b", sources=[Provenance("m1", 48, 51)])
    outside = SearchHit(id=uuid4(), text="c", sources=[Provenance("m1", 60, 61)])
    episode_wide = SearchHit(id=uuid4(), text="d", sources=[Provenance("m1", 0, 99)])
    assert judges.provenance_containment(inside, q) == 1.0          # F1 would have given 0.095
    assert judges.provenance_containment(half, q) == 0.5
    assert judges.provenance_containment(outside, q) == 0.0
    assert judges.provenance_containment(episode_wide, q) == 0.4
    assert judges.provenance_containment(SearchHit(id=uuid4(), text="e", sources=[Provenance("m2", 12, 13)]), q) == 0.0


def test_search_hit_from_claim_carries_the_speaker() -> None:
    claim = Claim(episode_id=uuid4(), text="x", timestamp=T0, speaker="Grad A")
    assert SearchHit.from_claim(claim).speaker == "Grad A"


def test_evaluate_reports_speaker_fill_and_match_over_returned_hits() -> None:
    store = _KeywordStore()
    store.write(Claim(episode_id=uuid4(), text="the deploy moves to friday", timestamp=T0, speaker="Professor C"))
    store.write(Claim(episode_id=uuid4(), text="the deploy needs one consent form", timestamp=T0, speaker="Grad A"))
    store.write(Claim(episode_id=uuid4(), text="the deploy budget is unknown", timestamp=T0))   # no speaker
    queries = [
        EvaluationQuery(query="What did C think about the deploy", relevant_text="friday"),
        EvaluationQuery(query="Summarize the deploy discussion", relevant_text="friday"),
        EvaluationQuery(query="What did A think about lunch?", relevant_text="noon"),         # no "deploy": nothing returned
    ]

    result = evaluate(store, queries, k=5, relevance_threshold=0.5).with_intervals(resamples=50)

    # fill: two of the three "deploy" hits carry a speaker, for both deploy queries; the lunch query returned nothing
    assert result.per_query_speaker_fill == [2 / 3, 2 / 3]
    # match: only the C query names a person; one of its three hits is Professor C
    assert result.per_query_speaker_match == [1 / 3]
    assert "speaker_fill" in result.ci and "speaker_match" in result.ci


def test_evaluate_without_any_speaker_query_reports_fill_only() -> None:
    store = _KeywordStore()
    store.write(Claim(episode_id=uuid4(), text="alpha claim", timestamp=T0, speaker="A"))
    result = evaluate(store, [EvaluationQuery(query="alpha", relevant_text="alpha")], k=5).with_intervals(resamples=10)
    assert result.per_query_speaker_fill == [1.0]
    assert result.per_query_speaker_match == [] and "speaker_match" not in result.ci
