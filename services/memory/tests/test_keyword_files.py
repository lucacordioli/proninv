"""keyword_files-specific behavior not covered by the shared store
contract suite (test_store_contract.py), since it's about the file
format itself, not the write/search contract every backend shares.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from memory.models import Claim
from memory.store.keyword_files import KeywordFilesStore

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_claim_text_containing_a_literal_dash_line_round_trips(tmp_path) -> None:
    """Regression test: a naive `str.split("---", 2)` parser would treat a
    `---` line inside the claim's own body as the closing delimiter,
    truncating the text. Line-based delimiter detection must not.
    """
    text = "before the rule\n---\nafter the rule, still part of the claim"
    claim = Claim(episode_id=uuid4(), text=text, timestamp=T0)

    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    store.write(claim)

    results = store.search("after the rule")
    assert len(results) == 1
    assert results[0].text == text


def test_search_matches_a_natural_language_question_via_shared_keywords(tmp_path) -> None:
    """Found running a real QMSum evaluation: every query scored zero
    with the old whole-string-substring search, since a question like
    "What was decided on DARPA?" never appears verbatim inside a claim's
    *statement* text, even when a claim is genuinely about DARPA.
    """
    claim = Claim(episode_id=uuid4(), text="The committee approved additional DARPA funding.", timestamp=T0)
    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    store.write(claim)

    results = store.search("What was decided on DARPA?")

    assert len(results) == 1
    assert results[0].id == claim.id


def test_search_does_not_match_purely_on_shared_stopwords(tmp_path) -> None:
    """Without stopword filtering, a query like "what was decided" would
    match nearly every claim on "was" alone -- not meaningfully better
    than the original bug (every query returning nothing).
    """
    claim = Claim(episode_id=uuid4(), text="The weather was nice yesterday.", timestamp=T0)
    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    store.write(claim)

    results = store.search("What was decided on DARPA?")

    assert results == []


def test_search_ranks_by_keyword_overlap_count_not_file_order(tmp_path) -> None:
    """Found via a real evaluation run's own spot-checked results: an
    unranked search let a claim sharing exactly one coincidental word
    with the query rank exactly as well as a claim genuinely sharing
    most of the query's real keywords, crowding out the better match
    from a caller's top-k.
    """
    weak_match = Claim(episode_id=uuid4(), text="The remote control has a nice design.", timestamp=T0)
    strong_match = Claim(
        episode_id=uuid4(), text="The workshop discussed remote sensing research projects.", timestamp=T0
    )
    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    # Written in an order that would put the weak match first under
    # plain file-order iteration, to prove ranking (not write order)
    # decides the result order.
    store.write(weak_match)
    store.write(strong_match)

    results = store.search("What was said about the remote sensing workshop?")

    assert [c.id for c in results] == [strong_match.id, weak_match.id]


def test_meeting_id_and_turn_range_round_trip(tmp_path) -> None:
    """Regression test: `_FRONTMATTER_FIELDS` is a hand-maintained
    whitelist, not a generic dump of every Claim field -- it silently
    dropped meeting_id/turn_start/turn_end the moment those fields were
    added to the model, which made `provenance_overlap_f1` see `None`
    for every claim read back from this store (found by actually running
    a real evaluation: providence-judge scores were all exactly 0.0
    against this backend specifically, not against in_memory).
    """
    claim = Claim(episode_id=uuid4(), text="deploy moved to friday", timestamp=T0, meeting_id="m1", turn_start=32, turn_end=35)
    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    store.write(claim)

    result = store.search("deploy")[0]

    assert result.meeting_id == "m1"
    assert result.turn_start == 32
    assert result.turn_end == 35


def test_search_breaks_overlap_ties_by_recency_not_file_order(tmp_path) -> None:
    """Regression test: found via a real evaluation run producing
    different precision/recall/MRR across repeated, identically
    configured runs -- claim.id is a fresh random UUID every run, so a
    tiebreak based on `sorted(glob(...))` (filename == claim id) silently
    reordered tied candidates on every single run. Recency must decide
    ties deterministically instead, independent of claim id / write order.
    """
    older = Claim(episode_id=uuid4(), text="deploy schedule notes", timestamp=T0)
    newer = Claim(episode_id=uuid4(), text="deploy schedule updates", timestamp=T0 + timedelta(hours=1))
    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    # Written newer-first so a filename/write-order-based tiebreak would
    # (depending on random UUID ordering) sometimes put `older` first --
    # recency must win regardless.
    store.write(newer)
    store.write(older)

    results = store.search("deploy schedule")  # both share 2 keywords -- a tie on overlap count

    assert [c.id for c in results] == [newer.id, older.id]


def test_search_with_only_stopwords_degrades_to_everything(tmp_path) -> None:
    a = Claim(episode_id=uuid4(), text="alpha claim", timestamp=T0)
    b = Claim(episode_id=uuid4(), text="beta claim", timestamp=T0)
    store = KeywordFilesStore(directory=str(tmp_path / "karpathy"))
    store.write(a)
    store.write(b)

    results = store.search("the was")  # entirely stopwords, no real keywords

    assert {c.id for c in results} == {a.id, b.id}
