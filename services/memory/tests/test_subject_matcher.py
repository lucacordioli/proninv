from __future__ import annotations

from memory.models import Claim
from memory.store.subject_matcher import (
    best_matching_active_claim,
    subject_similarity,
)


def _claim(subject: str, status: str = "active"):
    from datetime import datetime, timezone
    from uuid import uuid4

    return Claim(
        episode_id=uuid4(),
        text="irrelevant for this test",
        subject=subject,
        status=status,
        timestamp=datetime(2026, 8, 22, tzinfo=timezone.utc),
    )


def test_identical_subjects_score_a_perfect_match() -> None:
    assert subject_similarity("the friday deploy window", "the friday deploy window") == 1.0


def test_disjoint_subjects_score_zero() -> None:
    # No shared tokens at all, including function words like "the" --
    # this module doesn't filter stopwords, so a fair disjoint example
    # must avoid them on both sides.
    assert subject_similarity("friday deploy window", "office lunch coffee plans") == 0.0


def test_a_near_duplicate_subject_scores_above_zero_below_one() -> None:
    score = subject_similarity("the project alpha launch timeline", "the project alpha launch deadline")
    assert 0.0 < score < 1.0


def test_two_word_slugs_sharing_one_word_score_exactly_half() -> None:
    # The concrete case that motivated richer subject phrasing: a bare
    # 2-word slug pair sharing one word can't be distinguished from an
    # unrelated 2-word pair sharing an arbitrary word -- both land at
    # the same F1. This is documented, not silently different.
    assert subject_similarity("fact-a", "fact-b") == 0.5
    assert subject_similarity("deploy-window", "deploy-schedule") == 0.5


def test_is_case_insensitive() -> None:
    assert subject_similarity("Deploy Window", "deploy window") == 1.0


def test_either_side_empty_scores_zero() -> None:
    assert subject_similarity("", "the friday deploy window") == 0.0
    assert subject_similarity("the friday deploy window", "") == 0.0


def test_is_symmetric() -> None:
    a, b = "the project alpha launch timeline", "the project alpha launch deadline"
    assert subject_similarity(a, b) == subject_similarity(b, a)


def test_best_matching_active_claim_returns_none_below_threshold() -> None:
    candidates = [_claim("the office lunch plans")]
    assert best_matching_active_claim(candidates, "the friday deploy window", threshold=0.6) is None


def test_best_matching_active_claim_returns_the_match_above_threshold() -> None:
    candidates = [_claim("the project alpha launch timeline")]
    match = best_matching_active_claim(candidates, "the project alpha launch deadline", threshold=0.6)
    assert match is not None
    assert match.subject == "the project alpha launch timeline"


def test_best_matching_active_claim_picks_the_highest_scoring_candidate() -> None:
    weaker = _claim("the project alpha launch timeline")
    stronger = _claim("the project alpha launch deadline schedule")
    candidates = [weaker, stronger]

    match = best_matching_active_claim(candidates, "the project alpha launch deadline", threshold=0.3)

    assert match is stronger


def test_best_matching_active_claim_ignores_candidates_without_a_subject() -> None:
    candidates = [_claim(subject=None)]  # type: ignore[arg-type]
    assert best_matching_active_claim(candidates, "the friday deploy window", threshold=0.0) is None
