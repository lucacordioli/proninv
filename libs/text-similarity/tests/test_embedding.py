from __future__ import annotations

import pytest

from text_similarity import cosine_similarity, embed


def test_embed_is_deterministic() -> None:
    assert embed("the deploy window is friday") == embed("the deploy window is friday")


def test_identical_text_has_similarity_one() -> None:
    vector = embed("topic shift detection")
    assert cosine_similarity(vector, vector) == pytest.approx(1.0)


def test_similar_text_scores_higher_than_unrelated_text() -> None:
    a = embed("the deploy window moved to monday morning")
    b = embed("the deploy window is now monday at ten am")
    c = embed("the coffee machine on the third floor is broken")

    assert cosine_similarity(embed("the deploy window moved"), a) > 0
    assert cosine_similarity(a, b) > cosine_similarity(a, c)


def test_empty_text_has_zero_norm_but_does_not_crash() -> None:
    vector = embed("")
    assert cosine_similarity(vector, vector) == 0.0
