"""No real network/LLM calls -- litellm.token_counter()/get_model_info()
are local (tokenizer + pricing-table) computations, used directly,
unmocked.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memory.cost_estimate import estimate_cost
from memory.models import Episode

T0 = datetime(2026, 8, 22, tzinfo=timezone.utc)
MODEL = "openai/gpt-4o-mini"


def _episode(text: str) -> Episode:
    return Episode(text=text, start_time=T0, end_time=T0)


def test_a_single_short_episode_needs_exactly_one_call() -> None:
    estimate = estimate_cost([_episode("a short episode")], model=MODEL)

    assert estimate.num_episodes == 1
    assert estimate.num_calls == 1
    assert estimate.model == MODEL


def test_more_episodes_scale_the_number_of_calls_and_tokens() -> None:
    one = estimate_cost([_episode("a short episode")], model=MODEL)
    three = estimate_cost([_episode("a short episode")] * 3, model=MODEL)

    assert three.num_episodes == 3
    assert three.num_calls == 3 * one.num_calls
    assert three.estimated_input_tokens == 3 * one.estimated_input_tokens
    assert three.estimated_cost_usd == one.estimated_cost_usd * 3


def test_a_very_long_episode_needs_more_than_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("memory.cost_estimate._chunk_budget_tokens", lambda model: 100)
    sentence = "The team discussed the quarterly roadmap in detail today. "
    long_episode = _episode(sentence * 50)  # comfortably exceeds the patched small budget

    estimate = estimate_cost([long_episode], model=MODEL)

    assert estimate.num_calls > 1


def test_cost_is_nonzero_for_a_real_priced_model() -> None:
    estimate = estimate_cost([_episode("a short episode")], model=MODEL)
    assert estimate.estimated_cost_usd > 0


def test_cost_is_zero_for_an_unpriced_local_model() -> None:
    estimate = estimate_cost([_episode("a short episode")], model="ollama/totally-made-up-model-xyz")
    assert estimate.estimated_cost_usd == 0.0


def test_no_episodes_is_a_valid_zero_estimate() -> None:
    estimate = estimate_cost([], model=MODEL)

    assert estimate.num_episodes == 0
    assert estimate.num_calls == 0
    assert estimate.estimated_cost_usd == 0.0
