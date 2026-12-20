"""Tests for the robustness work: chunking, retry, JSON-extraction
leniency, and configurable parse-error handling. No real network/paid
calls -- litellm.completion is mocked directly, same discipline as
test_llm_claim_extractor.py. litellm.token_counter()/get_model_info()
are local (tokenizer) computations, not network calls, so they're used
directly, unmocked, throughout.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import litellm
import pytest

from memory.distill.llm_claim_extractor import (
    LLMClaimExtractor,
    _chunk_budget_tokens,
    _extract_json,
    _split_into_sentences,
    chunk_text,
)
from memory.models import Episode

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)
MODEL = "openai/gpt-4o-mini"


def _episode(text: str) -> Episode:
    return Episode(text=text, speakers=["alice", "bob"], start_time=T0, end_time=T0)


def _fake_response(claims: list[dict] | None = None, content: str | None = None) -> SimpleNamespace:
    body = content if content is not None else json.dumps({"claims": claims or []})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))])


# --- pure functions ----------------------------------------------------


def test_split_into_sentences_splits_on_terminal_punctuation() -> None:
    sentences = _split_into_sentences("First sentence. Second sentence! Third one? Fourth.")
    assert sentences == ["First sentence.", "Second sentence!", "Third one?", "Fourth."]


def test_chunk_text_returns_the_whole_text_unchanged_when_it_fits() -> None:
    text = "a short episode that easily fits any real budget."
    assert chunk_text(text, MODEL, max_tokens=1000) == [text]


def test_chunk_text_splits_an_oversized_text_into_multiple_pieces() -> None:
    sentence = "The team discussed the quarterly roadmap in detail today. "
    text = sentence * 200  # comfortably exceeds a small token budget

    chunks = chunk_text(text, MODEL, max_tokens=100)

    assert len(chunks) > 1
    for chunk in chunks:
        assert litellm.token_counter(model=MODEL, text=chunk) <= 100 + 50  # + slack for overlap join


def test_chunk_text_overlaps_consecutive_chunks() -> None:
    sentence = "The team discussed the quarterly roadmap in detail today. "
    text = sentence * 200

    chunks = chunk_text(text, MODEL, max_tokens=100)

    # the tail of one chunk reappears at the start of the next
    first_tail_sentence = _split_into_sentences(chunks[0])[-1]
    assert first_tail_sentence in chunks[1]


def test_chunk_budget_tokens_uses_a_conservative_fallback_for_unknown_models(monkeypatch) -> None:
    from memory.distill.llm_claim_extractor import (
        DEFAULT_MAX_INPUT_TOKENS_FALLBACK, _OLLAMA_PROMPT_SURROUND_TOKENS, _RESERVED_OVERHEAD_TOKENS,
        ollama_effective_window,
    )

    # A model litellm has never heard of, on a cloud-style route: the generic fallback.
    assert _chunk_budget_tokens("made-up-provider/model-xyz") == DEFAULT_MAX_INPUT_TOKENS_FALLBACK - _RESERVED_OVERHEAD_TOKENS

    # The same on an ollama route still runs at MEMORY_OLLAMA_NUM_CTX, and the
    # budget is bounded by that window (2026-09-24), fallback or not.
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "16384")
    assert _chunk_budget_tokens("ollama/totally-made-up-model-xyz") == min(
        DEFAULT_MAX_INPUT_TOKENS_FALLBACK, ollama_effective_window() - _OLLAMA_PROMPT_SURROUND_TOKENS
    ) - _RESERVED_OVERHEAD_TOKENS


def test_extract_json_strips_a_markdown_fence() -> None:
    content = '```json\n{"claims": []}\n```'
    assert _extract_json(content) == '{"claims": []}'


def test_extract_json_finds_the_json_object_amid_prose() -> None:
    content = 'Sure, here are the claims:\n{"claims": []}\nLet me know if you need anything else!'
    assert _extract_json(content) == '{"claims": []}'


def test_extract_json_is_a_noop_on_already_clean_json() -> None:
    content = '{"claims": []}'
    assert _extract_json(content) == content


# --- retry ---------------------------------------------------------------


def test_num_retries_is_passed_to_litellm_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs) or _fake_response([]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    LLMClaimExtractor(model=MODEL, num_retries=5).extract(_episode("short episode"))

    assert calls[0]["num_retries"] == 5


def test_num_retries_defaults_to_env_var_then_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    from memory.distill.llm_claim_extractor import DEFAULT_NUM_RETRIES

    monkeypatch.delenv("MEMORY_LLM_NUM_RETRIES", raising=False)
    assert LLMClaimExtractor().num_retries == DEFAULT_NUM_RETRIES

    monkeypatch.setenv("MEMORY_LLM_NUM_RETRIES", "7")
    assert LLMClaimExtractor().num_retries == 7

    assert LLMClaimExtractor(num_retries=2).num_retries == 2


def test_timeout_is_passed_to_litellm_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Found the hard way: a real run hung indefinitely with no timeout
    set at all -- litellm.completion() applies none on its own.
    """
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs) or _fake_response([]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    LLMClaimExtractor(model=MODEL, timeout=15.0).extract(_episode("short episode"))

    assert calls[0]["timeout"] == 15.0


def test_timeout_defaults_to_env_var_then_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    from memory.distill.llm_claim_extractor import DEFAULT_TIMEOUT_SECONDS

    monkeypatch.delenv("MEMORY_LLM_TIMEOUT_SECONDS", raising=False)
    assert LLMClaimExtractor().timeout == DEFAULT_TIMEOUT_SECONDS

    monkeypatch.setenv("MEMORY_LLM_TIMEOUT_SECONDS", "120")
    assert LLMClaimExtractor().timeout == 120.0

    assert LLMClaimExtractor(timeout=5.0).timeout == 5.0


# --- parse-error handling -------------------------------------------------


def _invalid_type_response() -> SimpleNamespace:
    return _fake_response(
        content=json.dumps(
            {
                "claims": [
                    {"text": "a valid claim", "type": "decision"},
                    {"text": "an invalid claim", "type": "action_item"},  # not a real ClaimType
                ]
            }
        )
    )


def test_parse_error_skips_and_logs_by_default(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _invalid_type_response())
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    with caplog.at_level(logging.WARNING):
        claims = LLMClaimExtractor(model=MODEL).extract(_episode("short episode"))

    assert claims == []
    assert any("failed to parse" in record.message for record in caplog.records)


def test_parse_error_raises_when_configured_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _invalid_type_response())
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    extractor = LLMClaimExtractor(model=MODEL, on_parse_error="raise")
    with pytest.raises(Exception):
        extractor.extract(_episode("short episode"))


def test_on_parse_error_rejects_an_unknown_value() -> None:
    with pytest.raises(ValueError, match="on_parse_error"):
        LLMClaimExtractor(on_parse_error="explode")  # type: ignore[arg-type]


def test_a_persistent_timeout_is_skipped_by_default_not_crashed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Found running a real 105-episode batch against Azure: one episode
    timed out on every retry attempt, crashing the entire run. A single
    slow/large chunk must not cost the whole batch's progress.
    """

    def raise_timeout(**kwargs):
        raise litellm.Timeout(message="Request timed out.", model=MODEL, llm_provider="azure")

    monkeypatch.setattr(litellm, "completion", raise_timeout)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    claims = LLMClaimExtractor(model=MODEL).extract(_episode("short episode"))

    assert claims == []


def test_a_persistent_timeout_raises_when_configured_to(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_timeout(**kwargs):
        raise litellm.Timeout(message="Request timed out.", model=MODEL, llm_provider="azure")

    monkeypatch.setattr(litellm, "completion", raise_timeout)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    extractor = LLMClaimExtractor(model=MODEL, on_parse_error="raise")
    with pytest.raises(litellm.Timeout):
        extractor.extract(_episode("short episode"))


def test_a_genuinely_malformed_json_response_is_also_skipped_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _fake_response(content="not json at all {{{"))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    claims = LLMClaimExtractor(model=MODEL).extract(_episode("short episode"))

    assert claims == []


# --- chunked extraction end-to-end ----------------------------------------


def test_extract_calls_the_llm_once_per_chunk_and_merges_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        chunk_index = len(calls)
        return _fake_response([{"text": f"claim from chunk {chunk_index}", "type": "context"}])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setattr("memory.distill.llm_claim_extractor._chunk_budget_tokens", lambda model: 30)

    sentence = "The team discussed the quarterly roadmap in detail today. "
    episode = _episode(sentence * 20)

    claims = LLMClaimExtractor(model=MODEL).extract(episode)

    assert len(calls) > 1  # genuinely chunked, not a single call
    assert len(claims) == len(calls)
    assert all(c.episode_id == episode.id for c in claims)


def test_chunked_prompts_are_marked_as_excerpts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(
        litellm, "completion", lambda **kwargs: calls.append(kwargs) or _fake_response([])
    )
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setattr("memory.distill.llm_claim_extractor._chunk_budget_tokens", lambda model: 30)

    sentence = "The team discussed the quarterly roadmap in detail today. "
    LLMClaimExtractor(model=MODEL).extract(_episode(sentence * 20))

    assert len(calls) > 1
    assert all("excerpt from a longer conversation" in c["messages"][1]["content"] for c in calls)


def test_a_single_chunk_episode_prompt_has_no_excerpt_note(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: calls.append(kwargs) or _fake_response([]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    LLMClaimExtractor(model=MODEL).extract(_episode("short episode, fits in one chunk"))

    assert len(calls) == 1
    assert "excerpt from a longer conversation" not in calls[0]["messages"][1]["content"]


def test_caching_is_per_chunk_not_per_whole_episode(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    call_count = 0

    def fake_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        return _fake_response([{"text": f"claim {call_count}", "type": "context"}])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setattr("memory.distill.llm_claim_extractor._chunk_budget_tokens", lambda model: 30)

    sentence = "The team discussed the quarterly roadmap in detail today. "
    episode = _episode(sentence * 20)
    extractor = LLMClaimExtractor(model=MODEL, cache_dir=tmp_path)

    first = extractor.extract(episode)
    calls_after_first = call_count
    second = extractor.extract(episode)

    assert calls_after_first > 1  # genuinely chunked
    assert call_count == calls_after_first  # second run served entirely from per-chunk cache
    assert [c.text for c in first] == [c.text for c in second]
