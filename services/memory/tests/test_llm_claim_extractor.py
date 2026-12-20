"""No real network/paid calls here — litellm.completion is mocked
directly, same "never hit the real network in tests" discipline used
everywhere else in this codebase.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import litellm
import pytest

from memory.distill.llm_claim_extractor import (
    DEFAULT_MODEL,
    ClaimExtractionResult,
    LLMClaimExtractor,
)
from memory.models import Episode

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _episode(text: str = "we're moving the deploy to friday") -> Episode:
    return Episode(
        text=text,
        speakers=["alice", "bob"],
        start_time=T0,
        end_time=T0,
        frame_refs=[42],
        meeting_id="meeting_a",
        turn_start=3,
        turn_end=7,
    )


def _fake_response(claims: list[dict]) -> SimpleNamespace:
    content = json.dumps({"claims": claims})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_extract_maps_llm_response_into_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return _fake_response(
            [{"text": "deploy moved to friday", "subject": "deploy-window", "type": "decision", "speaker": "alice"}]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    # The repo's .env (MEMORY_LLM_TEMPERATURE=1 for gpt-5) reaches the test
    # container through compose's env_file; this test pins the default.
    monkeypatch.delenv("MEMORY_LLM_TEMPERATURE", raising=False)

    episode = _episode()
    extractor = LLMClaimExtractor(model="openai/gpt-4o-mini")
    claims = extractor.extract(episode)

    assert len(claims) == 1
    claim = claims[0]
    assert claim.text == "deploy moved to friday"
    assert claim.subject == "deploy-window"
    assert claim.type == "decision"
    assert claim.speaker == "alice"
    assert claim.episode_id == episode.id
    assert claim.timestamp == episode.start_time
    assert claim.frame_ref == 42
    assert claim.meeting_id == "meeting_a"
    assert claim.turn_start == 3
    assert claim.turn_end == 7

    assert len(calls) == 1
    assert calls[0]["model"] == "openai/gpt-4o-mini"
    assert calls[0]["temperature"] == 0.0
    assert "response_format" not in calls[0]


def test_uses_structured_response_format_when_the_model_supports_it(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return _fake_response([])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: True)

    LLMClaimExtractor(model="openai/gpt-4o-mini").extract(_episode())

    assert calls[0]["response_format"] is ClaimExtractionResult


def test_empty_claims_list_is_a_valid_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _fake_response([]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    claims = LLMClaimExtractor().extract(_episode("just some small talk, nothing worth remembering"))

    assert claims == []


def test_model_defaults_to_env_var_then_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_LLM_MODEL", raising=False)
    assert LLMClaimExtractor().model == DEFAULT_MODEL

    monkeypatch.setenv("MEMORY_LLM_MODEL", "ollama/qwen2.5:7b")
    assert LLMClaimExtractor().model == "ollama/qwen2.5:7b"

    # explicit constructor arg wins over the env var
    assert LLMClaimExtractor(model="anthropic/claude-x").model == "anthropic/claude-x"


def test_temperature_defaults_to_env_var_then_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_LLM_TEMPERATURE", raising=False)
    assert LLMClaimExtractor().temperature == 0.0

    monkeypatch.setenv("MEMORY_LLM_TEMPERATURE", "0.4")
    assert LLMClaimExtractor().temperature == 0.4

    # explicit constructor arg wins over the env var
    assert LLMClaimExtractor(temperature=0.9).temperature == 0.9


def test_caching_avoids_a_second_llm_call_for_the_same_episode_and_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    call_count = 0

    def fake_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        return _fake_response([{"text": "cached claim", "type": "context"}])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    extractor = LLMClaimExtractor(model="openai/gpt-4o-mini", cache_dir=tmp_path)
    episode = _episode()

    first = extractor.extract(episode)
    second = extractor.extract(episode)

    assert call_count == 1  # second call served entirely from cache
    assert [c.text for c in first] == [c.text for c in second] == ["cached claim"]


def test_cache_is_scoped_per_model(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    call_count = 0

    def fake_completion(**kwargs):
        nonlocal call_count
        call_count += 1
        return _fake_response([{"text": f"claim from {kwargs['model']}", "type": "context"}])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    episode = _episode()
    LLMClaimExtractor(model="openai/gpt-4o-mini", cache_dir=tmp_path).extract(episode)
    LLMClaimExtractor(model="anthropic/claude-x", cache_dir=tmp_path).extract(episode)

    assert call_count == 2  # different model -> different cache key -> not reused


# -- record-level provenance (turns cited by the model) --------------------

def _episode_with_records() -> Episode:
    from memory.models import Record, RecordContext, SpeakerRef, SpeechDetail

    def rec(i: int, who: str, text: str) -> Record:
        return Record(
            modality="speech", text=text, start_time=T0, end_time=T0,
            context=RecordContext(meeting_id="meeting_a", turn_index=10 + i, frame_ref=100 + i),
            detail=SpeechDetail(speaker=SpeakerRef(label=who)),
        )

    return Episode.from_records([rec(0, "Professor C", "we should move the deploy"),
                                 rec(1, "Grad A", "to friday then"),
                                 rec(2, "Professor C", "fine, friday")])


def test_cited_turns_give_the_claim_its_records_speaker_and_turn_span(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _fake_response(
        [{"text": "deploy moved to friday", "subject": "the deploy window", "type": "decision", "turns": [1, 2]}]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    episode = _episode_with_records()
    (claim,) = LLMClaimExtractor(model="openai/gpt-4o-mini").extract(episode)

    assert claim.record_ids == [episode.records[1].record_id, episode.records[2].record_id]
    assert claim.speaker in {"Grad A", "Professor C"}          # one each: a tie, either is defensible
    assert (claim.turn_start, claim.turn_end) == (11, 12)      # the cited turns, not the episode's 10-12
    assert claim.frame_ref == 101


def test_majority_speaker_of_cited_turns_wins_over_the_drafts_guess(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _fake_response(
        [{"text": "x", "speaker": "somebody else", "turns": [0, 2]}]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    (claim,) = LLMClaimExtractor(model="openai/gpt-4o-mini").extract(_episode_with_records())
    assert claim.speaker == "Professor C"


def test_out_of_range_turn_is_ignored_and_the_episode_provenance_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: _fake_response(
        [{"text": "x", "speaker": "Grad A", "turns": [7]}]))
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    episode = _episode_with_records()
    (claim,) = LLMClaimExtractor(model="openai/gpt-4o-mini").extract(episode)
    assert claim.record_ids == []
    assert claim.speaker == "Grad A"
    assert (claim.turn_start, claim.turn_end) == (episode.turn_start, episode.turn_end) == (10, 12)


def test_the_prompt_shows_the_indexed_labelled_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return _fake_response([])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    LLMClaimExtractor(model="openai/gpt-4o-mini").extract(_episode_with_records())
    user = calls[0]["messages"][1]["content"]
    assert "[0] Professor C: we should move the deploy" in user
    assert "[1] Grad A: to friday then" in user
    assert "Participants: Professor C, Grad A" in user
