"""The Store writer box (store_writer.py): one closed episode is persisted,
its claims are extracted and each is written through the store."""

from __future__ import annotations

from datetime import datetime, timezone

from memory.config import cache_salt
from memory.distill import PassthroughRoleBinder, StubClaimExtractor
from memory.episode_store import InMemoryEpisodeStore
from memory.models import Record
from memory.segmenter import get_segmenter
from memory.store import InMemoryStore
from memory.store_writer import distill_episode

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _distill(rows, store, episode_store) -> None:
    for episode in get_segmenter("event_boundary").segment(rows):
        distill_episode(episode, StubClaimExtractor(), PassthroughRoleBinder(), store, episode_store)


def test_a_long_pause_produces_two_episodes_and_two_claims() -> None:
    rows = [
        Record.speech("morning sync done", T0, T0, speaker="alice"),
        Record.speech("back after lunch", T0.replace(hour=13), T0.replace(hour=13), speaker="bob"),
    ]
    store = InMemoryStore()

    _distill(rows, store, InMemoryEpisodeStore())

    all_claims = store.search("")
    assert len(all_claims) == 2
    assert {c.text for c in all_claims} == {"[0] alice: morning sync done", "[0] bob: back after lunch"}


def test_a_claim_episode_id_traces_back_to_the_full_episode_text() -> None:
    rows = [
        Record.speech("let's ship the turn assembler this week", T0, T0, speaker="alice"),
    ]
    store = InMemoryStore()
    episode_store = InMemoryEpisodeStore()

    _distill(rows, store, episode_store)

    claim = store.search("")[0]
    episode = episode_store.get(claim.episode_id)

    assert episode is not None
    assert episode.text == "[0] alice: let's ship the turn assembler this week"


def test_cache_salt_changes_every_model_call_cache_key(monkeypatch) -> None:
    from memory.distill.llm_claim_extractor import LLMClaimExtractor
    from memory.wiki.fold import Folder
    monkeypatch.delenv("MEMORY_LLM_CACHE_SALT", raising=False)
    assert cache_salt() == ""
    keys0 = (Folder(model="m")._cache_key("s", "u", "X"), LLMClaimExtractor(model="m")._cache_key("t"))
    monkeypatch.setenv("MEMORY_LLM_CACHE_SALT", "2")
    keys2 = (Folder(model="m")._cache_key("s", "u", "X"), LLMClaimExtractor(model="m")._cache_key("t"))
    assert keys0[0] != keys2[0] and keys0[1] != keys2[1]
