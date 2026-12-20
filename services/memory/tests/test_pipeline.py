from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memory.config import MemoryConfig
from memory.datasource.stub import StubDataSource
from memory.distill import StubClaimExtractor
from memory.episode_store import InMemoryEpisodeStore
from memory.models import Record
from memory.pipeline import run_pipeline
from memory.store import InMemoryStore

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_default_pipeline_wires_stub_dataset_through_to_in_memory_store() -> None:
    store = run_pipeline(MemoryConfig(), episode_store=InMemoryEpisodeStore())

    results = store.search("turn assembler")
    assert len(results) == 1
    assert "turn assembler" in results[0].text


def test_pipeline_respects_env_var_axis_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_DATASET", "stub")
    monkeypatch.setenv("MEMORY_SEGMENTER", "event_boundary")
    monkeypatch.setenv("MEMORY_STORE", "in_memory")

    store = run_pipeline(episode_store=InMemoryEpisodeStore())  # no explicit config -> reads env vars

    assert isinstance(store, InMemoryStore)
    assert len(store.search("")) > 0


def test_unknown_env_axis_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_STORE", "not-a-real-store")

    with pytest.raises(ValueError, match="not-a-real-store"):
        run_pipeline()


def test_a_long_pause_produces_two_episodes_and_two_claims() -> None:
    rows = [
        Record.speech("morning sync done", T0, T0, speaker="alice"),
        Record.speech("back after lunch", T0.replace(hour=13), T0.replace(hour=13), speaker="bob"),
    ]
    store = InMemoryStore()

    run_pipeline(
        datasource=StubDataSource(rows=rows),
        store=store,
        claim_extractor=StubClaimExtractor(),
        episode_store=InMemoryEpisodeStore(),
    )

    all_claims = store.search("")
    assert len(all_claims) == 2
    assert {c.text for c in all_claims} == {"[0] alice: morning sync done", "[0] bob: back after lunch"}


def test_a_claim_episode_id_traces_back_to_the_full_episode_text() -> None:
    rows = [
        Record.speech("let's ship the turn assembler this week", T0, T0, speaker="alice"),
    ]
    store = InMemoryStore()
    episode_store = InMemoryEpisodeStore()

    run_pipeline(
        datasource=StubDataSource(rows=rows),
        store=store,
        claim_extractor=StubClaimExtractor(),
        episode_store=episode_store,
    )

    claim = store.search("")[0]
    episode = episode_store.get(claim.episode_id)

    assert episode is not None
    assert episode.text == "[0] alice: let's ship the turn assembler this week"
