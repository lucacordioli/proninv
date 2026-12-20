from __future__ import annotations

import pytest

from memory.config import MemoryConfig
from memory.datasource import StubDataSource, get_datasource
from memory.segmenter import EventBoundarySegmenter, get_segmenter
from memory.store import InMemoryStore, get_store


def test_get_datasource_known_name_returns_stub() -> None:
    assert isinstance(get_datasource("stub"), StubDataSource)


def test_get_datasource_unknown_name_raises_with_available_options() -> None:
    with pytest.raises(ValueError, match="stub"):
        get_datasource("nope")


def test_get_segmenter_known_name_returns_event_boundary() -> None:
    assert isinstance(get_segmenter("event_boundary"), EventBoundarySegmenter)


def test_get_segmenter_unknown_name_raises_with_available_options() -> None:
    with pytest.raises(ValueError, match="event_boundary"):
        get_segmenter("nope")


def test_get_store_known_name_returns_in_memory() -> None:
    assert isinstance(get_store("in_memory", MemoryConfig()), InMemoryStore)


def test_get_store_unknown_name_raises_with_available_options() -> None:
    with pytest.raises(ValueError, match="in_memory"):
        get_store("nope", MemoryConfig())


def test_wiki_has_its_own_subject_threshold(tmp_path, monkeypatch) -> None:
    """freeze-knobs exports screenpipe's tuned MEMORY_SUBJECT_SIMILARITY_THRESHOLD;
    the wiki must keep routing with its own value or every page it wrote
    before the tune stops matching."""
    from memory.config import MemoryConfig
    from memory.store.registry import get_store
    monkeypatch.setenv("MEMORY_SUBJECT_SIMILARITY_THRESHOLD", "0.7")
    monkeypatch.setenv("MEMORY_WIKI_SUBJECT_SIMILARITY_THRESHOLD", "0.6")
    monkeypatch.setenv("MEMORY_DATA_DIR", str(tmp_path))
    config = MemoryConfig.from_env()
    assert config.subject_similarity_threshold == 0.7 and config.wiki_subject_similarity_threshold == 0.6
    assert get_store("screenpipe", config).subject_similarity_threshold == 0.7
    assert get_store("karpathy_llm_wiki", config).subject_similarity_threshold == 0.6
    assert config.per_store().wiki_subject_similarity_threshold == 0.6
