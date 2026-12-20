from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memory.episode_store import FileEpisodeStore, InMemoryEpisodeStore
from memory.models import Episode

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _episode(text: str = "we agreed to move the deploy to friday") -> Episode:
    return Episode(text=text, speakers=["alice", "bob"], start_time=T0, end_time=T0)


@pytest.fixture(params=["in_memory", "file"])
def episode_store(request, tmp_path):
    if request.param == "in_memory":
        return InMemoryEpisodeStore()
    return FileEpisodeStore(directory=str(tmp_path / "episodes"))


def test_get_on_missing_episode_id_returns_none(episode_store) -> None:
    assert episode_store.get(_episode().id) is None


def test_put_then_get_round_trips(episode_store) -> None:
    episode = _episode()
    episode_store.put(episode)

    fetched = episode_store.get(episode.id)
    assert fetched is not None
    assert fetched.id == episode.id
    assert fetched.text == episode.text
    assert fetched.speakers == episode.speakers
    assert fetched.start_time == episode.start_time


def test_put_overwrites_existing_episode(episode_store) -> None:
    episode = _episode("first version")
    episode_store.put(episode)

    episode.text = "second version"
    episode_store.put(episode)

    assert episode_store.get(episode.id).text == "second version"


def test_file_episode_store_persists_one_json_file_per_episode(tmp_path) -> None:
    directory = tmp_path / "episodes"
    store = FileEpisodeStore(directory=str(directory))
    episode = _episode()

    store.put(episode)

    path = directory / f"{episode.id}.json"
    assert path.exists()
    assert episode.text in path.read_text()


def test_between_returns_the_episodes_that_overlap_a_span_oldest_first(episode_store) -> None:
    """"What did I do yesterday" (2026-09-28): the day's episodes, and an
    episode that runs over midnight counts for both days."""
    from datetime import timedelta
    day = datetime(2026, 9, 27, tzinfo=timezone.utc)
    late = Episode(text="late", start_time=day + timedelta(hours=23, minutes=50), end_time=day + timedelta(days=1, minutes=10))
    morning = Episode(text="morning", start_time=day + timedelta(hours=9), end_time=day + timedelta(hours=9, minutes=30))
    before = Episode(text="before", start_time=day - timedelta(hours=2), end_time=day - timedelta(hours=1))
    for e in (late, morning, before):
        episode_store.put(e)

    got = episode_store.between(day, day + timedelta(days=1) - timedelta(seconds=1))

    assert [e.text for e in got] == ["morning", "late"]
    assert [e.text for e in episode_store.between(day + timedelta(days=1), day + timedelta(days=2))] == ["late"]
