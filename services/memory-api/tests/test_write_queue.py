"""The durable queue: what a restart finds is what was queued, in order."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from memory.models import Episode
from memory_api.write_queue import WriteQueue

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _episode(minutes: int, text: str = "x") -> Episode:
    start = T0 + timedelta(minutes=minutes)
    return Episode(text=text, start_time=start, end_time=start + timedelta(minutes=1))


def test_push_peek_ack_round_trip(tmp_path) -> None:
    q = WriteQueue(tmp_path / "queue")
    q.load()
    first, second = _episode(0, "first"), _episode(5, "second")

    q.push(first)
    q.push(second)

    assert len(q) == 2 and q.ids() == [str(first.id), str(second.id)]
    assert (tmp_path / "queue" / f"{first.id}.json").exists()
    assert q.peek().text == "first"
    q.ack(first.id)
    assert q.peek().text == "second" and len(q) == 1
    assert not (tmp_path / "queue" / f"{first.id}.json").exists()
    q.ack(second.id)
    assert q.peek() is None and len(q) == 0


def test_load_after_a_restart_restores_capture_order(tmp_path) -> None:
    q = WriteQueue(tmp_path / "queue")
    later, earlier = _episode(10, "later"), _episode(0, "earlier")
    q.push(later)          # arrival order is not capture order
    q.push(earlier)

    again = WriteQueue(tmp_path / "queue")
    assert again.load() == 2

    assert [e for e in again.ids()] == [str(earlier.id), str(later.id)]
    assert again.peek().text == "earlier"


def test_a_malformed_file_is_skipped_with_a_warning_and_kept(tmp_path, caplog) -> None:
    q = WriteQueue(tmp_path / "queue")
    q.push(_episode(0))
    bad = tmp_path / "queue" / "not-an-episode.json"
    bad.write_text("{this is not json")

    with caplog.at_level(logging.WARNING, logger="memory_api.write_queue"):
        assert WriteQueue(tmp_path / "queue").load() == 1

    assert "malformed" in caplog.text and "not-an-episode.json" in caplog.text
    assert bad.exists()   # never deleted by us: it may be salvageable by hand


def test_the_oldest_is_evicted_past_max_size_with_a_warning(tmp_path, caplog) -> None:
    q = WriteQueue(tmp_path / "queue", max_size=2)
    q.load()
    a, b, c = _episode(0, "a"), _episode(1, "b"), _episode(2, "c")

    q.push(a)
    q.push(b)
    with caplog.at_level(logging.WARNING, logger="memory_api.write_queue"):
        q.push(c)

    assert q.ids() == [str(b.id), str(c.id)]
    assert not (tmp_path / "queue" / f"{a.id}.json").exists()
    assert "full (2)" in caplog.text and str(a.id) in caplog.text


def test_overflow_sets_the_oldest_aside_instead_of_deleting_it(tmp_path) -> None:
    """2026-09-24: a replayed day overflowed the cap and the overflow path
    unlinked the oldest 224 episodes. The cap bounds what the writer will
    attempt, not what the app may keep."""
    q = WriteQueue(tmp_path, max_size=2)
    a, b, c = _episode(0), _episode(1), _episode(2)
    for e in (a, b, c):
        q.push(e)
    assert q.ids() == [str(b.id), str(c.id)], "the cap still holds"
    assert (tmp_path / "overflow" / f"{a.id}.json").exists(), "but the oldest file survives"
    assert not (tmp_path / f"{a.id}.json").exists()
    assert q.load() == 2, "and does not come back on its own"


def test_failure_counts_survive_a_restart_and_clear_on_ack(tmp_path) -> None:
    """The 3-strikes counter used to be a dict in the drain, so a restart
    reset it: one episode logged "(1/3)" twice across restarts (2026-09-24)."""
    q = WriteQueue(tmp_path / "queue")
    q.load()
    a, b = _episode(0, "a"), _episode(5, "b")
    q.push(a)
    q.push(b)

    assert q.note_failure(a.id) == 1 and q.note_failure(a.id) == 2
    assert (tmp_path / "queue" / "failures.json").exists()

    again = WriteQueue(tmp_path / "queue")
    again.load()
    assert again.failures(a.id) == 2 and again.failures(b.id) == 0, "the count is the file's, not the process's"

    again.ack(a.id)
    assert again.failures(a.id) == 0
    third = WriteQueue(tmp_path / "queue")
    third.load()
    assert third.failures(a.id) == 0, "an acked episode's count is gone from disk too"


def test_a_count_for_an_episode_no_longer_queued_is_dropped_on_load(tmp_path) -> None:
    q = WriteQueue(tmp_path / "queue")
    q.load()
    a = _episode(0)
    q.push(a)
    q.note_failure(a.id)
    (tmp_path / "queue" / f"{a.id}.json").unlink()   # moved out by hand

    again = WriteQueue(tmp_path / "queue")
    again.load()
    assert again.failures(a.id) == 0


def test_quarantine_forgets_the_count(tmp_path) -> None:
    q = WriteQueue(tmp_path / "queue")
    q.load()
    a = _episode(0)
    q.push(a)
    q.note_failure(a.id)
    q.quarantine(a.id)
    again = WriteQueue(tmp_path / "queue")
    again.load()
    assert again.failures(a.id) == 0
