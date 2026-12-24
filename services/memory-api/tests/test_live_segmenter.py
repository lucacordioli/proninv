from __future__ import annotations

from datetime import datetime, timedelta, timezone

from memory.models import Episode, Record
from memory.segmenter.event_boundary import EventBoundarySegmenter
from memory_api.live_segmenter import LiveSegmenter

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _row(offset_seconds: float, speaker: str, text: str) -> Record:
    start = T0 + timedelta(seconds=offset_seconds)
    return Record.speech(text, start, start + timedelta(seconds=1), speaker=speaker)


def test_a_single_row_stays_pending_nothing_closed() -> None:
    closed: list[Episode] = []
    live = LiveSegmenter(EventBoundarySegmenter(pause_threshold_seconds=30), closed.append)

    live.add_record(_row(0, "alice", "hello"))

    assert closed == []
    assert live.pending_row_count == 1


def test_a_pause_boundary_closes_the_earlier_episode_keeps_latest_pending() -> None:
    closed: list[Episode] = []
    live = LiveSegmenter(EventBoundarySegmenter(pause_threshold_seconds=30), closed.append)

    live.add_record(_row(0, "alice", "morning standup done"))
    live.add_record(_row(600, "alice", "back after lunch"))  # 600s gap > 30s threshold

    assert len(closed) == 1
    assert closed[0].text == "[0] alice: morning standup done"
    assert live.pending_row_count == 1  # "back after lunch" still open


def test_multiple_boundaries_close_multiple_episodes_over_several_calls() -> None:
    closed: list[Episode] = []
    live = LiveSegmenter(EventBoundarySegmenter(pause_threshold_seconds=30), closed.append)

    live.add_record(_row(0, "alice", "first episode"))
    live.add_record(_row(600, "alice", "second episode"))
    live.add_record(_row(1200, "alice", "third episode still open"))

    assert [e.text for e in closed] == ["[0] alice: first episode", "[0] alice: second episode"]
    assert live.pending_row_count == 1


def test_force_flush_all_closes_even_the_pending_episode() -> None:
    closed: list[Episode] = []
    live = LiveSegmenter(EventBoundarySegmenter(pause_threshold_seconds=30), closed.append)

    live.add_record(_row(0, "alice", "only episode"))
    assert closed == []  # nothing closed yet, still pending

    live.force_flush_all()

    assert [e.text for e in closed] == ["[0] alice: only episode"]
    assert live.pending_row_count == 0


def test_flush_if_stale_does_nothing_before_the_timeout() -> None:
    clock = FakeClock()
    closed: list[Episode] = []
    live = LiveSegmenter(
        EventBoundarySegmenter(pause_threshold_seconds=30),
        closed.append,
        stale_after_seconds=60,
        clock=clock,
    )

    live.add_record(_row(0, "alice", "still recent"))
    clock.advance(30)
    live.flush_if_stale()

    assert closed == []
    assert live.pending_row_count == 1


def test_flush_if_stale_closes_the_pending_episode_after_the_timeout() -> None:
    clock = FakeClock()
    closed: list[Episode] = []
    live = LiveSegmenter(
        EventBoundarySegmenter(pause_threshold_seconds=30),
        closed.append,
        stale_after_seconds=60,
        clock=clock,
    )

    live.add_record(_row(0, "alice", "goes stale"))
    clock.advance(61)
    live.flush_if_stale()

    assert [e.text for e in closed] == ["[0] alice: goes stale"]
    assert live.pending_row_count == 0


def test_flush_if_stale_is_a_no_op_on_an_empty_buffer() -> None:
    clock = FakeClock()
    closed: list[Episode] = []
    live = LiveSegmenter(EventBoundarySegmenter(), closed.append, clock=clock)

    live.flush_if_stale()  # nothing added yet

    assert closed == []


def test_rows_sharing_an_identical_start_time_across_different_episodes_are_not_double_processed() -> None:
    """Regression test for the bug an earlier timestamp-comparison-based
    reconstruction had: two rows tied at the exact same start_time, but
    separated by a topic-shift boundary (so their episodes differ), must
    not cause the earlier, already-closed episode's row to be retained
    and reprocessed once a later row arrives. A pre-fix implementation
    would have distilled row1's episode twice here.
    """
    closed: list[Episode] = []
    live = LiveSegmenter(EventBoundarySegmenter(pause_threshold_seconds=30), closed.append)

    tied_start = T0
    row1 = Record.speech(
        "we need to finalize the deploy pipeline configuration before the release window opens",
        tied_start, tied_start, speaker="alice",
    )
    row2 = Record.speech(
        "anyway have you decided where the team should go for lunch this afternoon",
        tied_start,  # exact tie with row1 — e.g. two capture devices, same moment
        tied_start + timedelta(seconds=1), speaker="bob",
    )
    row3 = Record.speech(
        "a much later remark, long after a real pause, to force episode two closed too",
        tied_start + timedelta(seconds=1000), tied_start + timedelta(seconds=1000), speaker="bob",
    )

    live.add_record(row1)
    live.add_record(row2)  # topic shift closes episode 1 (row1 alone)
    live.add_record(row3)  # pause closes episode 2 (row2 alone)

    assert [episode.text for episode in closed] == [f"[0] alice: {row1.text}", f"[0] bob: {row2.text}"]
