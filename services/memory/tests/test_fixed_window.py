from __future__ import annotations

from datetime import datetime, timedelta, timezone

from memory.models import Record
from memory.segmenter.fixed_window import FixedWindowSegmenter

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _row(offset_seconds: float, speaker: str, text: str) -> Record:
    start = T0 + timedelta(seconds=offset_seconds)
    return Record.speech(text, start, start + timedelta(seconds=1), speaker=speaker)


def test_empty_input_returns_no_episodes() -> None:
    assert FixedWindowSegmenter().segment([]) == []


def test_cuts_purely_on_elapsed_time_ignoring_pauses_and_speaker_changes() -> None:
    rows = [_row(0, "alice", "a"), _row(30, "bob", "b"), _row(70, "alice", "c")]
    episodes = FixedWindowSegmenter(window_seconds=60).segment(rows)

    assert len(episodes) == 2
    assert episodes[0].text == "[0] alice: a\n[1] bob: b"
    assert episodes[1].text == "[0] alice: c"


def test_window_boundary_is_measured_from_the_start_of_the_current_window() -> None:
    rows = [
        _row(0, "alice", "a"),
        _row(59, "alice", "b"),  # still within [0, 60)
        _row(61, "alice", "c"),  # new window starts here
        _row(100, "alice", "d"),  # within [61, 121)
    ]
    episodes = FixedWindowSegmenter(window_seconds=60).segment(rows)

    assert [e.text for e in episodes] == ["[0] alice: a\n[1] alice: b", "[0] alice: c\n[1] alice: d"]
