from __future__ import annotations

from datetime import datetime, timedelta, timezone

from memory.models import Record
from memory.segmenter.event_boundary import EventBoundarySegmenter

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _row(
    offset_seconds: float,
    duration: float,
    speaker: str,
    text: str,
    frame_ref: int | None = None,
    meeting_id: str | None = None,
    turn_index: int | None = None,
) -> Record:
    start = T0 + timedelta(seconds=offset_seconds)
    return Record.speech(
        text, start, start + timedelta(seconds=duration), speaker=speaker,
        frame_ref=frame_ref, meeting_id=meeting_id, turn_index=turn_index,
    )


def test_empty_input_returns_no_episodes() -> None:
    assert EventBoundarySegmenter().segment([]) == []


def test_single_row_is_one_episode() -> None:
    rows = [_row(0, 2, "alice", "hello")]
    episodes = EventBoundarySegmenter().segment(rows)

    assert len(episodes) == 1
    assert episodes[0].text == "[0] alice: hello"
    assert episodes[0].speakers == ["alice"]


def test_no_pause_keeps_rows_in_one_episode_despite_speaker_changes() -> None:
    """Normal back-and-forth dialogue must not be shattered into one-row
    episodes just because the speaker alternates every turn.
    """
    rows = [
        _row(0, 2, "alice", "let's ship it"),
        _row(3, 2, "bob", "agreed"),
        _row(6, 2, "alice", "i'll open the pr"),
    ]
    episodes = EventBoundarySegmenter(pause_threshold_seconds=30).segment(rows)

    assert len(episodes) == 1
    assert episodes[0].text == "[0] alice: let's ship it\n[1] bob: agreed\n[2] alice: i'll open the pr"
    assert episodes[0].speakers == ["alice", "bob"]


def test_long_pause_creates_a_new_episode() -> None:
    rows = [
        _row(0, 2, "alice", "morning standup done"),
        _row(600, 2, "alice", "back after lunch"),  # 598s gap > 30s threshold
    ]
    episodes = EventBoundarySegmenter(pause_threshold_seconds=30).segment(rows)

    assert len(episodes) == 2
    assert episodes[0].text == "[0] alice: morning standup done"
    assert episodes[1].text == "[0] alice: back after lunch"


def test_frame_refs_are_collected_onto_the_episode() -> None:
    row = _row(0, 2, "alice", "screen share", frame_ref=42)
    episodes = EventBoundarySegmenter().segment([row])

    assert episodes[0].frame_refs == [42]


def test_turn_range_is_aggregated_when_rows_share_one_meeting_id() -> None:
    rows = [
        _row(0, 2, "alice", "hello", meeting_id="m1", turn_index=3),
        _row(2, 2, "bob", "hi", meeting_id="m1", turn_index=4),
        _row(4, 2, "alice", "bye", meeting_id="m1", turn_index=5),
    ]
    episodes = EventBoundarySegmenter().segment(rows)

    assert len(episodes) == 1
    assert episodes[0].meeting_id == "m1"
    assert episodes[0].turn_start == 3
    assert episodes[0].turn_end == 5


def test_turn_range_is_none_when_rows_lack_provenance_data() -> None:
    rows = [_row(0, 2, "alice", "hello"), _row(2, 2, "bob", "hi")]
    episodes = EventBoundarySegmenter().segment(rows)

    assert episodes[0].meeting_id is None
    assert episodes[0].turn_start is None
    assert episodes[0].turn_end is None


def test_turn_range_is_none_when_rows_span_more_than_one_meeting() -> None:
    """Defensive case: no real segmenter should mix meetings within one
    episode (QMSum's synthetic inter-meeting gap dwarfs any pause
    threshold), but build_episode() must not silently attribute a claim
    to the wrong meeting if that assumption is ever violated.
    """
    rows = [
        _row(0, 2, "alice", "hello", meeting_id="m1", turn_index=0),
        _row(2, 2, "bob", "hi", meeting_id="m2", turn_index=0),
    ]
    episodes = EventBoundarySegmenter().segment(rows)

    assert episodes[0].meeting_id is None
    assert episodes[0].turn_start is None
    assert episodes[0].turn_end is None


def test_topic_shift_cuts_a_new_episode_despite_no_pause() -> None:
    """Long enough accumulated text, no pause, but the subject clearly
    changes — the topic trigger should fire even though the time trigger
    never would (all gaps are a few seconds).
    """
    rows = [
        _row(
            0,
            2,
            "alice",
            "we need to finalize the deploy pipeline configuration before the release window opens",
        ),
        _row(
            3,
            2,
            "bob",
            "yes the deploy pipeline configuration also needs the database migration script tested",
        ),
        _row(
            6,
            2,
            "alice",
            "anyway have you decided where the team should go for lunch this afternoon",
        ),
    ]
    episodes = EventBoundarySegmenter(pause_threshold_seconds=30).segment(rows)

    assert len(episodes) == 2
    assert "deploy" in episodes[0].text
    assert "lunch" in episodes[1].text


def test_topic_shift_does_not_fire_below_the_minimum_word_count() -> None:
    """Short utterances ("agreed", single-word replies) never accumulate
    enough text to trigger the topic check at all — pause is the only
    active trigger for ordinary short back-and-forth (see
    test_no_pause_keeps_rows_in_one_episode_despite_speaker_changes).
    """
    rows = [
        _row(0, 2, "alice", "let's ship it"),
        _row(3, 2, "bob", "agreed"),
        _row(6, 2, "alice", "i'll open the pr"),
    ]
    episodes = EventBoundarySegmenter(pause_threshold_seconds=30).segment(rows)

    assert len(episodes) == 1


def test_segment_with_row_counts_matches_segment_and_reports_exact_counts() -> None:
    rows = [
        _row(0, 2, "alice", "morning standup done"),
        _row(600, 2, "alice", "back after lunch"),  # new episode (pause)
        _row(602, 2, "bob", "sounds good"),  # merges into that same episode
    ]
    segmenter = EventBoundarySegmenter(pause_threshold_seconds=30)

    with_counts = segmenter.segment_with_row_counts(rows)
    plain = segmenter.segment(rows)

    # Episode.id is a fresh random uuid per build_episode() call, so
    # compare the meaningful fields rather than full object equality.
    assert [episode.text for episode, _ in with_counts] == [episode.text for episode in plain]
    assert [count for _, count in with_counts] == [1, 2]
    assert sum(count for _, count in with_counts) == len(rows)
