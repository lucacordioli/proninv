"""An episode from live capture cites its session even without turn indices."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from memory.models import Episode, Record, RecordContext, RecordSource, SpeakerRef, SpeechDetail

T0 = datetime(2026, 2, 26, 8, 16, tzinfo=timezone.utc)


def live(offset: float, text: str, meeting_id: str = "2026-02-26") -> Record:
    return Record(modality="speech", text=text, start_time=T0 + timedelta(seconds=offset), end_time=T0 + timedelta(seconds=offset + 5),
                  source=RecordSource(system="screenpipe"), context=RecordContext(meeting_id=meeting_id),
                  detail=SpeechDetail(speaker=SpeakerRef(name="Mirna Sartori")))


def test_a_live_episode_keeps_the_session_without_turns() -> None:
    episode = Episode.from_records([live(0, "a"), live(60, "b")])
    assert episode.meeting_id == "2026-02-26"
    assert episode.turn_start is None and episode.turn_end is None


def test_records_from_two_sessions_have_no_meeting() -> None:
    episode = Episode.from_records([live(0, "a"), live(60, "b", meeting_id="2026-03-03")])
    assert episode.meeting_id is None
