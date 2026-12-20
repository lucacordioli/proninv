from __future__ import annotations

from datetime import datetime, timedelta, timezone

from turn_assembler.models import ScreenTurn, SpeechTurn
from window_buffer.change_detector import (
    SituationState,
    build_situation_update,
    has_meaningful_change,
    snapshot,
)
from window_buffer.window_buffer import TurnWindow

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _screen(offset_seconds: float, app_name: str, window_name: str = "w") -> ScreenTurn:
    ts = T0 + timedelta(seconds=offset_seconds)
    return ScreenTurn(
        device_name="MacBook Pro",
        start_time=ts,
        end_time=ts,
        text="text",
        app_name=app_name,
        window_name=window_name,
        text_source="accessibility",
    )


def _speech(offset_seconds: float, speaker_id: int | None, transcript: str) -> SpeechTurn:
    ts = T0 + timedelta(seconds=offset_seconds)
    return SpeechTurn(
        device_name="MacBook Pro",
        start_time=ts,
        end_time=ts,
        speaker_id=speaker_id,
        speaker_label=f"SPEAKER_{speaker_id}" if speaker_id is not None else None,
        transcript=transcript,
    )


def test_no_change_when_app_and_speakers_unchanged() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_screen(0, "Terminal"))
    window.add(_speech(1, 7, "hi"))
    previous = snapshot(window)

    # A second speech turn from the same speaker, same app in focus.
    window.add(_speech(2, 7, "hi again"))

    assert has_meaningful_change(previous, window) is False


def test_change_when_app_changes() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_screen(0, "Terminal"))
    previous = snapshot(window)

    window.add(_screen(1, "Slack"))

    assert has_meaningful_change(previous, window) is True


def test_change_when_new_speaker_appears() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_speech(0, 7, "hi"))
    previous = snapshot(window)

    window.add(_speech(1, 9, "someone else"))

    assert has_meaningful_change(previous, window) is True


def test_change_when_topic_shifts_despite_same_app_and_speaker() -> None:
    """Same app, same single speaker throughout — only the subject being
    discussed changes. Uses a short window so the earlier chatter is
    evicted by the time of the second snapshot, isolating the topic
    signal instead of mixing old and new text together.
    """
    window = TurnWindow(window_seconds=60)
    window.add(_screen(0, "Terminal"))
    window.add(
        _speech(1, 7, "we need to finalize the deploy pipeline configuration before the release window opens")
    )
    previous = snapshot(window)

    window.add(_screen(120, "Terminal"))
    window.add(_speech(121, 7, "anyway have you decided where the team should go for lunch this afternoon"))

    assert has_meaningful_change(previous, window) is True


def test_no_change_when_transcript_is_too_short_for_topic_check() -> None:
    """Short exchanges never accumulate enough text to trigger the topic
    check at all (see test_no_change_when_app_and_speakers_unchanged,
    which relies on exactly this).
    """
    window = TurnWindow(window_seconds=180)
    window.add(_screen(0, "Terminal"))
    window.add(_speech(1, 7, "deploying now"))
    previous = snapshot(window)

    window.add(_speech(2, 7, "lunch break"))

    assert has_meaningful_change(previous, window) is False


def test_build_situation_update_reflects_window_contents() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_screen(0, "Terminal", "zsh"))
    window.add(_speech(1, 7, "first"))
    window.add(_speech(2, 9, "second"))

    update = build_situation_update(window, as_of=T0 + timedelta(seconds=3))

    assert update.app_name == "Terminal"
    assert update.window_name == "zsh"
    assert update.active_speaker_ids == [7, 9]
    assert update.recent_transcript == "first second"
    assert update.as_of == T0 + timedelta(seconds=3)
