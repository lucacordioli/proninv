from __future__ import annotations

from datetime import datetime, timedelta, timezone

from turn_assembler.models import ScreenTurn, SpeechTurn
from window_buffer.window_buffer import TurnWindow

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _screen(offset_seconds: float, app_name: str, window_name: str = "w") -> ScreenTurn:
    ts = T0 + timedelta(seconds=offset_seconds)
    return ScreenTurn(
        device_name="MacBook Pro",
        start_time=ts,
        end_time=ts,
        frame_ref=None,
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
        frame_ref=None,
        speaker_id=speaker_id,
        speaker_label=f"SPEAKER_{speaker_id}" if speaker_id is not None else None,
        transcript=transcript,
    )


def test_evicts_turns_older_than_window() -> None:
    window = TurnWindow(window_seconds=100)
    window.add(_screen(0, "Terminal"), now=T0)
    window.add(_screen(50, "Terminal"), now=T0 + timedelta(seconds=50))
    window.add(_screen(150, "Terminal"), now=T0 + timedelta(seconds=150))

    # cutoff = 150 - 100 = 50: the t=0 turn is strictly older than 50, evicted.
    remaining = window.current_turns()
    assert len(remaining) == 2
    assert remaining[0].start_time == T0 + timedelta(seconds=50)
    assert remaining[1].start_time == T0 + timedelta(seconds=150)


def test_current_app_window_uses_most_recent_screen_turn() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_screen(0, "Terminal", "zsh"))
    window.add(_speech(10, 7, "hello"))  # more recent overall, but not a screen turn
    window.add(_screen(5, "Slack", "thesis"))

    # most recent *screen* turn by insertion order is Slack (added last)
    app_name, window_name = window.current_app_window()
    assert (app_name, window_name) == ("Slack", "thesis")


def test_current_speaker_ids_ignores_none() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_speech(0, 7, "hi"))
    window.add(_speech(1, None, "background noise transcript"))
    window.add(_speech(2, 9, "hello again"))

    assert window.current_speaker_ids() == {7, 9}


def test_recent_transcript_joins_and_truncates() -> None:
    window = TurnWindow(window_seconds=180)
    window.add(_speech(0, 7, "first"))
    window.add(_speech(1, 7, "second"))

    assert window.recent_transcript() == "first second"
    assert window.recent_transcript(max_chars=6) == "second"
