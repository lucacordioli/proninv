from __future__ import annotations

from datetime import datetime, timedelta, timezone

from turn_assembler.models import ScreenTurn, SpeechTurn
from window_buffer.daemon import step
from window_buffer.change_detector import SituationState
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


def _speech(offset_seconds: float, speaker_id: int, transcript: str) -> SpeechTurn:
    ts = T0 + timedelta(seconds=offset_seconds)
    return SpeechTurn(
        device_name="MacBook Pro",
        start_time=ts,
        end_time=ts,
        speaker_id=speaker_id,
        speaker_label=f"SPEAKER_{speaker_id}",
        transcript=transcript,
    )


def test_first_call_emits_ingest_per_turn_and_one_situation_update() -> None:
    window = TurnWindow(window_seconds=180)
    situation_state = SituationState()
    new_turns = [_screen(0, "Terminal", "zsh"), _speech(1, 7, "hello")]

    ingest_events, situation_update, new_state = step(
        window, situation_state, new_turns, now=T0 + timedelta(seconds=1)
    )

    assert len(ingest_events) == 2
    assert [e.turn for e in ingest_events] == new_turns
    assert situation_update is not None
    assert situation_update.app_name == "Terminal"
    assert situation_update.active_speaker_ids == [7]
    assert new_state.app_name == "Terminal"
    assert new_state.speaker_ids == frozenset({7})


def test_second_call_with_no_change_emits_no_situation_update() -> None:
    window = TurnWindow(window_seconds=180)
    situation_state = SituationState()
    first_batch = [_screen(0, "Terminal", "zsh"), _speech(1, 7, "hello")]
    _, _, situation_state = step(window, situation_state, first_batch, now=T0 + timedelta(seconds=1))

    second_batch = [_speech(2, 7, "still here")]
    ingest_events, situation_update, situation_state = step(
        window, situation_state, second_batch, now=T0 + timedelta(seconds=2)
    )

    assert len(ingest_events) == 1
    assert situation_update is None


def test_new_speaker_after_first_call_triggers_another_situation_update() -> None:
    window = TurnWindow(window_seconds=180)
    situation_state = SituationState()
    first_batch = [_screen(0, "Terminal", "zsh"), _speech(1, 7, "hello")]
    _, _, situation_state = step(window, situation_state, first_batch, now=T0 + timedelta(seconds=1))

    second_batch = [_speech(2, 9, "someone new")]
    _, situation_update, situation_state = step(
        window, situation_state, second_batch, now=T0 + timedelta(seconds=2)
    )

    assert situation_update is not None
    assert situation_update.active_speaker_ids == [7, 9]
