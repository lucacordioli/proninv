from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from memory_api.requests import IngestRequest, ScreenTurnRequest, SpeechTurnRequest, to_record

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_parses_a_screen_turn_ingest_request_from_raw_json() -> None:
    raw = {
        "kind": "ingest",
        "event_id": str(uuid4()),
        "turn": {
            "modality": "screen",
            "device_name": "MacBook Pro",
            "start_time": T0.isoformat(),
            "end_time": T0.isoformat(),
            "frame_ref": 101,
            "text": "Terminal: running cargo check",
            "app_name": "Terminal",
            "window_name": "zsh",
            "text_source": "accessibility",
        },
    }

    request = IngestRequest.model_validate(raw)

    assert isinstance(request.turn, ScreenTurnRequest)
    assert request.turn.app_name == "Terminal"


def test_parses_a_speech_turn_ingest_request_from_raw_json() -> None:
    raw = {
        "kind": "ingest",
        "event_id": str(uuid4()),
        "turn": {
            "modality": "speech",
            "device_name": "MacBook Pro",
            "start_time": T0.isoformat(),
            "end_time": T0.isoformat(),
            "speaker_id": 7,
            "speaker_label": "SPEAKER_00",
            "transcript": "let's ship it",
        },
    }

    request = IngestRequest.model_validate(raw)

    assert isinstance(request.turn, SpeechTurnRequest)
    assert request.turn.transcript == "let's ship it"


def test_to_record_from_a_bare_screen_turn_has_no_speaker() -> None:
    request = IngestRequest(
        event_id=uuid4(),
        turn=ScreenTurnRequest(
            device_name="MacBook Pro",
            start_time=T0,
            end_time=T0,
            text="hello",
            app_name="Terminal",
            window_name="zsh",
        ),
    )

    record = to_record(request)

    assert record.speaker is None
    assert record.text == "hello"


def test_to_record_from_speech_turn_shows_the_speaker_label() -> None:
    request = IngestRequest(
        event_id=uuid4(),
        turn=SpeechTurnRequest(
            device_name="MacBook Pro",
            start_time=T0,
            end_time=T0,
            speaker_id=7,
            speaker_label="SPEAKER_00",
            transcript="let's ship it",
        ),
    )

    record = to_record(request)

    assert record.who() == "SPEAKER_00"
    assert record.text == "let's ship it"


def test_to_record_falls_back_to_speaker_id_without_label() -> None:
    request = IngestRequest(
        event_id=uuid4(),
        turn=SpeechTurnRequest(
            device_name="MacBook Pro",
            start_time=T0,
            end_time=T0,
            speaker_id=7,
            transcript="hi",
        ),
    )

    record = to_record(request)

    assert record.who() == "7"


# -- to_record: nothing the wire carries is dropped ---------------------------

def _full_speech_request(**overrides) -> IngestRequest:
    raw = {
        "kind": "ingest",
        "event_id": "7d5c9b0e-1e8e-4a1e-9f2b-3a9d1c2b4e5f",
        "turn": {
            "modality": "speech",
            "device_name": "MacBook Pro Microphone",
            "device_type": "input",
            "start_time": T0.isoformat(),
            "end_time": T0.isoformat(),
            "frame_ref": 101,
            "speaker_id": 7,
            "speaker_label": "SPEAKER_00",
            "speaker_name": "Alice",
            "speaker_source": "embedding-match",
            "speaker_provisional": True,
            "transcript": "let's ship it",
            "diarization_confidence": 0.83,
            "provider": "deepgram",
            "model": "nova-3",
            "engine": "Deepgram",
            "meeting_id": 12,
            "a_field_we_do_not_know_yet": {"x": 1},
            **overrides,
        },
    }
    return IngestRequest.model_validate(raw)


def test_to_record_keeps_every_speech_field_structured() -> None:
    record = to_record(_full_speech_request())

    assert record.modality == "speech" and record.text == "let's ship it"
    assert record.source.system == "screenpipe"
    assert (record.source.device_name, record.source.device_type) == ("MacBook Pro Microphone", "input")
    assert (record.source.provider, record.source.model, record.source.engine) == ("deepgram", "nova-3", "Deepgram")
    assert record.context.frame_ref == 101 and record.context.meeting_id == "12"
    speaker = record.speaker
    assert (speaker.id, speaker.label, speaker.name) == ("7", "SPEAKER_00", "Alice")
    assert (speaker.confidence, speaker.source, speaker.provisional) == (0.83, "embedding-match", True)
    assert record.detail.is_input_device is True
    assert record.extra == {"a_field_we_do_not_know_yet": {"x": 1}}   # unknown wire fields survive
    assert record.who() == "Alice"                                    # the name wins over the label


def test_to_record_is_the_same_record_for_the_same_event() -> None:
    # Identity is by event id: a re-delivered event must not become a second record.
    assert to_record(_full_speech_request()).record_id == to_record(_full_speech_request()).record_id


def test_to_record_from_screen_turn_keeps_app_window_and_url() -> None:
    request = IngestRequest(
        event_id=uuid4(),
        turn=ScreenTurnRequest(
            device_name="MacBook Pro", start_time=T0, end_time=T0, frame_ref=5,
            text="Deploy: Friday", app_name="Slack", window_name="#general",
            text_source="accessibility", browser_url="https://slack.com/x", focused=True,
        ),
    )
    record = to_record(request)
    assert record.modality == "screen" and record.speaker is None
    assert (record.context.app_name, record.context.window_name) == ("Slack", "#general")
    assert record.context.browser_url == "https://slack.com/x" and record.context.frame_ref == 5
    assert record.detail.text_source == "accessibility" and record.detail.focused is True
    assert record.who() == "Slack › #general"


def test_a_turn_without_a_meeting_belongs_to_its_day() -> None:
    """Live capture names no meeting; the day is the session, so a page
    and a card can cite when something was said."""
    speech = to_record(IngestRequest(event_id=uuid4(), turn=SpeechTurnRequest(
        device_name="replay:lecture.mp4", start_time=datetime(2026, 2, 26, 8, 16, tzinfo=timezone.utc),
        end_time=datetime(2026, 2, 26, 8, 17, tzinfo=timezone.utc), transcript="bandwidth is bits per second")))
    screen = to_record(IngestRequest(event_id=uuid4(), turn=ScreenTurnRequest(
        device_name="replay:lecture.mp4", start_time=datetime(2026, 2, 26, 8, 16, tzinfo=timezone.utc),
        end_time=datetime(2026, 2, 26, 8, 16, 10, tzinfo=timezone.utc), text="Input", app_name="Replay", window_name="lecture")))

    assert speech.context.meeting_id == "2026-02-26"
    assert screen.context.meeting_id == "2026-02-26"


def test_a_screenpipe_meeting_id_wins_over_the_day() -> None:
    record = to_record(IngestRequest(event_id=uuid4(), turn=SpeechTurnRequest(
        device_name="MacBook Pro", start_time=T0, end_time=T0, transcript="hi", meeting_id=42)))
    assert record.context.meeting_id == "42"
