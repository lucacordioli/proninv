"""The Record: one envelope for every modality, the speaker kept as a
structured thing, and an episode that renders its records instead of
flattening them. This is the layer where "who said it" used to be lost.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from memory.models import (
    Episode,
    Record,
    RecordContext,
    ScreenDetail,
    SpeakerRef,
    SpeechDetail,
    record_identity,
    render_records,
)

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _speech(text: str, label: str | None = None, name: str | None = None, turn: int | None = None,
            meeting: str | None = None, offset: int = 0) -> Record:
    return Record(
        modality="speech",
        text=text,
        start_time=T0 + timedelta(seconds=offset),
        end_time=T0 + timedelta(seconds=offset + 1),
        context=RecordContext(meeting_id=meeting, turn_index=turn),
        detail=SpeechDetail(speaker=SpeakerRef(label=label, name=name)),
    )


def test_record_defaults_to_the_detail_of_its_modality() -> None:
    r = Record(modality="screen", text="Deploy button", start_time=T0, end_time=T0)
    assert isinstance(r.detail, ScreenDetail)
    assert r.speaker is None


def test_modality_and_detail_must_agree() -> None:
    with pytest.raises(ValueError):
        Record(modality="screen", text="x", start_time=T0, end_time=T0, detail=SpeechDetail())


def test_record_identity_is_deterministic_per_source_row() -> None:
    assert record_identity("qmsum", "Bed002:12") == record_identity("qmsum", "Bed002:12")
    assert record_identity("qmsum", "Bed002:12") != record_identity("ami", "Bed002:12")


def test_speech_constructor_keeps_speaker_and_provenance() -> None:
    r = Record.speech("hello", T0, T0, speaker="Professor C", system="qmsum",
                      meeting_id="Bed002", turn_index=3, frame_ref=7)
    assert r.speaker is not None and r.speaker.label == "Professor C"
    assert r.context.meeting_id == "Bed002" and r.context.turn_index == 3 and r.context.frame_ref == 7
    assert r.record_id == record_identity("qmsum", "Bed002:3")   # same row -> same record
    assert r.who() == "Professor C"


def test_speech_without_a_named_turn_gets_a_random_id() -> None:
    assert Record.speech("x", T0, T0).record_id != Record.speech("x", T0, T0).record_id


def test_json_round_trip_keeps_every_field_including_extra() -> None:
    r = _speech("hi", label="SPEAKER_01", name="Alice")
    r.detail.speaker.confidence = 0.83
    r.extra = {"future_field": {"nested": True}}
    back = Record.model_validate_json(r.model_dump_json())
    assert back == r
    assert back.speaker.confidence == 0.83
    assert back.extra["future_field"]["nested"] is True


def test_render_prefixes_the_speaker_or_app_and_indexes_every_line() -> None:
    screen = Record(modality="screen", text="Deploy: Friday", start_time=T0, end_time=T0,
                    context=RecordContext(app_name="Slack", window_name="#general"))
    text = render_records([_speech("let's ship", name="Alice"), _speech("agreed", label="B"), screen,
                           _speech("noise")])
    assert text == "[0] Alice: let's ship\n[1] B: agreed\n[2] Slack › #general: Deploy: Friday\n[3] noise"


def test_episode_from_records_derives_speakers_span_and_text() -> None:
    records = [_speech("a", label="A", turn=4, meeting="m1"), _speech("b", label="B", turn=6, meeting="m1", offset=5)]
    episode = Episode.from_records(records)
    assert episode.text == "[0] A: a\n[1] B: b"
    assert episode.speakers == ["A", "B"]
    assert (episode.meeting_id, episode.turn_start, episode.turn_end) == ("m1", 4, 6)
    assert episode.start_time == T0 and episode.end_time == T0 + timedelta(seconds=6)
    assert episode.record_at(1) is records[1] and episode.record_at(2) is None


def test_episode_provenance_is_none_when_records_disagree_on_meeting() -> None:
    episode = Episode.from_records([_speech("a", turn=1, meeting="m1"), _speech("b", turn=2, meeting="m2")])
    assert (episode.meeting_id, episode.turn_start, episode.turn_end) == (None, None, None)


def test_old_episode_json_without_records_still_loads() -> None:
    raw = ('{"id": "3c0a3b2e-6d6c-4b6e-9d2c-9a1f1e8b7c11", "text": "flat text", "speakers": ["alice"], '
           '"start_time": "2026-08-22T10:00:00Z", "end_time": "2026-08-22T10:00:00Z"}')
    episode = Episode.model_validate_json(raw)
    assert episode.records == [] and episode.text == "flat text"
