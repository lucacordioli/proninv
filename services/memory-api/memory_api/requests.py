"""Independent request models for the Memory API's Ingest/Situation-update
endpoints (architecture.md section 7).

Deliberately NOT importing window_buffer.events.IngestEvent/SituationUpdate:
that would cross the capture-side/server-side boundary the whole design
keeps separate (same principle as libs/text-similarity: the memory's
`Record` is kept independent of turn_assembler's Turn on purpose). These
models mirror
the same JSON shape ingest-forwarder actually POSTs, so the two sides
agree on the wire format without sharing Python types.

Every field the turn carries lands on the `Record` (`to_record`); a field
these models do not know yet is kept too, under `Record.extra`, instead
of being dropped at the boundary -- screenpipe adds columns faster than
we model them, and "who said it, how sure, on which device" was lost at
exactly this point once already.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from memory.models import (
    Record,
    RecordContext,
    RecordQuality,
    RecordSource,
    ScreenDetail,
    SpeakerRef,
    SpeechDetail,
    record_identity,
)

_SYSTEM = "screenpipe"


class ScreenTurnRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    modality: Literal["screen"] = "screen"
    device_name: str
    start_time: datetime
    end_time: datetime
    frame_ref: Optional[int] = None
    text: str
    app_name: str
    window_name: str
    text_source: Optional[str] = None
    browser_url: Optional[str] = None
    focused: Optional[bool] = None


class SpeechTurnRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    modality: Literal["speech"] = "speech"
    device_name: str
    device_type: Optional[str] = None
    start_time: datetime
    end_time: datetime
    frame_ref: Optional[int] = None
    speaker_id: Optional[int] = None
    speaker_label: Optional[str] = None
    speaker_name: Optional[str] = None
    speaker_source: Optional[str] = None
    speaker_provisional: bool = False
    transcript: str
    diarization_confidence: Optional[float] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    engine: Optional[str] = None
    meeting_id: Optional[int] = None


TurnRequest = Union[ScreenTurnRequest, SpeechTurnRequest]


class IngestRequest(BaseModel):
    kind: Literal["ingest"] = "ingest"
    event_id: UUID
    turn: TurnRequest


class SituationRequest(BaseModel):
    kind: Literal["situation_update"] = "situation_update"
    event_id: UUID
    as_of: datetime
    app_name: Optional[str] = None
    window_name: Optional[str] = None
    active_speaker_ids: list[int] = []
    recent_transcript: str = ""


def _session_id(turn: TurnRequest) -> str:
    """The capture session a turn belongs to. Screenpipe names a meeting
    when its detector saw one; otherwise the day is the session -- a
    replayed lecture, a study afternoon -- so a wiki page can cite
    "2026-02-26" and a card can say which day something was said,
    instead of the ingest timestamp (seen on the course memory,
    2026-09-12: every citation read "2026-09-12T10:58Z", the day the
    wiki was built, not the day of the lecture)."""
    meeting_id = getattr(turn, "meeting_id", None)
    if meeting_id is not None:
        return str(meeting_id)
    return turn.start_time.strftime("%Y-%m-%d")


def to_record(request: IngestRequest) -> Record:
    """The turn as a `Record`. The record id is derived from the ingest
    event id, so a re-delivered event is the same record, not a second
    one."""
    turn = request.turn
    external = str(request.event_id)
    extra = dict(turn.model_extra or {})
    if isinstance(turn, SpeechTurnRequest):
        return Record(
            record_id=record_identity(_SYSTEM, external),
            modality="speech",
            text=turn.transcript,
            start_time=turn.start_time,
            end_time=turn.end_time,
            source=RecordSource(
                system=_SYSTEM,
                engine=turn.engine,
                provider=turn.provider,
                model=turn.model,
                device_name=turn.device_name,
                device_type=turn.device_type,
                external_id=external,
            ),
            quality=RecordQuality(provisional=turn.speaker_provisional),
            context=RecordContext(
                meeting_id=_session_id(turn),
                frame_ref=turn.frame_ref,
            ),
            detail=SpeechDetail(
                speaker=SpeakerRef(
                    id=str(turn.speaker_id) if turn.speaker_id is not None else None,
                    label=turn.speaker_label,
                    name=turn.speaker_name,
                    confidence=turn.diarization_confidence,
                    source=turn.speaker_source,
                    provisional=turn.speaker_provisional,
                ),
                is_input_device=(turn.device_type == "input") if turn.device_type else None,
            ),
            extra=extra,
        )
    return Record(
        record_id=record_identity(_SYSTEM, external),
        modality="screen",
        text=turn.text,
        start_time=turn.start_time,
        end_time=turn.end_time,
        source=RecordSource(
            system=_SYSTEM,
            engine=turn.text_source,
            device_name=turn.device_name,
            external_id=external,
        ),
        context=RecordContext(
            meeting_id=_session_id(turn),
            app_name=turn.app_name,
            window_name=turn.window_name,
            browser_url=turn.browser_url,
            frame_ref=turn.frame_ref,
        ),
        detail=ScreenDetail(text_source=turn.text_source, focused=turn.focused),
        extra=extra,
    )
