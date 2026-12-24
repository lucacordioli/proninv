"""Turn data model.

A `Turn` is the capture layer's normalized, per-device output unit: one
speech segment or one screen-text update, always carrying speaker (when
known), time, and a frame reference — matching the "speaker * time *
frame ref" label on the Turn assembler box in
docs/architecture/capture-architecture.svg.

Fields are deliberately shaped after screenpipe's own `OCRResult` /
`AudioResult` HTTP response types (see capture/screenpipe/crates/
screenpipe-db/src/types.rs) rather than reinvented, since screenpipe's
/search endpoint is the only data source this service touches. Every
field `AudioResult` exposes about the speaker is carried, not just the
id and label: screenpipe keeps the provider's label, the durable
speaker id, the human name, the confidence and whether the assignment
is still provisional as separate, independently-null things, and the
memory's `Record` (services/memory/memory/models.py) keeps them the
same way. Dropping any of them here is where "who said it" used to be
lost for good.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Modality(str, Enum):
    SPEECH = "speech"
    SCREEN = "screen"


class SpeechTurn(BaseModel):
    """One diarized speech segment from screenpipe's audio pipeline."""

    modality: Modality = Modality.SPEECH
    device_name: str
    device_type: Optional[str] = None      # input | output
    start_time: datetime
    end_time: datetime
    frame_ref: Optional[int] = None

    speaker_id: Optional[int] = None
    speaker_label: Optional[str] = None
    speaker_name: Optional[str] = None
    speaker_source: Optional[str] = None   # embedding-match | provider | human
    speaker_provisional: bool = False
    transcript: str
    diarization_confidence: Optional[float] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    engine: Optional[str] = None           # transcription_engine
    meeting_id: Optional[int] = None       # screenpipe's own meeting row, when it detected one


class ScreenTurn(BaseModel):
    """One screen-text update (accessibility tree, OCR fallback) tied to a frame."""

    modality: Modality = Modality.SCREEN
    device_name: str
    start_time: datetime
    end_time: datetime
    frame_ref: Optional[int] = Field(default=None)

    text: str
    app_name: str
    window_name: str
    text_source: Optional[str] = None
    browser_url: Optional[str] = None
    focused: Optional[bool] = None


Turn = SpeechTurn | ScreenTurn


def turn_sort_key(turn: Turn) -> datetime:
    return turn.start_time
