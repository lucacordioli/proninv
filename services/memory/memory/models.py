"""Shared data model for the memory pipeline, following the DISTIL/STORE
naming in docs/architecture/memory-architecture.svg: a Transcript is cut
into Episodes (immutable text), each Episode yields one or more Claims
(the actual retrievable, superseding-aware unit).

## The Record

Everything a memory ever indexes has, by the time it reaches this
pipeline, already been turned into **text with a time and a provenance**
-- speech by a transcriber, a screen by OCR or the accessibility tree, a
dataset turn by its annotators. So one envelope, `Record`, carries the
common part (text, times, where it came from, how sure the producer was,
what was on screen), and one small typed `detail` block carries what is
genuinely modality-specific: the **speaker** for speech, the app/element
for screen. This is screenpipe's `SearchResult` union, materialised as a
stored row instead of assembled at read time -- we have to, because the
segmenter interleaves speech and screen turns into one episode.

An `Episode` is a list of records plus a *derived* `text` (`render()`):
one line per record, `[i] who: text`. The index `[i]` is what the claim
extractor cites back, so a claim knows which records support it and who
said them. Before records existed the episode was only that flattened
string, and the speaker -- present on every row -- was dropped at exactly
that join. `extra` on a record keeps whatever the producer sent that no
field models, so the next capture-layer field is never silently lost.

`Record.speech(...)` is the short constructor for the common case -- one
spoken turn with a speaker label and dataset provenance -- and derives a
deterministic `record_id` when the source names the turn.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional, Sequence, Union
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from pydantic import BaseModel, Field, model_validator

Modality = Literal["speech", "screen", "input", "document"]


# -- the record ---------------------------------------------------------


class SpeakerRef(BaseModel):
    """Who spoke, as three independently nullable things -- the way
    screenpipe keeps them (`provider_speaker_label`, `speakers.id`,
    `speakers.name`) rather than one collapsed string. `confidence` is
    the *attribution's* confidence (diarization), not the text's."""

    id: Optional[str] = None          # durable identity: screenpipe speakers.id, AMI global name
    label: Optional[str] = None       # provider label as given: "SPEAKER_01", "Professor C", "A"
    name: Optional[str] = None        # a human name, when known
    role: Optional[str] = None        # AMI project role (PM/ME/UI/ID), written by a RoleBinder
    confidence: Optional[float] = None
    source: Optional[str] = None      # embedding-match | provider | human | dataset
    provisional: bool = False         # the capture layer may still reassign this speaker

    def display(self) -> Optional[str]:
        return self.name or self.label or self.id


class RecordSource(BaseModel):
    """Where the record came from -- modality-agnostic provenance."""

    system: str = "transcript"        # screenpipe | qmsum | ami | meetingbank | transcript
    engine: Optional[str] = None      # whisper | deepgram | apple-ocr | ax-tree
    provider: Optional[str] = None
    model: Optional[str] = None
    device_name: Optional[str] = None
    device_type: Optional[str] = None
    machine_id: Optional[str] = None
    external_id: Optional[str] = None  # the producer's own id; makes record_id deterministic
    trigger: Optional[str] = None      # why the record exists: vad | app_switch | ...


class RecordQuality(BaseModel):
    confidence: Optional[float] = None  # of the TEXT (ASR/OCR), not of the speaker
    provisional: bool = False
    redacted: bool = False


class RecordContext(BaseModel):
    """The situation around the record. `meeting_id`/`turn_index` are the
    dataset provenance the provenance judge scores against; the rest is
    what was on screen for a live capture."""

    meeting_id: Optional[str] = None
    turn_index: Optional[int] = None
    app_name: Optional[str] = None
    window_name: Optional[str] = None
    browser_url: Optional[str] = None
    frame_ref: Optional[int] = None


class SpeechDetail(BaseModel):
    modality: Literal["speech"] = "speech"
    speaker: SpeakerRef = Field(default_factory=SpeakerRef)
    is_input_device: Optional[bool] = None
    overlap: Optional[bool] = None


class ScreenDetail(BaseModel):
    modality: Literal["screen"] = "screen"
    text_source: Optional[str] = None  # ocr | accessibility | hybrid
    focused: Optional[bool] = None
    element_role: Optional[str] = None
    bbox: Optional[list[float]] = None  # normalized [left, top, width, height]


class InputDetail(BaseModel):
    modality: Literal["input"] = "input"
    event_type: Optional[str] = None
    element_name: Optional[str] = None
    element_value: Optional[str] = None


class DocumentDetail(BaseModel):
    modality: Literal["document"] = "document"
    title: Optional[str] = None


Detail = Union[SpeechDetail, ScreenDetail, InputDetail, DocumentDetail]
_DETAIL_FOR: dict[str, type[BaseModel]] = {
    "speech": SpeechDetail, "screen": ScreenDetail, "input": InputDetail, "document": DocumentDetail,
}


def record_identity(system: str, external_id: str) -> UUID:
    """A deterministic record id: the same source row ingested twice is
    the same record, so a re-ingest reuses it instead of duplicating."""
    return uuid5(NAMESPACE_URL, f"record:{system}:{external_id}")


class Record(BaseModel):
    """One captured unit of text with everything known about it."""

    record_id: UUID = Field(default_factory=uuid4)
    modality: Modality = "speech"
    text: str
    start_time: datetime
    end_time: datetime
    captured_at: Optional[datetime] = None
    source: RecordSource = Field(default_factory=RecordSource)
    quality: RecordQuality = Field(default_factory=RecordQuality)
    context: RecordContext = Field(default_factory=RecordContext)
    detail: Detail = Field(default_factory=SpeechDetail, discriminator="modality")
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _default_detail(cls, data: Any) -> Any:
        # A record built with only `modality=` gets the matching empty detail.
        if isinstance(data, dict) and "detail" not in data and data.get("modality") in _DETAIL_FOR:
            data = {**data, "detail": {"modality": data["modality"]}}
        return data

    @model_validator(mode="after")
    def _modality_matches_detail(self) -> "Record":
        if self.detail.modality != self.modality:
            raise ValueError(f"record modality {self.modality!r} does not match detail {self.detail.modality!r}")
        return self

    @property
    def speaker(self) -> Optional[SpeakerRef]:
        return self.detail.speaker if isinstance(self.detail, SpeechDetail) else None

    def who(self) -> Optional[str]:
        """The label rendered before the colon: the speaker for speech,
        the app (and window) for a screen record, nothing otherwise."""
        if isinstance(self.detail, SpeechDetail):
            return self.detail.speaker.display()
        if isinstance(self.detail, ScreenDetail):
            app, window = self.context.app_name, self.context.window_name
            if app and window and window != app:
                return f"{app} › {window}"
            return app or window
        return None

    # -- the common constructor ------------------------------------------

    @classmethod
    def speech(
        cls,
        text: str,
        start_time: datetime,
        end_time: datetime,
        speaker: Optional[str] = None,
        *,
        system: str = "transcript",
        meeting_id: Optional[str] = None,
        turn_index: Optional[int] = None,
        frame_ref: Optional[int] = None,
        speaker_id: Optional[str] = None,
    ) -> "Record":
        """One spoken turn. The id is deterministic when the source names
        the turn (`meeting_id` + `turn_index`), random otherwise."""
        external = f"{meeting_id}:{turn_index}" if meeting_id is not None and turn_index is not None else None
        return cls(
            record_id=record_identity(system, external) if external else uuid4(),
            modality="speech",
            text=text,
            start_time=start_time,
            end_time=end_time,
            source=RecordSource(system=system, external_id=external),
            context=RecordContext(meeting_id=meeting_id, turn_index=turn_index, frame_ref=frame_ref),
            detail=SpeechDetail(
                speaker=SpeakerRef(id=speaker_id, label=speaker, source="dataset" if speaker else None),
            ),
        )


def render_records(records: Sequence[Record]) -> str:
    """The episode text the model reads: one line per record, indexed so a
    claim can cite the lines it rests on, prefixed with who said it (or
    which app showed it) when that is known."""
    lines = []
    for index, record in enumerate(records):
        who = record.who()
        lines.append(f"[{index}] {who}: {record.text}" if who else f"[{index}] {record.text}")
    return "\n".join(lines)


# -- episode ------------------------------------------------------------


class Episode(BaseModel):
    """Immutable text — "Episode record" in memory-architecture.svg.

    `records` are the truth; `text` is their rendering (`render_records`),
    stored so the chunker and the model-call cache key have a stable
    string. `speakers`, `frame_refs`, `meeting_id`, `turn_start`,
    `turn_end` are derived from the records when built through
    `from_records()`; an episode constructed directly (tests, old JSON)
    keeps whatever it was given and an empty `records` list.

    `meeting_id`/`turn_start`/`turn_end` are provenance-only: the source
    meeting and inclusive turn-index range this episode's records span,
    when every record agrees on a single meeting_id. `None` otherwise.
    """

    id: UUID = Field(default_factory=uuid4)
    text: str
    speakers: list[str] = []
    start_time: datetime
    end_time: datetime
    frame_refs: list[int] = []
    meeting_id: Optional[str] = None
    turn_start: Optional[int] = None
    turn_end: Optional[int] = None
    records: list[Record] = []

    @classmethod
    def from_records(cls, records: Sequence[Record]) -> "Episode":
        if not records:
            raise ValueError("an episode needs at least one record")
        speakers: list[str] = []
        for r in records:
            who = r.speaker.display() if r.speaker else None
            if who and who not in speakers:
                speakers.append(who)
        meeting_id, turn_start, turn_end = _turn_provenance(records)
        return cls(
            text=render_records(records),
            speakers=speakers,
            start_time=min(r.start_time for r in records),
            end_time=max(r.end_time for r in records),
            frame_refs=[r.context.frame_ref for r in records if r.context.frame_ref is not None],
            meeting_id=meeting_id,
            turn_start=turn_start,
            turn_end=turn_end,
            records=list(records),
        )

    def record_at(self, index: int) -> Optional[Record]:
        return self.records[index] if 0 <= index < len(self.records) else None


def _turn_provenance(records: Sequence[Record]) -> tuple[Optional[str], Optional[int], Optional[int]]:
    """Every record must agree on one non-None meeting_id for the episode
    to belong to a meeting (or a capture session: memory-api names the
    day when screenpipe names no meeting). The turn range needs every
    record to carry a turn_index -- a dataset row does, a live turn does
    not -- and is all-None otherwise rather than a misleading partial
    range; the meeting_id stands on its own, so a page written from a
    live session can still cite the day it was said."""
    meeting_ids = {r.context.meeting_id for r in records}
    if len(meeting_ids) != 1 or None in meeting_ids:
        return None, None, None
    meeting_id = next(iter(meeting_ids))
    turns = [r.context.turn_index for r in records]
    if any(t is None for t in turns):
        return meeting_id, None, None
    (meeting_id,) = meeting_ids
    return meeting_id, min(turns), max(turns)  # type: ignore[type-var]


# -- claim --------------------------------------------------------------


ClaimType = Literal["decision", "commitment", "task", "preference", "context"]


class Claim(BaseModel):
    """The retrievable, superseding-aware unit — one Episode can yield
    several. `status`/`supersedes` implement the diagram's Conflict
    resolver output (role first, then recency). `type` matches
    architecture.md section 5's "the type distinguishes decisions,
    commitments, tasks, preferences, and general context".

    `record_ids` are the records (transcript lines) the extractor cited
    for this claim; `speaker`, `frame_ref`, `turn_start`/`turn_end` are
    derived from them when present, and fall back to the parent
    episode's values otherwise -- so an extractor that cites nothing
    still yields the episode-level provenance the harness always had.
    """

    id: UUID = Field(default_factory=uuid4)
    episode_id: UUID
    text: str
    subject: Optional[str] = None
    speaker: Optional[str] = None
    role: Optional[str] = None
    type: ClaimType = "context"
    timestamp: datetime
    frame_ref: Optional[int] = None
    status: Literal["active", "superseded"] = "active"
    supersedes: Optional[UUID] = None
    meeting_id: Optional[str] = None
    turn_start: Optional[int] = None
    turn_end: Optional[int] = None
    record_ids: list[UUID] = []
