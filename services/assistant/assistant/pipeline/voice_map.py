"""The **Voice map** box (study mode, phase 2 of the October 2026 study;
architecture.md section 12, "the study"; not drawn on the recall or action
diagram).

The study runs on the experimenter's laptop and the participant takes part
over a Zoom call, remote-controlling it (2026-10-14). So the roles of the two
audio streams are the other way round from everyday use:

  - the **microphone** is the experimenter: never the person, never a cue,
    never evidence -- its rows are dropped;
  - **system audio** during the scripted call (a held span) is the call:
    others speaking, labelled as heard;
  - **system audio** outside every held span is the participant's own voice
    arriving through Zoom: treated as the person's microphone ("you:").

Applied where speech enters the assistant (the capture client's transcript,
the raw store), so every rule downstream that knows "the person is the
`input` device" keeps working unchanged. Off unless
`ASSISTANT_STUDY_VOICE=remote`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Iterable, Optional

from .raw_rows import parse_ts

Span = tuple[datetime, Optional[datetime]]   # a held span: start, end (None while still held)


def in_held_span(at: datetime, spans: Iterable[Span]) -> bool:
    """Whether a moment falls inside a held span (the call playing)."""
    for start, end in spans:
        if at >= start and (end is None or at <= end):
            return True
    return False


def role(device_type: Optional[str], at: Optional[datetime], spans: Iterable[Span]) -> Optional[str]:
    """The device a row counts as in remote mode: "input" (the participant),
    "output" (the call), or None (dropped: the experimenter's microphone).
    A row of no known device or time keeps what it had."""
    device = (device_type or "").lower()
    if device == "input":
        return None
    if device != "output" or at is None:
        return device_type
    return "output" if in_held_span(at, spans) else "input"


class VoiceMap:
    """The remote-participant rule over the held spans the hold route records.
    `spans()` returns them live, so a row is judged against the call as it is
    known when the row is read."""

    def __init__(self, spans: Callable[[], list[Span]]) -> None:
        self.spans = spans

    def turns(self, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Transcript turns ({start_time, device_type, ...}): the experimenter's
        dropped, the participant's marked as the person's own."""
        spans = list(self.spans())
        out = []
        for t in turns:
            r = role(t.get("device_type"), parse_ts(t.get("start_time")), spans)
            if r is None:
                continue
            out.append(t if r == t.get("device_type") else {**t, "device_type": r, "speaker_label": None})
        return out

    def claims(self, claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Raw-store claims: speech from the microphone dropped, the
        participant's speech marked as the person's own ("you"), the call's
        left as others'. Screen claims pass through."""
        spans = list(self.spans())
        out = []
        for c in claims:
            if c.get("kind") != "speech":
                out.append(c)
                continue
            r = role(c.get("device_type"), parse_ts(c.get("timestamp")), spans)
            if r is None:
                continue
            if r == "input" and c.get("device_type") != "input":
                c = {**c, "device_type": "input", "speaker": "you", "subject": "you"}
            out.append(c)
        return out
