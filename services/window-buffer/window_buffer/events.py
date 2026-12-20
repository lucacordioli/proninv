"""The two client->server operations from architecture.md section 7.

Window buffer is the thing that turns a stream of individual Turns into
these two event types. It does not talk to the memory server itself: it
writes them to the local outbox (see sink.py), and services/ingest-forwarder
drains that outbox and pushes them to services/memory-api. That split is
the "push, not pull" rule — the capture side has exactly one network peer,
and only the forwarder holds it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field
from turn_assembler.models import Turn


class IngestEvent(BaseModel):
    """One converted text chunk, posted for every new turn (architecture.md
    section 7, "Ingest"). 1:1 with turns — never filtered.

    `event_id` is the client-generated identifier architecture.md section 7
    requires ("a retry after a dropped connection does not write the same
    chunk twice"). Assigned once, here, at creation time — not derived
    later from content, since a content/natural-key hash could wrongly
    conflate two genuinely distinct events that happen to look identical
    at the same timestamp.
    """

    kind: Literal["ingest"] = "ingest"
    event_id: UUID = Field(default_factory=uuid4)
    turn: Turn


class SituationUpdate(BaseModel):
    """The current situation, posted only on meaningful change (architecture.md
    section 7, "Situation update"): who is present, what is on screen, what
    is being discussed. Built from the window's current contents, not from
    a single turn.
    """

    kind: Literal["situation_update"] = "situation_update"
    event_id: UUID = Field(default_factory=uuid4)
    as_of: datetime
    app_name: Optional[str] = None
    window_name: Optional[str] = None
    active_speaker_ids: list[int] = []
    recent_transcript: str = ""


Event = IngestEvent | SituationUpdate
