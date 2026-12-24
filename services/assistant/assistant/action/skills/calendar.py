"""The **Calendar** box.

Registered so the Skill router has something real to route *between* --
with one skill the router is a no-op and its T1 call proves nothing.
`CalendarEvent` also has the tightest schema of the three, which makes it
the clearest demonstration that structured output constrains what the
model can invent.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional, Type

from pydantic import BaseModel, Field

from .base import CapabilityMeta


class CalendarEvent(BaseModel):
    """The CalendarEvent component's props: every field Calendar.app takes,
    each filled when the request or the claims support it, and every one
    editable before Confirm. Reminders are left to Calendar's own defaults."""

    title: str = Field(description="What it is, in 3 to 8 words, naming the topic and who it is with: 'User study plan with Mattias', 'Dentist appointment', 'Affective computing written exam'.")
    start: Optional[datetime] = Field(
        default=None,
        description="Start, ISO 8601 with the user's UTC offset. Resolve 'tomorrow', 'next Friday', 'before the next lecture' from the current time and the claims; empty only when nothing at all fixes the day.",
    )
    end: Optional[datetime] = Field(
        default=None,
        description="End, ISO 8601 with the same offset. When the request gives a duration or an end use it; otherwise leave empty and one hour after the start is assumed.",
    )
    all_day: bool = Field(default=False, description="True for a whole-day entry (a deadline, a day off) rather than a timed slot.")
    location: Optional[str] = Field(default=None, description="Where: a room, a building, a place, an address or 'Microsoft Teams' / 'Zoom' for a call -- whenever the request, the conversation or a claim names one (a lecturer saying where office hours are, a restaurant, 'her office'). Empty only when nothing says where.")
    attendees: list[str] = Field(default_factory=list, description="Email addresses of the people to invite. Only real addresses; a person named without an address belongs in notes.")
    notes: Optional[str] = Field(default=None, description="For the people attending: what the meeting is for and two to four short points to cover or bring, from the conversation and the claims (names, numbers, dates, the topic's details). Never what the user asked the assistant or how the event was made. Empty when nothing is known beyond the title.")
    url: Optional[str] = Field(default=None, description="A link that belongs to the event -- the call link (Teams, Zoom, Meet), the paper, the demo -- when the request, the conversation or a claim gives one.")
    calendar: Optional[str] = Field(default=None, description="The name of the calendar to file it in, only when the user names one; else empty.")


class CalendarSkill:
    name = "calendar"
    component = "CalendarEvent"
    description = "Create a calendar event, a meeting or a reminder (anything with a when), to be reviewed before it is added."
    # The two rule sentences keep the line breaks they had inside slot
    # filling's prompt: the prompt is a cache key, byte for byte.
    meta = CapabilityMeta(
        noun="an event",
        asked_as="a calendar event or invite, a reminder",
        reader_gloss="an event, an invite, a meeting, an appointment, a reminder at a time",
        proactive_gloss="an event, a meeting, a reminder at a time",
        list_order=20,
        # "remind me to ..." is an event; "remind me what ..." is a question the
        # model must read, so the bare "remind me" is deliberately not a verb.
        # "invite mirna and giulia to the reading group on wednesday at 5" is an
        # event, not an email (2026-09-29 mixed chains): hence before email.
        verbs=("remind me to", "reminder", "schedule", "book a", "put in my calendar", "calendar", "invite ",
               "invitation", "appointment", "meeting with", "set up a meeting"),
        verb_order=10,
        # "add that to my calendar" (2026-09-29): the calendar named as the place
        cues=("schedule", "book a", "set up a meeting", "put in my calendar",
              "add to my calendar", "calendar invite", "invite", "remind me to",
              "to my calendar", "in my calendar", "on my calendar", "to the calendar"),
        fill_fields="""An event: \
   title, start, end, location, attendees, notes (what it is for, a few points), url.""",
        fill_every="""An event: a title that says what it is about; a \
   start and an end (the day and time said or remembered; with no day said, the next \
   working day at 10:00, and the notes say it is a proposal; the length said, else one \
   hour); the location said or remembered, else "Online" for a meeting with someone \
   remote; every person named as an attendee, by address; notes with what it is for and \
   two or three points from the words and the claims.""",
        placeholders={"title": "(untitled event)"},
        prose_fields=("notes",),
        address_fields=("attendees",),
        # Every field filled (rule 16): an event without a start, place or notes goes back.
        when_empty={
            "start": "the day and time said or remembered, else propose the next working day "
                     "at 10:00 and say in the notes it is a proposal",
            "location": "the place said or remembered, else \"Online\" for a meeting with someone remote",
            "notes": "what the event is for, and two or three points from the words and the claims",
        },
        line_fields=("title", "start", "attendees", "location"),
        confirm_label="Add to Calendar",
        labels={"url": "Link"},
        when={"label": "When", "start": "start", "end": "end", "all_day": "all_day"},
        content_keys=("title",),
    )

    def __init__(self, creator=None) -> None:
        self._creator = creator

    @property
    def schema(self) -> Type[BaseModel]:
        return CalendarEvent

    def execute(self, content: BaseModel) -> str:
        assert isinstance(content, CalendarEvent)
        if self._creator is None:
            raise NotImplementedError("No calendar backend is configured.")
        return self._creator(content)
