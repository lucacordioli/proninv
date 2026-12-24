"""The **Notes** box -- the third skill the 16-09 meeting asked for.

A note is the smallest action: something worth keeping, written down in
the user's own words with what memory adds. No recipient, no time, so
nothing to get wrong but the content -- which is why it is a good place
for memory uplift to show (the paper's title, the numbers from the slide).
"""

from __future__ import annotations

from typing import Optional, Type

from pydantic import BaseModel, Field

from .base import CapabilityMeta


class Note(BaseModel):
    """The Note component's props."""

    title: str = Field(description="A short title, a few words.")
    body: str = Field(description="The note itself, in the user's own voice; the facts from memory spelled out.")
    folder: Optional[str] = Field(default=None, description="The Notes folder to file it in, only when the user names one (a course, a project); else empty.")


class NotesSkill:
    name = "notes"
    component = "Note"
    description = "Write a note to keep: something said or shown that the user wants to write down, look up later or remember."
    meta = CapabilityMeta(
        noun="a note",
        reader_gloss="a note to themselves",
        list_order=30,
        verbs=("note", "write down", "jot", "keep this", "remember that"),
        verb_order=40,
        # "write a note that the myo armband uses EMG" was heard as a question
        # (2026-09-28 live suite).
        cues=("make a note", "take a note", "note down",
              "write a note", "write down", "jot down", "note that", "save a note", "add a note"),
        placeholders={"title": "(untitled)", "body": "(empty note)"},
        prose_fields=("body",),
        # A plan note is written at "medium" whatever the default (rule 18, 2026-10-19).
        draft_effort="medium",
        line_fields=("title",),
        confirm_label="Save to Notes",
        # A note is private and local: an authorization policy may approve it
        # after a veto window (architecture v2, SCENARIOS-v2.md Z1). Nothing
        # changes unless such a policy is registered.
        authority="policy",
        content_keys=("title", "body"),
    )

    def __init__(self, writer=None) -> None:
        self._writer = writer

    @property
    def schema(self) -> Type[BaseModel]:
        return Note

    def execute(self, content: BaseModel) -> str:
        assert isinstance(content, Note)
        if self._writer is None:
            raise NotImplementedError("No notes backend is configured.")
        return self._writer(content)
