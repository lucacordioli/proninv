"""The **Checklist** capability (scenario C1 of the architectural validation,
services/assistant/validation/SCENARIOS.md): a fifth skill beside the *Mail ·
Calendar · Messaging* boxes of the action diagram (architecture.md section 9),
added from outside the package through `assistant/extension_api.py`.

A checklist is a title and the things to do under it, each with a done flag.
Its schema nests a model (`items` is a list of `ChecklistItem`); everything a
shared stage needs to know about it is the `CapabilityMeta` below, and the
app's card shows and edits the nested list from the description the registry
serves (`GET /capabilities`). On the Mac an approved checklist is saved by the
host skill `apps/proninv/src/skills/reminders.rs`: one reminder per item.

Switched on with `ASSISTANT_EXTENSIONS=extensions.checklist`.
"""

from __future__ import annotations

from typing import Type

from pydantic import BaseModel, Field

from assistant.extension_api import CapabilityMeta


class ChecklistItem(BaseModel):
    """One line of the list."""

    text: str = Field(description="One thing to do, a short imperative phrase ('Tag the build').")
    done: bool = Field(default=False, description="True only when the request or the conversation says it is already done.")


class Checklist(BaseModel):
    """The Checklist component's props."""

    title: str = Field(description="What the list is for, a few words ('Release').")
    items: list[ChecklistItem] = Field(default_factory=list, description=(
        "One item per thing to do the request or the conversation names, in the order said. "
        "Nothing the person did not say or memory does not hold."
    ))


class ChecklistSkill:
    name = "checklist"
    component = "Checklist"
    description = "Make a checklist: a titled list of things to do, each one ticked off when done, to be reviewed before it is saved."
    meta = CapabilityMeta(
        noun="a checklist",
        reader_gloss="a list of things to do, a to-do list",
        proactive_gloss="a list of things to do",
        revise_hint=(", and so are words that add, drop, reword or tick off an item of a checklist "
                     "(\"the second one is done\" sets that item's `done`)"),
        verbs=("checklist", "check list", "to-do list", "todo list", "to do list"),
        cues=("checklist", "check list", "to-do list", "todo list", "to do list"),
        fill_fields="A checklist: title, and one item per thing to do.",
        fill_every=("A checklist: a title that says what the list is for, and one item for each thing to do the "
                    "request or the conversation names, in the order said, each a short phrase that starts with its "
                    "verb; `done` is true only for what was said to be done already."),
        placeholders={"title": "(untitled checklist)"},
        # A checklist with no item goes back to the model, told what an item is.
        when_empty={"items": "one item for each thing to do the request or the conversation names, in the order said"},
        line_fields=("title",),
        confirm_label="Save to Reminders",
        # The notification leads with the title and the items: a checklist has no prose to fold.
        head_fields=("title", "items"),
        labels={"items.text": "Item"},
        content_keys=("title",),
    )

    def __init__(self, writer=None) -> None:
        self._writer = writer

    @property
    def schema(self) -> Type[BaseModel]:
        return Checklist

    def execute(self, content: BaseModel) -> str:
        assert isinstance(content, Checklist)
        if self._writer is None:
            raise NotImplementedError("No checklist backend is configured.")
        return self._writer(content)


def register(api) -> None:
    api.register_capability(ChecklistSkill())
