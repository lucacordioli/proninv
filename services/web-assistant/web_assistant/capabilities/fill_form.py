"""The **Fill a form** capability (scenario W-C2 of
services/web-assistant/web_validation/SCENARIOS.md): an *assistance capability* of
the architectural model (the architectural model figure of the paper, extension point
"assistance capabilities"), where ProNInv has the *Mail · Calendar · Messaging*
boxes (architecture.md section 9).

A draft is the form's page and one value per field. The values come from the
person's profile and from pages they visited; a value nothing supports is left
blank and marked (`ground`). After approval the host script in the page fills
the fields and submits the form (`web_assistant/host/content.js`), and reports
what happened; nothing is submitted before.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

from typing import Any, Type

from pydantic import BaseModel, Field

from assistant.extension_api import CapabilityMeta


class FieldValue(BaseModel):
    """One field of the form and what goes in it."""

    name: str = Field(description="The field's name in the form ('email').")
    value: str = Field(default="", description="What to type in it, exactly as the profile or a visited page holds it; empty when neither does.")


class FormFill(BaseModel):
    """The FormFill component's props."""

    title: str = Field(description="What the form is, a few words ('Booking: Lisbon').")
    page: str = Field(description="The path of the page the form is on ('/book/lisbon').")
    fields: list[FieldValue] = Field(default_factory=list, description="One entry per field of the form, in the form's order.")


class FillFormSkill:
    name = "fill_form"
    component = "FormFill"
    description = "Fill in the form on the page from the person's profile and the pages they visited, to be reviewed before it is submitted."
    meta = CapabilityMeta(
        noun="a filled form",
        reader_gloss="filling in the form on the page",
        proactive_gloss="the form on the page, filled in",
        verbs=("fill in", "fill out", "fill the form"),
        cues=("fill in", "fill out"),
        fill_fields="A filled form: title, page, and one value per field.",
        fill_every="A filled form: the form's title, the path of its page, and for every field of the form the value the profile or a visited page holds for it; empty when neither does.",
        placeholders={"title": "(form)"},
        when_empty={"fields": "one entry for each field of the form on the page"},
        line_fields=("title",),
        confirm_label="Fill and submit",
        head_fields=("title", "fields"),
        labels={"fields.name": "Field", "fields.value": "Value"},
        content_keys=("fields",),
    )

    @property
    def schema(self) -> Type[BaseModel]:
        return FormFill

    def ground(self, content: BaseModel, evidence: list[dict[str, Any]]) -> tuple[BaseModel, list[str], list[str]]:
        """The draft with every value no evidence holds emptied: (the draft,
        the fields left blank, the ids of the evidence the values rest on).
        The form's own region is always cited: a form that changed is not the
        form that was reviewed."""
        assert isinstance(content, FormFill)
        cited: list[str] = [e["id"] for e in evidence if e["id"] == f"{content.page}#form"]
        blanks: list[str] = []
        fields: list[FieldValue] = []
        for field in content.fields:
            source = next((e["id"] for e in evidence if field.value.strip() and field.value.strip().lower() in str(e["text"]).lower()), None)
            if source is None:
                fields.append(FieldValue(name=field.name, value=""))
                blanks.append(field.name)
            else:
                fields.append(field)
                cited += [source] if source not in cited else []
        return content.model_copy(update={"fields": fields}), blanks, cited

    def execute(self, content: BaseModel) -> str:
        raise NotImplementedError("A form is filled in the page, by the host script, after approval.")


def register(api) -> None:
    api.register_capability(FillFormSkill())
