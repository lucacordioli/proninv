"""The presentation contract (2026-11-15: step R3 of the architectural
validation; `presentation` in action/skills/base.py, `GET /capabilities`).

Before this step the app's card (apps/proninv/ui/card.js) kept its own
tables of every component: which fields lead the banner, what the button
says, each field's label and how it is edited. Two things are pinned here:

(a) the four built-in skills describe exactly what those tables held -- the
    references below are copied from card.js at the base commit;
(b) a fifth skill defined in this file, with a list of objects in its schema,
    registered through `ExtensionAPI`, is described with its items' own
    fields, with no code under `assistant/` naming it.

The app's own tests render from this description
(apps/proninv/tests/ui/capabilities.fixture.json, written by
scripts/export-capabilities.py from the same route).
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from conftest import FakeLLM, FakeMemory
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from assistant.app import create_app, default_registry
from assistant.extension_api import CapabilityMeta, ExtensionAPI

# --- the reference: the tables card.js held before the refactor ------------------

OLD_HEAD = {"EmailDraft": ["to", "subject"], "CalendarEvent": ["title", "start", "attendees", "location"], "Message": ["to"], "Note": ["title"]}
OLD_DOES = {"EmailDraft": "Open in Mail", "CalendarEvent": "Add to Calendar", "Message": "Open in Messages", "Note": "Save to Notes"}
OLD_LISTS = {"attendees", "to", "cc", "bcc"}
OLD_LONG = {"notes", "body", "text"}
OLD_TIMES = {"start", "end"}
OLD_LABELS = {"title": "Title", "start": "Start", "end": "End", "all_day": "All day", "location": "Location",
              "attendees": "Attendees", "notes": "Notes", "url": "Link", "calendar": "Calendar", "to": "To", "cc": "Cc",
              "bcc": "Bcc", "subject": "Subject", "body": "Body", "folder": "Folder", "text": "Text"}


def old_kind(key: str) -> str:
    """How card.js edited a field, by its key alone (`fieldInput`): a time, a
    comma-separated list, a text area; `all_day` by its value, a flag."""
    return ("bool" if key == "all_day" else "time" if key in OLD_TIMES else "list" if key in OLD_LISTS
            else "long" if key in OLD_LONG else "text")


def described(registry=None) -> dict:
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry)
    reply = TestClient(app).get("/capabilities")
    assert reply.status_code == 200
    return reply.json()


# --- (a) the four built-in skills --------------------------------------------------


def test_the_route_lists_the_built_in_capabilities_in_registry_order() -> None:
    body = described()
    assert [(c["name"], c["component"]) for c in body["capabilities"]] == [
        ("email", "EmailDraft"), ("calendar", "CalendarEvent"), ("messaging", "Message"), ("notes", "Note")]
    assert [c["name"] for c in body["capabilities"]] == list(default_registry().order())
    for capability in body["capabilities"]:
        assert set(capability) == {"name", "component", "description", "confirm", "head", "when", "fields"}
        assert capability["description"] == default_registry().get(capability["name"]).description


def test_the_built_in_hints_are_what_the_card_hard_coded() -> None:
    by_component = {c["component"]: c for c in described()["capabilities"]}
    assert {k: c["head"] for k, c in by_component.items()} == OLD_HEAD
    assert {k: c["confirm"] for k, c in by_component.items()} == OLD_DOES
    for component, capability in by_component.items():
        for field in capability["fields"]:
            assert set(field) == {"key", "label", "kind"}, (component, field)
            assert field["label"] == OLD_LABELS[field["key"]], (component, field)
            assert field["kind"] == old_kind(field["key"]), (component, field)
    # every field of the draft is described, in the schema's order (the order the card shows them)
    registry = default_registry()
    for capability in by_component.values():
        assert [f["key"] for f in capability["fields"]] == list(registry.get(capability["name"]).schema.model_fields)
    # every label the card knew is still said by some capability
    assert {f["key"] for c in by_component.values() for f in c["fields"]} == set(OLD_LABELS)


def test_only_the_event_reads_its_start_and_end_as_one_moment() -> None:
    by_component = {c["component"]: c for c in described()["capabilities"]}
    assert by_component["CalendarEvent"]["when"] == {"label": "When", "start": "start", "end": "end", "all_day": "all_day"}
    assert [c["when"] for k, c in by_component.items() if k != "CalendarEvent"] == [None, None, None]


def test_the_route_says_which_kinds_of_card_are_decided() -> None:
    assert described()["cards"] == {"recall_card": {"decides": False}, "action_proposal": {"decides": True}}


# --- (b) a fifth capability, with a nested list, from outside the package -----------


class Step(BaseModel):
    text: str = Field(description="What to do.")
    done: bool = False
    due: Optional[date] = None
    owners: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    title: str = Field(description="What the plan is for.")
    steps: list[Step] = Field(default_factory=list)
    why: Optional[str] = None
    contact: Optional[str] = None


class PlanSkill:
    name = "plan"
    component = "Plan"
    description = "Make a plan: a title and its steps."
    meta = CapabilityMeta(
        noun="a plan",
        verbs=("plan ",),
        prose_fields=("why",),
        line_fields=("title", "steps"),
        confirm_label="Save the plan",
        labels={"steps.text": "Step", "why": "Reason"},
        kinds={"contact": "email"},
    )

    @property
    def schema(self):
        return Plan

    def execute(self, content: BaseModel) -> str:
        raise NotImplementedError


def test_a_capability_registered_through_the_extension_api_is_described_with_its_nested_list() -> None:
    api = ExtensionAPI(default_registry())
    api.register_capability(PlanSkill())
    capabilities = described(api.registry)["capabilities"]
    assert [c["name"] for c in capabilities] == ["email", "calendar", "messaging", "notes", "plan"]
    assert capabilities[-1] == {
        "name": "plan", "component": "Plan", "description": "Make a plan: a title and its steps.",
        "confirm": "Save the plan",
        "head": ["title", "steps"],          # no head of its own: the fields that say which draft it is
        "when": None,
        "fields": [
            {"key": "title", "label": "Title", "kind": "text"},
            {"key": "steps", "label": "Steps", "kind": "items", "fields": [
                {"key": "text", "label": "Step", "kind": "text"},         # its label, by the dotted name
                {"key": "done", "label": "Done", "kind": "bool"},         # the kinds, from the item's schema
                {"key": "due", "label": "Due", "kind": "time"},
                {"key": "owners", "label": "Owners", "kind": "list"},
            ]},
            {"key": "why", "label": "Reason", "kind": "long"},            # a prose field is long text
            {"key": "contact", "label": "Contact", "kind": "email"},      # a kind the schema cannot say
        ],
    }
    # the built-in four are described as before
    assert capabilities[:4] == described()["capabilities"]


def test_a_capability_that_declares_nothing_is_still_described_from_its_schema() -> None:
    class Bare(PlanSkill):
        name, component = "bare", "Bare"
        meta = CapabilityMeta()

    api = ExtensionAPI(default_registry())
    api.register_capability(Bare())
    bare = described(api.registry)["capabilities"][-1]
    assert (bare["confirm"], bare["head"], bare["when"]) == ("", [], None)
    assert [(f["key"], f["label"], f["kind"]) for f in bare["fields"]] == [
        ("title", "Title", "text"), ("steps", "Steps", "items"), ("why", "Why", "text"), ("contact", "Contact", "text")]
