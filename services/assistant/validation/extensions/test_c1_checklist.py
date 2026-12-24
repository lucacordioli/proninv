"""Scenario C1, Checklist, through the app's real HTTP routes
(validation/SCENARIOS.md; the extension is `extensions/checklist.py`).

The acceptance criterion in three parts, each shown end to end with a
scripted model and no network:

    a request produces a checklist proposal      POST /press
    items can be edited                           POST /confirm with edited_content
    approval saves exactly the approved items,   the execution record of /confirm,
    once                                          GET /outcomes

and the same functionality as the baseline's `tests/test_checklist.py`
(experiments/architectural-validation/baseline/C1.patch), so that the two
costs are comparable: routing by the reader, by the verb and by the cue word,
an empty list going back to the model, the off-topic check reading the
items, the marked blank, the study log's card text.

The app is built as the daemon builds it: the registry is the default one
and the extension is loaded because ASSISTANT_EXTENSIONS names it (set here,
so the file passes with or without `-e ASSISTANT_EXTENSIONS=...`).

It lives here and not in `extensions/tests/` because it imports the app
(`assistant.app.create_app`), and every module under `extensions/` is held to
`assistant.extension_api` by tests/contracts/test_conformance.py.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/extensions/test_c1_checklist.py -q
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Optional
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from assistant.action.execution import DryRunExecutor
from assistant.action.slot_filling import complete, off_topic
from assistant.app import create_app
from assistant.pipeline.study_log import card_text_of

REQUEST = "make a checklist for the release: update the changelog, tag the build, notify the team"
RELEASE = {"title": "Release", "items": [{"text": "Update the changelog", "done": False}, {"text": "Tag the build", "done": False},
                                         {"text": "Notify the team", "done": False}]}
DO = {"kind": "do", "skill": "checklist", "request": REQUEST}


class ScriptedModel:
    """Stands in for the model tiers: answers by the name of the response
    schema a stage asks for (a dict, or a list of dicts served one per call,
    the last one again after that), validated into that schema. Anything
    unscripted is None, the "timed out or unparseable" case. Keeps every
    call's tier, schema name and system prompt."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str]] = []
        self.systems: dict[str, str] = {}
        self._served: dict[str, int] = {}
        self.t1 = SimpleNamespace(name="T1", model="scripted/t1", temperature=0.0, timeout=1.0, num_retries=0)
        self.t2 = SimpleNamespace(name="T2", model="scripted/t2", temperature=0.0, timeout=1.0, num_retries=0)

    def structured(self, tier, system: str, user: str, schema, cache_if=None):
        name = schema.__name__
        self.calls.append((tier.name, name))
        self.systems[name] = system
        answer = self.answers.get(name)
        if isinstance(answer, list):
            i = self._served.get(name, 0)
            self._served[name] = i + 1
            answer = answer[min(i, len(answer) - 1)] if answer else None
        return None if answer is None else schema.model_validate(answer)

    def complete(self, tier, system: str, user: str) -> Optional[str]:
        self.calls.append((tier.name, "complete"))
        return None


class Memory:
    def __init__(self) -> None:
        self.claim = {"id": str(uuid4()), "episode_id": str(uuid4()), "text": "the release is on the seventh", "subject": "the release",
                      "speaker": "PM", "type": "decision", "status": "active", "timestamp": datetime.now(timezone.utc).isoformat()}

    def search(self, query) -> list[dict[str, Any]]:
        return [dict(self.claim)]


class NoLiveSituation:
    def current(self):
        return None


@pytest.fixture
def build(monkeypatch):
    """An app with the extension loaded the way the daemon loads it, a
    scripted model that can fill a checklist, and a recording executor."""
    monkeypatch.setenv("ASSISTANT_EXTENSIONS", "extensions.checklist")

    def _build(answers: Optional[dict[str, Any]] = None):
        llm = ScriptedModel({"QueryDraft": {"query": "the release steps"}, "UpliftVerdict": {"uplift": False, "what": ""},
                             "Checklist": RELEASE, **(answers or {})})
        executor = DryRunExecutor()
        app = create_app(memory=Memory(), llm=llm, live_source=NoLiveSituation(), executor=executor, similarity_floor=0.0)
        return TestClient(app), llm, executor

    return _build


def press(client, **extra):
    return client.post("/press", json={"kind": "auto", **extra}).json()


def confirm(client, card, approved=True, **more):
    return client.post("/confirm", json={"candidate_id": card["candidate_id"], "revision": card["revision"],
                                         "proposal_id": card["id"], "approved": approved, **more}).json()


def executions(client, card) -> list[dict[str, Any]]:
    return [a for a in client.get("/outcomes").json()["executions"] if a["candidate_id"] == card["candidate_id"]]


# --- registered from outside the package ----------------------------------------------


def test_the_daemon_holds_the_checklist_beside_the_four_built_in_skills(build) -> None:
    client, _, _ = build()

    assert client.app.state.registry.names() == ["calendar", "checklist", "email", "messaging", "notes"]
    assert client.get("/extensions").json()["extensions"] == [
        {"module": "extensions.checklist", "status": "loaded", "reason": "", "capabilities": ["checklist"], "policies": []}]
    described = next(c for c in client.get("/capabilities").json()["capabilities"] if c["name"] == "checklist")
    assert (described["component"], described["confirm"], described["head"]) == ("Checklist", "Save to Reminders", ["title", "items"])
    assert described["fields"] == [
        {"key": "title", "label": "Title", "kind": "text"},
        {"key": "items", "label": "Items", "kind": "items", "fields": [{"key": "text", "label": "Item", "kind": "text"},
                                                                       {"key": "done", "label": "Done", "kind": "bool"}]}]


def test_without_the_setting_the_daemon_does_not_know_it(monkeypatch) -> None:
    monkeypatch.delenv("ASSISTANT_EXTENSIONS", raising=False)
    app = create_app(memory=Memory(), llm=ScriptedModel({}), live_source=NoLiveSituation())

    assert app.state.registry.names() == ["calendar", "email", "messaging", "notes"]


# --- acceptance 1: a request produces a checklist proposal ----------------------------


def test_a_typed_request_becomes_a_checklist_when_the_reader_names_the_skill(build) -> None:
    client, llm, executor = build({"RequestReading": DO})

    body = press(client, request=REQUEST)

    assert body["trace"]["routed_to"] == "action" and body["trace"]["skill"] == "checklist"
    card = body["card"]
    assert (card["kind"], card["component"], card["skill"]) == ("action_proposal", "Checklist", "checklist")
    assert card["content"] == RELEASE
    assert card["placeholders"] == [] and card["revision"] == 1
    assert ("T1", "SkillChoice") not in llm.calls, "the reader named the skill: the router is not asked"
    assert client.get("/queue").json()["action"]["live"]["id"] == card["id"]
    assert executor.records == [], "nothing runs before a decision"


def test_the_prompts_name_the_checklist_from_its_own_metadata(build) -> None:
    client, llm, _ = build({"RequestReading": DO})

    press(client, request=REQUEST)

    reader, filler = llm.systems["RequestReading"], llm.systems["Checklist"]
    assert '"checklist" (a list of things to do, a to-do list)' in reader and "a note, a message, a checklist" in reader
    assert "A checklist: title, and one item per thing to do." in filler
    assert "one item for each thing to do the request or the conversation names" in filler


def test_when_the_reader_names_no_skill_the_routers_verb_makes_it_a_checklist(build) -> None:
    client, llm, _ = build({"RequestReading": {**DO, "skill": ""}})

    body = press(client, request=REQUEST)

    assert body["trace"]["routed_to"] == "action" and body["trace"]["skill"] == ""
    assert body["card"]["component"] == "Checklist"
    assert ("T1", "SkillChoice") not in llm.calls, "the verb decided, no model call"


def test_without_a_reading_the_cue_word_and_the_routers_verb_still_make_a_checklist(build) -> None:
    client, llm, _ = build()   # no RequestReading scripted: the reader gives no verdict
    said = "make a checklist for the release with update the changelog, tag the build and notify the team"

    body = press(client, request=said)

    assert body["trace"]["routed_to"] == "action" and "checklist" in body["trace"]["routed_by"]
    assert body["card"]["component"] == "Checklist"
    assert ("T1", "SkillChoice") not in llm.calls


def test_a_checklist_with_no_items_goes_back_to_the_model(build) -> None:
    client, llm, _ = build({"RequestReading": DO, "Checklist": [{"title": "Release", "items": []}, RELEASE]})

    body = press(client, request=REQUEST)

    assert len(body["card"]["content"]["items"]) == 3, "the second writing is the card"
    assert llm.calls.count(("T2", "Checklist")) == 2


def test_what_a_checklist_is_about_is_read_from_its_items_and_an_untitled_one_gets_a_marked_blank(build) -> None:
    client, _, _ = build()
    skill = client.app.state.registry.get("checklist")
    Checklist = skill.schema

    about_the_items = Checklist.model_validate({"title": "Before Friday", "items": [{"text": "Update the changelog for the release"}]})
    elsewhere = Checklist.model_validate({"title": "Groceries", "items": [{"text": "Buy milk"}]})
    assert off_topic(about_the_items, REQUEST) is None
    assert off_topic(elsewhere, REQUEST) is not None

    filled, placeholders = complete(Checklist.model_validate({"title": "", "items": [{"text": "Tag the build"}]}), timezone.utc, skill.meta)
    assert filled.title == "(untitled checklist)" and placeholders == ["title"]
    assert filled.model_dump()["items"] == [{"text": "Tag the build", "done": False}], "the items are left as they are"


# --- acceptance 2: items can be edited ------------------------------------------------
# --- acceptance 3: approval saves exactly the approved items, once --------------------


def test_the_items_are_edited_and_approval_runs_exactly_the_edited_items_once(build) -> None:
    client, _, executor = build({"RequestReading": DO})
    card = press(client, request=REQUEST)["card"]
    # tick the first, reword the second, drop the third, add a fourth
    edited = {"title": "Release 2.1", "items": [{"text": "Update the changelog", "done": True},
                                                {"text": "Tag the build as v2.1", "done": False},
                                                {"text": "Close the milestone", "done": False}]}

    out = confirm(client, card, edited_content=edited)
    again = confirm(client, card, edited_content=edited)
    once_more = confirm(client, {**card, "revision": out["outcome"]["revision"]})

    assert out["outcome"]["outcome"] == "edited" and out["outcome"]["edited_content"] == edited
    assert out["outcome"]["revision"] == 2, "an edit is the next revision of the same candidate"
    assert out["execution"]["skill"] == "checklist" and out["execution"]["content"] == edited
    assert again["outcome"] == out["outcome"] and once_more["outcome"] == out["outcome"], "approved again: the first answer"
    assert len(executor.records) == 1, "one execution, however often it is approved"
    assert executor.records[0].content == edited, "exactly the approved items: no dropped item, no item not approved"
    assert [a["revision"] for a in executions(client, card)] == [2]
    assert client.get("/queue").json()["action"]["live"] is None, "decided is decided"


def test_an_edit_that_breaks_an_item_is_not_an_approval(build) -> None:
    client, _, executor = build({"RequestReading": DO})
    card = press(client, request=REQUEST)["card"]

    out = confirm(client, card, edited_content={"title": "Release", "items": ["tag the build"]})

    assert out["outcome"]["outcome"] == "rejected" and "did not validate" in out["outcome"]["detail"]
    assert out["execution"] is None and executor.records == [] and executions(client, card) == []


def test_an_untouched_checklist_is_approved_as_it_stands_once(build) -> None:
    client, _, executor = build({"RequestReading": DO})
    card = press(client, request=REQUEST)["card"]

    out = confirm(client, card)
    again = confirm(client, card)

    assert out["outcome"]["outcome"] == "approved" and again["outcome"] == out["outcome"]
    assert [r.content for r in executor.records] == [RELEASE]
    assert [a["revision"] for a in executions(client, card)] == [1]


def test_a_rejected_checklist_saves_nothing(build) -> None:
    client, _, executor = build({"RequestReading": DO})
    card = press(client, request=REQUEST)["card"]

    out = confirm(client, card, approved=False)
    after = confirm(client, card)

    assert out["outcome"]["outcome"] == "rejected" and after["execution"] is None
    assert executor.records == [] and executions(client, card) == []


# --- what the core's field walkers make of a nested list ------------------------------


def test_the_logged_card_text_lists_the_items_one_per_line(build) -> None:
    client, _, _ = build({"RequestReading": DO, "Checklist": {"title": "Release", "items": [
        {"text": "Update the changelog", "done": True}, {"text": "Tag the build", "done": False}]}})
    card = press(client, request=REQUEST)["card"]

    assert card_text_of(card) == "title: Release\nitems:\n- Update the changelog (done)\n- Tag the build"
