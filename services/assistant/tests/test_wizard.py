"""The Wizard-of-Oz mode of the study's phase 1 (pipeline/wizard.py,
2026-10-11): a person answers instead of the model, through the same
queues, layouts and confirm gate. Nothing here calls a model, and the last
test pins that with the wizard off nothing changes."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from test_press_routing import RoutingWindow

from assistant.action.execution import DryRunExecutor
from assistant.app import create_app
from assistant.pipeline.study_log import StudyLog
from assistant.pipeline.wizard import Wizard
from conftest import FakeLLM, FakeMemory, registry

RECALL = {"id": "t1-deadline", "task": "T1", "label": "the deadline", "kind": "recall", "form": "value",
          "title": "Before the meeting", "text": "Send the diagram before the meeting.", "points": ["Send the diagram", "Book the meeting"]}
EMAIL = {"id": "t2-email", "task": "T2", "label": "email", "kind": "action", "skill": "email",
         "content": {"to": ["marianella.marini@campus.example"], "subject": "Diagram", "body": "Dear Professor,\n\nattached.\n"}}
TOKEN = "abc123"


def build(tmp_path: Path, condition: str = "press", wait: float = 2.0, decks: bool = False):
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="w01", condition=condition)
    decks_dir = None
    if decks:
        decks_dir = tmp_path / "decks"
        decks_dir.mkdir()
        (decks_dir / "a.json").write_text(json.dumps({"scenario": "supervision", "cards": [RECALL, EMAIL]}))
        (decks_dir / "broken.json").write_text("{not json")
    wizard = Wizard(token=TOKEN, wait_seconds=wait, decks_dir=str(decks_dir) if decks_dir else None, log=log.event)
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(), similarity_floor=0.0,
                     press_window=RoutingWindow("you: hello"), study_log=log, wizard=wizard, proactive=condition == "proactive" or None)
    return TestClient(app), log, wizard


def events(log: StudyLog) -> list[dict]:
    return [json.loads(l) for l in Path(log.path).read_text().splitlines()]


def push(client, card, token=TOKEN):
    return client.post("/wizard/push", json={"card": card}, headers={"X-Wizard-Token": token})


def in_thread(fn):
    out: dict = {}

    def run():
        out["value"] = fn()

    t = threading.Thread(target=run)
    t.start()
    return t, out


# --- a press waits for the wizard ------------------------------------------------

def test_a_press_is_answered_by_the_card_the_wizard_pushes(tmp_path) -> None:
    client, log, wizard = build(tmp_path)
    client.post("/wizard/task", json={"task": "T1", "action": "start"}, headers={"X-Wizard-Token": TOKEN})   # a press counts inside a task (2026-10-20)
    t, out = in_thread(lambda: client.post("/press", json={"kind": "auto", "render": "json"}).json())
    for _ in range(100):
        if wizard.pending():
            break
        time.sleep(0.02)
    assert wizard.pending()["kind"] == "press" and client.get("/press/phase").json()["phase"] == "thinking"
    pushed = push(client, RECALL).json()
    t.join(5)
    assert pushed == {"shown": True, "answered": True, "card_id": pushed["card_id"], "path": "recall"}
    body = out["value"]
    assert body["card"]["kind"] == "recall_card" and body["card"]["text"] == RECALL["text"]
    assert body["layout"]["title"] == "Before the meeting" and body["layout"]["blocks"][0]["content"] == RECALL["points"]
    assert body["trace"]["routed_by"] == "the wizard" and body["answer"] == 1
    # the banner sees the same card, with its layout, from the queue
    queue = client.get("/queue").json()
    assert queue["recall"]["live"]["id"] == body["card"]["id"] and queue["recall"]["layout"]["title"] == "Before the meeting"
    names = [e["event"] for e in events(log)]
    assert "wizard_push" in names and "press" in names
    press_row = next(e for e in events(log) if e["event"] == "press")
    assert press_row["wizard"] is True and press_row["card_id"] == body["card"]["id"]
    # 2026-10-20: the card's text is kept in its card_text line, nowhere else
    assert "diagram" not in json.dumps([e for e in events(log) if e["event"] != "card_text"])
    shown = [e for e in events(log) if e["event"] == "card_text"]
    assert len(shown) == 1 and shown[0]["card_id"] == body["card"]["id"] and shown[0]["card_text"] == RECALL["text"]


def test_a_press_nobody_answers_comes_back_empty_in_plain_words(tmp_path) -> None:
    client, log, _ = build(tmp_path, wait=0.2)
    outside = client.post("/press", json={"kind": "auto"}).json()
    assert outside["card"] is None and outside["trace"]["ignored"] and outside["trace"]["reason"] == "no task is running", "at once, no wait"
    client.post("/wizard/task", json={"task": "T1", "action": "start"}, headers={"X-Wizard-Token": TOKEN})
    body = client.post("/press", json={"kind": "auto"}).json()
    assert body["card"] is None and body["trace"]["stopped_at"] == "wizard"
    assert client.get("/press/phase").json()["phase"] is None


def test_a_typed_message_reaches_the_wizard_and_its_card_is_the_reply(tmp_path) -> None:
    client, log, wizard = build(tmp_path, condition="chat")
    t, out = in_thread(lambda: client.post("/chat", json={"message": "What did she ask us to send?"}).json())
    for _ in range(100):
        if wizard.pending():
            break
        time.sleep(0.02)
    assert wizard.pending() == {**wizard.pending(), "kind": "chat", "text": "What did she ask us to send?"}
    state = client.get("/wizard/state", headers={"X-Wizard-Token": TOKEN}).json()
    assert state["pending"]["text"] == "What did she ask us to send?", "the wizard reads what was typed"
    push(client, EMAIL)
    t.join(5)
    body = out["value"]
    assert body["card"]["component"] == "EmailDraft" and body["card"]["content"]["to"] == ["marianella.marini@campus.example"]
    # the proposal is registered: the app's Confirm works
    assert client.post("/confirm", json={"proposal_id": body["card"]["id"], "approved": True}).json()["outcome"]["outcome"] == "approved"
    rows = events(log)
    turn = next(e for e in rows if e["event"] == "chat_turn")
    assert turn["wizard"] is True and turn["message_chars"] == len("What did she ask us to send?")
    assert "What did she" not in json.dumps(rows), "the typed text is never logged"


def test_an_unasked_push_lands_in_the_queue_as_not_user_initiated(tmp_path) -> None:
    client, log, _ = build(tmp_path, condition="proactive")
    assert client.app.state.proactive_loop is None, "no model-driven loop beside the wizard"
    pushed = push(client, EMAIL).json()
    assert pushed["answered"] is False and pushed["shown"] is True
    queue = client.get("/queue").json()
    assert queue["action"]["live"]["component"] == "EmailDraft"
    row = next(e for e in events(log) if e["event"] == "wizard_push")
    assert row["asked"] is False and row["user_initiated"] is False and row["deck_id"] == "t2-email"
    shown = next(e for e in events(log) if e["event"] == "card_live")
    assert shown["user_initiated"] is False


def test_a_press_while_a_card_is_up_is_set_aside_and_a_bad_card_is_refused(tmp_path) -> None:
    """2026-10-20: in a session the key is not "Regenerate" -- a press with a
    card on screen is logged and set aside, and the card stays."""
    client, log, wizard = build(tmp_path)
    client.post("/wizard/task", json={"task": "T1", "action": "start"}, headers={"X-Wizard-Token": TOKEN})
    push(client, RECALL)
    first = client.get("/queue").json()["recall"]["live"]["id"]
    body = client.post("/press", json={"kind": "auto"}).json()
    assert body["card"] is None and body["trace"]["reason"] == "a card is on screen" and wizard.pending() is None
    assert client.get("/queue").json()["recall"]["live"]["id"] == first
    assert [e["reason"] for e in events(log) if e["event"] == "press_ignored"] == ["a card is on screen"]
    # the deck entry is checked against the skill's schema
    bad = push(client, {"id": "x", "kind": "action", "skill": "email", "content": {"to": "not a list"}})
    assert bad.status_code == 400 and "EmailDraft" in bad.json()["detail"]
    assert push(client, {"id": "x", "kind": "action", "skill": "fax", "content": {}}).status_code == 400
    assert push(client, {"id": "x", "kind": "recall", "text": ""}).status_code == 400


# --- the control page, the decks, the markers, the token ----------------------------

def test_the_control_page_its_decks_and_the_task_markers(tmp_path) -> None:
    client, log, _ = build(tmp_path, decks=True)
    page = client.get("/wizard", params={"token": TOKEN})
    assert page.status_code == 200 and "Study control" in page.text
    decks = client.get("/wizard/decks", headers={"X-Wizard-Token": TOKEN}).json()["decks"]
    assert [d["scenario"] for d in decks] == ["supervision", "broken"]
    assert [c["id"] for c in decks[0]["cards"]] == ["t1-deadline", "t2-email"] and "error" in decks[1]
    assert client.post("/wizard/task", json={"task": "T1", "action": "start"}, headers={"X-Wizard-Token": TOKEN}).json() == {"task": "T1"}
    assert client.get("/study").json()["wizard"]["task"] == "T1"
    assert client.post("/wizard/task", json={"task": "T1", "action": "end"}, headers={"X-Wizard-Token": TOKEN}).json() == {"task": None}
    assert client.post("/wizard/task", json={"task": "T9", "action": "end"}, headers={"X-Wizard-Token": TOKEN}).status_code == 400
    assert [(e["event"], e["task"]) for e in events(log) if e["event"].startswith("task_")] == [("task_start", "T1"), ("task_end", "T1")]
    # take a card down from the wizard's side
    push(client, RECALL)
    assert client.post("/wizard/dismiss", headers={"X-Wizard-Token": TOKEN}).json()["dismissed"]
    assert client.get("/queue").json()["recall"]["live"] is None


def test_every_wizard_route_needs_the_token(tmp_path) -> None:
    client, _, _ = build(tmp_path)
    assert client.get("/wizard").status_code == 403
    assert client.get("/wizard/state", headers={"X-Wizard-Token": "nope"}).status_code == 403
    assert push(client, RECALL, token="nope").status_code == 403
    assert client.get("/wizard/state", params={"token": TOKEN}).status_code == 200


def test_with_the_wizard_off_nothing_waits_for_anyone(tmp_path) -> None:
    from test_press_routing import build as plain
    client, _ = plain("you: what was the round trip figure")
    assert client.app.state.wizard is None
    assert client.get("/wizard").status_code == 404 and client.post("/wizard/push", json={"card": RECALL}).status_code == 404
    assert client.post("/press", json={"kind": "auto"}).json()["card"]["kind"] == "recall_card"


# --- the rules: the marked task's card, with no human (2026-10-12) ----------------------

def build_auto(tmp_path, condition="press", delay=0.2):
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="w02", condition=condition)
    decks_dir = tmp_path / "decks"
    decks_dir.mkdir()
    (decks_dir / "week-14-rollout.json").write_text(json.dumps({"scenario": "A", "cards": [
        RECALL, {**RECALL, "id": "t1-wrong", "label": "WRONG: the target", "text": "1,000 sign-ups"},
        EMAIL, {**EMAIL, "id": "t2-email-thursday", "label": "the same email, Thursday"},
        {"id": "t3-plan", "task": "T3", "label": "plan", "kind": "action", "skill": "notes", "content": {"title": "Plan", "body": "The 24th stands."}}]}))
    (decks_dir / "week-15-migration.json").write_text(json.dumps({"scenario": "B", "cards": [
        {**RECALL, "id": "b-t1", "task": "T1", "text": "3.4 hours"}]}))
    wizard = Wizard(token=TOKEN, wait_seconds=0.3, decks_dir=str(decks_dir), log=log.event, auto=True, auto_delay_seconds=delay,
                    condition=condition, deck="week-14-rollout")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(), similarity_floor=0.0,
                     press_window=RoutingWindow("you: hello"), study_log=log, wizard=wizard, proactive=condition == "proactive" or None)
    return TestClient(app), log, wizard


def mark(client, task, action):
    return client.post("/wizard/task", json={"task": task, "action": action}, headers={"X-Wizard-Token": TOKEN})


def test_with_a_task_marked_a_press_gets_that_tasks_card_at_once(tmp_path) -> None:
    client, log, wizard = build_auto(tmp_path)
    started = time.monotonic()
    assert client.post("/press", json={"kind": "auto"}).json()["card"] is None, "no task marked: nothing served"
    assert time.monotonic() - started < 0.2, "and at once: no wait for a push nobody makes (2026-10-20)"
    mark(client, "T1", "start")
    assert wizard.cards_for("T1") == [RECALL], "the WRONG card is never served by the rules; the other deck is not this call"
    body = client.post("/press", json={"kind": "auto", "render": "json"}).json()
    assert body["card"]["text"] == RECALL["text"] and body["layout"]["title"] == "Before the meeting"
    # 2026-10-20: a second press in the task, after the card was closed, brings the same card back
    client.post("/dismiss", json={"surface_id": body["card"]["id"], "reason": "skip"})
    again = client.post("/press", json={"kind": "auto", "render": "json"}).json()
    assert again["card"]["id"] == body["card"]["id"] and again["trace"]["read"] == "shown again"
    mark(client, "T2", "start")
    client.post("/dismiss", json={"surface_id": again["card"]["id"], "reason": "skip"})
    first = client.post("/chat", json={"message": "confirm the email"}).json()
    assert first["card"]["component"] == "EmailDraft"
    rows = events(log)
    assert [r["task"] for r in rows if r["event"] == "task_start"] == ["T1", "T2"]
    served = [r for r in rows if r["event"] == "wizard_rule"]
    assert [r["served"] for r in served] == [True, True] and served[0]["deck_id"] == "t1-deadline"
    assert client.get("/wizard/state", headers={"X-Wizard-Token": TOKEN}).json()["cards_for_task"] == ["t2-email", "t2-email-thursday"]


def test_in_the_proactive_condition_the_card_comes_by_itself_after_the_task_starts(tmp_path) -> None:
    client, log, wizard = build_auto(tmp_path, condition="proactive", delay=0.2)
    assert client.app.state.proactive_loop is None
    mark(client, "T3", "start")
    for _ in range(40):
        if client.get("/queue").json()["action"]["live"]:
            break
        time.sleep(0.05)
    live = client.get("/queue").json()["action"]["live"]
    assert live and live["component"] == "Note" and live["content"]["body"] == "The 24th stands."
    row = next(r for r in events(log) if r["event"] == "wizard_rule")
    assert row["kind"] == "proactive" and row["delay_seconds"] == 0.2 and row["task"] == "T3"
    assert next(r for r in events(log) if r["event"] == "wizard_push")["user_initiated"] is False
    # a task ended before the delay pushes nothing
    mark(client, "T3", "end"); mark(client, "T1", "start"); mark(client, "T1", "end")
    time.sleep(0.35)
    assert client.get("/queue").json()["recall"]["live"] is None


def test_the_rules_can_be_switched_off_for_a_human_wizard(tmp_path) -> None:
    client, log, wizard = build_auto(tmp_path)
    wizard.auto = False
    mark(client, "T1", "start")
    assert client.post("/press", json={"kind": "auto"}).json()["card"] is None, "waits for a push, which never comes in the test"
    assert client.get("/wizard/state", headers={"X-Wizard-Token": TOKEN}).json()["auto"] is False


def test_one_press_at_a_time_a_second_press_meanwhile_is_set_aside(tmp_path) -> None:
    """2026-10-20: a participant may press again and again. While a
    press is under way, the next one is logged and set aside at once."""
    client, log, wizard = build(tmp_path, wait=1.0)
    client.post("/wizard/task", json={"task": "T1", "action": "start"}, headers={"X-Wizard-Token": TOKEN})
    t, out = in_thread(lambda: client.post("/press", json={"kind": "auto"}).json())
    for _ in range(100):
        if wizard.pending():
            break
        time.sleep(0.02)
    started = time.monotonic()
    second = client.post("/press", json={"kind": "auto"}).json()
    assert time.monotonic() - started < 0.3 and second["trace"]["reason"] == "a press is already under way"
    t.join(5)
    assert out["value"]["trace"]["stopped_at"] == "wizard", "the first press went on as usual"
    assert [e["reason"] for e in events(log) if e["event"] == "press_ignored"] == ["a press is already under way"]
