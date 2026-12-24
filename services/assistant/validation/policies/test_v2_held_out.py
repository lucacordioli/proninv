"""Architecture v2, held-out set and compositions (validation/SCENARIOS-v2.md),
implemented on the frozen v2 core (freeze/core-manifest-v2.json):

Q2  preparation budget (`extensions/preparation_budget.py`)
Q3  prepare only in listed applications (`extensions/prepare_in_apps.py`)
Z2  no unattended execution during a call (`extensions/not_during_call.py`)
R1  the person switches initiative while the assistant runs (core K3, with
    `extensions/hold_for_key.py`)
X3  Q1 x hold_for_key: Press with prepared help
X4  Z1 x P1 (time window, v1)

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/policies/test_v2_held_out.py -q
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from harness import ASKED_TO_SEND, Clock, Rig, build, send

from assistant.action.skills.notes import Note
from assistant.pipeline.proactive_loop import ProactiveReading

NOTE = Note(title="Ship date", body="We ship the release on Friday.")


def note(request: str = "note that we ship the release on friday") -> ProactiveReading:
    return ProactiveReading(kind="offer_action", skill="notes", for_whom="me", request=request)


def readings(rig: Rig) -> int:
    return sum(1 for _, schema in rig.model.calls if schema == "ProactiveReading")


def speech_every(rig: Rig, seconds: float, text: str = ASKED_TO_SEND) -> None:
    """A line said `seconds` before each round, read by time from the loop's clock."""
    rig.app.state.proactive_loop.read = lambda s, e: [{"start_time": (e - timedelta(seconds=seconds)).isoformat(),
                                                       "end_time": (e - timedelta(seconds=seconds - 3)).isoformat(),
                                                       "text": text, "device_type": "output"}]


def executed(rig: Rig) -> list[str]:
    return [r.proposal_id for r in rig.app.state.execution.executor.records]


# --- Q2 ----------------------------------------------------------------------------------


def test_q2_after_n_readings_in_an_hour_no_more_until_the_hour_has_passed(monkeypatch) -> None:
    rig = build(monkeypatch, extensions="extensions.preparation_budget", policies="",
                env={"ASSISTANT_PREPARATION_POLICIES": "preparation_budget", "ASSISTANT_PREPARATIONS_PER_HOUR": "2"})
    loop = rig.app.state.proactive_loop
    loop._now = rig.clock
    rig.model.answers[ProactiveReading] = ProactiveReading(kind="nothing")
    verdicts = []
    for _ in range(4):                        # a new line every 5 minutes
        rig.clock.passes(minutes=5)
        speech_every(rig, 10, f"{ASKED_TO_SEND} at {rig.clock.at:%H:%M}")
        verdicts.append(loop.tick())
    assert readings(rig) == 2 and all(v.startswith("deferred by preparation_budget") for v in verdicts[2:]), verdicts

    rig.clock.passes(minutes=46)              # the first reading is an hour old
    speech_every(rig, 10, f"{ASKED_TO_SEND} again")
    loop.tick()
    assert readings(rig) == 3, "the budget frees one reading"

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()
    assert body["card"] and body["queried"] is True, "a press is served as before"


# --- Q3 ----------------------------------------------------------------------------------


def test_q3_no_reading_while_another_application_is_in_front(monkeypatch) -> None:
    rig = build(monkeypatch, extensions="extensions.prepare_in_apps", policies="",
                env={"ASSISTANT_PREPARATION_POLICIES": "prepare_in_apps", "ASSISTANT_PREPARE_IN_APPS": "Zoom, Microsoft Teams"})
    loop = rig.app.state.proactive_loop
    loop._now = rig.clock
    rig.model.answers[ProactiveReading] = ProactiveReading(kind="nothing")
    signals = rig.app.state.initiative.signals

    signals.set("app_name", "Safari")
    speech_every(rig, 10)
    rig.clock.passes(seconds=30)
    assert loop.tick().startswith("deferred by prepare_in_apps") and readings(rig) == 0

    signals.set("app_name", "zoom")
    rig.clock.passes(seconds=30)
    loop.tick()
    assert readings(rig) == 1, "reading resumes with a listed application in front"


def test_q3_an_empty_list_is_left_out_and_said(monkeypatch) -> None:
    monkeypatch.setenv("ASSISTANT_PREPARE_IN_APPS", "")
    from assistant.extension_api import ExtensionAPI, SkillRegistry, load_extensions
    api = ExtensionAPI(SkillRegistry([]))
    load_extensions("extensions.prepare_in_apps", api, contain=True)
    assert api.report[0]["status"] == "failed" and "names no application" in api.report[0]["reason"]


# --- Z2 ----------------------------------------------------------------------------------


@pytest.fixture
def z2(monkeypatch) -> Rig:
    rig = build(monkeypatch, extensions="extensions.not_during_call,extensions.notes_after_veto", policies="",
                env={"ASSISTANT_AUTHORIZATION_POLICIES": "not_during_call,notes_after_veto", "ASSISTANT_NOTE_VETO_SECONDS": "10"})
    rig.model.answers[Note] = NOTE
    return rig


def test_z2_during_a_call_a_note_waits_for_the_person_and_after_it_one_is_approved(z2) -> None:
    rig = z2
    rig.client.post("/initiative/signals", json={"call_active": True})
    assert rig.heard("note that we ship the release on friday", note()).startswith("offer_action")
    during = rig.live()
    rig.clock.passes(seconds=60)
    rig.queue()
    assert executed(rig) == [], "during the call: the person decides"

    rig.client.post("/confirm", json={"proposal_id": during["id"], "approved": False})
    rig.client.post("/initiative/signals", json={"call_active": False})
    rig.clock.passes(seconds=5)   # cards are stamped by the wall clock (harness.py): stay inside a lifetime
    assert rig.heard("note that the retro moved to thursday", note("note that the retro moved to thursday")).startswith("offer_action")
    after = rig.live()
    assert after["id"] != during["id"]
    rig.clock.passes(seconds=10)
    rig.queue()
    assert executed(rig) == [after["id"]], "after the call: approved after the window"


# --- R1 ----------------------------------------------------------------------------------


def test_r1_the_person_switches_to_only_when_i_press_and_back(monkeypatch) -> None:
    rig = build(monkeypatch, extensions="extensions.hold_for_key", policies="")
    assert rig.initiative()["policies"] == ["study_hold", "pause"]

    switched = rig.client.post("/initiative/policies", json={"active": ["hold_for_key"]})
    assert switched.status_code == 200 and switched.json()["policies"][-1] == "hold_for_key"
    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action")
    assert rig.live() is None and rig.waiting() == 1, "held"
    (card,) = rig.waiting_cards()
    calls, searches = rig.asked_so_far()
    up = rig.client.post("/queue/release").json()
    assert up["card"]["id"] == str(card.id) and up["policy"] == "hold_for_key"
    assert rig.asked_so_far() == (calls, searches), "brought up by the key with no model call and no memory search"

    rig.client.post("/confirm", json={"proposal_id": str(card.id), "approved": False})
    back = rig.client.post("/initiative/policies", json={"active": []})
    assert back.json()["policies"] == ["study_hold", "pause"]
    rig.clock.passes(minutes=3)
    assert rig.heard("Leonardo, please send Andrea Moretti the incident summary by Tuesday",
                     send("send Andrea Moretti the incident summary by Tuesday")).startswith("offer_action")
    assert rig.live() is not None, "released by the active policies again"


# --- X3: Press with prepared help ----------------------------------------------------------


def test_x3_a_card_prepared_at_a_pause_is_held_and_the_key_brings_it_up_as_made(monkeypatch) -> None:
    rig = build(monkeypatch, extensions="extensions.prepare_at_pause,extensions.hold_for_key", policies="hold_for_key",
                env={"ASSISTANT_PREPARATION_POLICIES": "prepare_at_pause", "ASSISTANT_PREPARE_AFTER_QUIET_SECONDS": "20"})
    loop = rig.app.state.proactive_loop
    loop._now = rig.clock
    rig.model.answers[ProactiveReading] = send()

    speech_every(rig, 5)
    assert loop.tick().startswith("deferred by prepare_at_pause"), "still talking: nothing prepared"
    speech_every(rig, 30)
    assert loop.tick().startswith("offer_action"), "prepared at the pause"
    assert rig.live() is None and rig.waiting() == 1, "held for the key"
    (card,) = rig.waiting_cards()
    calls, searches = rig.asked_so_far()

    body = rig.client.post("/press", json={"kind": "auto"}).json()

    assert body["card"]["id"] == str(card.id) and body["trace"]["policy"] == "hold_for_key"
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"


# --- X4: a note held outside the hours, then approved after the veto window -------------


def test_x4_a_note_prepared_outside_the_window_is_shown_when_it_opens_and_runs_once(monkeypatch) -> None:
    clock = Clock()
    opens = (clock.at + timedelta(hours=2)).replace(second=0, microsecond=0)
    closes = opens + timedelta(hours=9)
    rig = build(monkeypatch, extensions="extensions.time_window,extensions.notes_after_veto", policies="time_window", clock=clock,
                env={"ASSISTANT_UNASKED_HOURS": f"{opens:%H:%M}-{closes:%H:%M}", "ASSISTANT_TIMEZONE": "UTC",
                     "ASSISTANT_AUTHORIZATION_POLICIES": "notes_after_veto", "ASSISTANT_NOTE_VETO_SECONDS": "10"})
    rig.model.answers[Note] = NOTE
    assert rig.heard("note that we ship the release on friday", note()).startswith("offer_action")
    assert rig.live() is None and rig.waiting() == 1, "held outside the hours"
    rig.clock.passes(hours=1)
    rig.queue()
    assert executed(rig) == [], "never shown: never approved"

    rig.clock.at = opens + timedelta(minutes=1)
    live = rig.live()
    assert live is not None and live["component"] == "Note", "shown when the hours open"
    rig.clock.passes(seconds=10)
    rig.queue()
    rig.queue()
    assert executed(rig) == [live["id"]], "once, after the window"
