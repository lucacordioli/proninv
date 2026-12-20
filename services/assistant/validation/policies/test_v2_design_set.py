"""Architecture v2, design set (validation/SCENARIOS-v2.md): Q1 and Z1 end to
end, the extensions switched on from the environment as a deployment does.

Q1  prepare at a pause (`extensions/prepare_at_pause.py`): while speech keeps
    arriving no reading is made; at the first pause one reading is made, and
    its fresh text includes every line said while preparation was deferred.
Z1  approve local notes after a veto window (`extensions/notes_after_veto.py`):
    a shown note executes once after the window with no decision of the
    person's, recorded as the policy's; a rejection inside the window executes
    nothing; an edit inside the window makes a new revision the old timer does
    not execute; an email is never approved by the policy.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/policies/test_v2_design_set.py -q
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from harness import Rig, build, send

from assistant.action.skills.notes import Note
from assistant.pipeline.card_reviser import proposal_revision
from assistant.pipeline.proactive_loop import ProactiveReading

NOTE = Note(title="Ship date", body="We ship the release on Friday.")
NOTE_EDITED = Note(title="Ship date", body="We ship the release on Monday.")
NoteRevision = proposal_revision(Note)


def note(request: str = "note that we ship the release on friday") -> ProactiveReading:
    return ProactiveReading(kind="offer_action", skill="notes", for_whom="me", request=request)


# --- Q1 ----------------------------------------------------------------------------------


@pytest.fixture
def q1(monkeypatch) -> Rig:
    rig = build(monkeypatch, extensions="extensions.prepare_at_pause", policies="",
                env={"ASSISTANT_PREPARATION_POLICIES": "prepare_at_pause", "ASSISTANT_PREPARE_AFTER_QUIET_SECONDS": "20"})
    rig.app.state.proactive_loop._now = rig.clock   # the loop reads the test's clock, as the queues do
    return rig


def said(rig: Rig, lines: list[tuple[float, str]]) -> None:
    """The room: (seconds before the clock's start, text) lines, read by time."""
    start = rig.clock.at
    turns = [{"start_time": (start + timedelta(seconds=at)).isoformat(), "end_time": (start + timedelta(seconds=at + 3)).isoformat(),
              "text": text, "device_type": "output"} for at, text in lines]
    rig.app.state.proactive_loop.read = lambda s, e: [t for t in turns if s.isoformat() <= t["start_time"] <= e.isoformat()]


def test_q1_no_reading_while_speech_arrives_and_one_reading_at_the_pause(q1) -> None:
    rig = q1
    loop = rig.app.state.proactive_loop
    rig.model.answers[ProactiveReading] = send()
    fresh: list[str] = []
    read = loop.reader.read

    def recording(window, fresh_text=None, **kw):
        fresh.append(kw.get("fresh") or fresh_text or "")
        return read(window, **kw)

    loop.reader.read = recording
    said(rig, [(0, "each group should send me the architecture diagram"), (12, "before the supervision meeting, by thursday")])

    verdicts = []
    for _ in range(3):                      # 5, 10, 15 s: the second line is said at 12 s
        rig.clock.passes(seconds=5)
        verdicts.append(loop.tick())
    assert all(v.startswith("deferred by prepare_at_pause") for v in verdicts), verdicts
    assert fresh == [] and not [c for c in rig.model.calls if c[1] == "ProactiveReading"], "no reading while speech arrives"

    rig.clock.passes(seconds=25)            # 40 s: 25 s of quiet
    verdict = loop.tick()
    assert verdict.startswith("offer_action"), verdict
    assert len(fresh) == 1, "one reading"
    assert "architecture diagram" in fresh[0] and "by thursday" in fresh[0], "the deferred lines are in it"


def test_q1_a_press_is_answered_at_once(q1) -> None:
    rig = q1
    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()
    assert body["card"] and body["queried"] is True


# --- Z1 ----------------------------------------------------------------------------------


@pytest.fixture
def z1(monkeypatch) -> Rig:
    rig = build(monkeypatch, extensions="extensions.notes_after_veto", policies="",
                env={"ASSISTANT_AUTHORIZATION_POLICIES": "notes_after_veto", "ASSISTANT_NOTE_VETO_SECONDS": "10"})
    rig.model.answers[Note] = NOTE
    rig.model.answers[NoteRevision] = NoteRevision(related=True, content=NOTE_EDITED, note="moved to monday")
    return rig


def a_note_shown(rig: Rig) -> dict:
    verdict = rig.heard("note that we ship the release on friday", note())
    assert verdict.startswith("offer_action"), verdict
    live = rig.live()
    assert live is not None and live["component"] == "Note", live
    return live


def executed(rig: Rig) -> list[str]:
    return [r.proposal_id for r in rig.app.state.execution.executor.records]


def test_z1_a_note_left_alone_executes_once_after_the_window(z1) -> None:
    rig = z1
    live = a_note_shown(rig)
    rig.clock.passes(seconds=9)
    rig.queue()
    assert executed(rig) == [], "not before the window ends"
    rig.clock.passes(seconds=1)
    rig.queue()
    rig.queue()
    assert executed(rig) == [live["id"]], "once"
    outcome = next(o for o in rig.client.get("/outcomes").json()["outcomes"] if o["proposal_id"] == live["id"])
    assert outcome["outcome"] == "approved" and "notes_after_veto" in outcome["detail"], outcome


def test_z1_a_rejection_inside_the_window_executes_nothing(z1) -> None:
    rig = z1
    live = a_note_shown(rig)
    rig.clock.passes(seconds=5)
    rig.client.post("/confirm", json={"proposal_id": live["id"], "approved": False})
    rig.clock.passes(seconds=60)
    rig.queue()
    assert executed(rig) == []


def test_z1_an_edit_inside_the_window_is_not_executed_by_the_old_timer(z1) -> None:
    rig = z1
    live = a_note_shown(rig)
    rig.clock.passes(seconds=5)
    revised = rig.client.post("/chat", json={"message": "make it monday"}).json()
    assert revised["card"] and revised["card"]["candidate_id"] == live["candidate_id"], revised.get("trace")
    assert revised["card"]["revision"] > live["revision"], "a new revision of the same candidate"
    rig.clock.passes(seconds=60)
    rig.queue()
    assert executed(rig) == [], "neither revision runs without the person"


def test_z1_an_email_is_never_approved_by_the_policy(z1) -> None:
    rig = z1
    verdict = rig.heard("each group should send me the architecture diagram before the supervision meeting", send())
    assert verdict.startswith("offer_action"), verdict
    assert rig.live()["component"] == "EmailDraft"
    rig.clock.passes(minutes=4)
    rig.queue()
    assert executed(rig) == []
