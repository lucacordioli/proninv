"""Phase 2 of the study (2026-10-11): the three ratings of a card, and the
hold that keeps unasked cards back while the scripted call plays."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from test_press_routing import RoutingWindow, build
from test_study_mode import OFFER, SAID, Rig, turn

from assistant.action.execution import DryRunExecutor
from assistant.app import create_app
from assistant.pipeline.proactive_loop import ProactiveReading
from assistant.pipeline.study_log import StudyLog
from conftest import FakeLLM, FakeMemory, registry


def test_a_rating_is_three_booleans_against_a_card_id(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="press")
    client = TestClient(create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                                   press_window=RoutingWindow("you: x"), study_log=log))
    assert client.post("/rate", json={"card_id": "c1", "needed": True, "correct": False, "could_without": True}).json() == {"logged": True}
    row = json.loads(Path(log.path).read_text().splitlines()[-1])
    assert row == {**row, "event": "rating", "card_id": "c1", "needed": True, "correct": False, "could_without": True}
    assert client.post("/rate", json={"card_id": "c1", "needed": True}).status_code == 422


def test_with_the_log_off_a_rating_is_accepted_and_kept_nowhere() -> None:
    client, _ = build("you: hello")
    assert client.post("/rate", json={"card_id": "c1", "needed": True, "correct": True, "could_without": False}).json() == {"logged": False}


def test_a_held_loop_makes_its_cards_during_the_call() -> None:
    """2026-10-14: build the cards during the call, show them after it.
    While held, a reading is offered at once (into the queue, where the held
    pause gate keeps it unseen); nothing is left to rebuild at the release."""
    rig = Rig(OFFER, [SAID])
    rig.loop.hold(True)
    assert rig.loop.tick() == "offer_action: offered (held until the call ends)" and [o.skill for o in rig.offers] == ["email"]
    rig.later(61)   # the usual gap between offers
    rig.turns = [SAID, turn(45, "let's meet on thursday at three to review the plan")]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="calendar", request="meet on thursday at three")
    assert rig.loop.tick() == "offer_action: offered (held until the call ends)" and [o.skill for o in rig.offers] == ["email", "calendar"]
    rig.loop.hold(False)
    rig.later(61)
    assert rig.loop.tick() in ("nothing new", "nothing said", "no cue"), "nothing left over at the release"
    assert [o.skill for o in rig.offers] == ["email", "calendar"]

def test_the_hold_route_drives_the_loop_and_is_harmless_without_one(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log, proactive=True)
    app.state.nudge_client = None   # no capture in the test app: a release transcribes nothing
    client = TestClient(app)
    held = client.post("/study/hold", json={"hold": True}).json()
    assert held["hold"] is True and held["deferred"] == 0 and held["covering_seconds"] is None
    assert app.state.proactive_loop.held is True and client.get("/study").json()["proactive"]["hold"] is True
    released = client.post("/study/hold", json={"hold": False}).json()
    assert released["hold"] is False and app.state.proactive_loop.held is False
    assert released["covering_seconds"] is None, "no capture client in the test app: nothing to transcribe"
    assert [json.loads(l)["event"] for l in Path(log.path).read_text().splitlines()] == ["proactive_hold", "proactive_hold"]
    plain, _ = build("you: hello")
    plain.app.state.nudge_client = None
    assert plain.post("/study/hold", json={"hold": True}).json()["hold"] is True


def test_the_span_of_a_hold_is_transcribed_when_it_ends(tmp_path) -> None:
    """2026-10-12, the first dry run: two minutes after the call its first
    half was still untranscribed, so the work block's question found nothing.
    The release now sends the held span to capture, in the background."""
    import threading
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="press")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log)
    covered = []
    done = threading.Event()

    class FakeCapture:
        def flush(self):
            return True

        def cover_press(self, start, end, timeout_seconds=None):
            assert timeout_seconds and timeout_seconds >= 300, "a call's span gets a long wait"
            covered.append((start, end))
            done.set()
            return 7

        def transcript(self, start, end):   # what the memory holds of the span: two lines of speech and an empty row
            return [{"text": "Here is the decision."}, {"text": "Two waves, reporting first."}, {"text": "  "}]

    app.state.nudge_client = FakeCapture()
    client = TestClient(app)
    client.post("/study/hold", json={"hold": True})
    released = client.post("/study/hold", json={"hold": False}).json()
    assert done.wait(2), "the cover ran in the background"
    assert released["covering_seconds"] >= 30 and len(covered) == 1
    start, end = covered[0]
    assert (end - start).total_seconds() >= 30, "the span reaches back a little before the hold began"
    assert "hold_cover" in [json.loads(l)["event"] for l in Path(log.path).read_text().splitlines()]
    # 2026-10-19, e2e39: the capture lost half a call; the runner checks how
    # many lines of speech the span holds, logged once the cover is done
    import time
    for _ in range(40):
        events = [json.loads(l) for l in Path(log.path).read_text().splitlines()]
        if any(e["event"] == "cover_lines" for e in events):
            break
        time.sleep(0.05)
    cover = next(e for e in events if e["event"] == "cover_lines")
    assert cover["lines"] == 2 and cover["seconds"] >= 30
    # a release with nothing held before it covers nothing
    assert client.post("/study/hold", json={"hold": False}).json()["covering_seconds"] is None
    app.state.nudge_client = None
    client.post("/study/hold", json={"hold": True})
    assert client.post("/study/hold", json={"hold": False}).json()["covering_seconds"] is None and len(covered) == 1


def test_a_hold_has_sources_and_one_source_cannot_release_anothers(tmp_path) -> None:
    """2026-10-13, the first full Phase 2 block: a full-screen QuickTime
    reports Finder as the front app, so the app's quiet rule released the
    hold three seconds into the call. The runner now holds as "call"; the
    quiet rule's release (source "quiet") must leave that hold standing."""
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log, proactive=True)
    app.state.nudge_client = None
    client = TestClient(app)
    taken = client.post("/study/hold", json={"hold": True, "source": "call"}).json()
    assert taken["hold"] is True and taken["sources"] == ["call"]
    # the quiet rule sees the player for a frame, then "Finder": held, released
    assert client.post("/study/hold", json={"hold": True}).json()["sources"] == ["call", "quiet"]
    after_quiet = client.post("/study/hold", json={"hold": False}).json()
    assert after_quiet["hold"] is True and after_quiet["sources"] == ["call"], "the runner's hold stands"
    assert app.state.proactive_loop.held is True
    # the runner releases its own when the clip ends: now nothing holds
    released = client.post("/study/hold", json={"hold": False, "source": "call"}).json()
    assert released["hold"] is False and released["sources"] == [] and app.state.proactive_loop.held is False
    # the loop was told once each way, not on every post
    assert [json.loads(l)["event"] for l in Path(log.path).read_text().splitlines()] == ["proactive_hold", "proactive_hold"]
    # a release of a source that never held is harmless
    assert client.post("/study/hold", json={"hold": False, "source": "manual"}).json()["hold"] is False


def test_the_press_condition_keeps_the_calls_cards_back_and_a_key_only_press_brings_the_one_on_screen(tmp_path) -> None:
    """2026-10-19: the press is what the protocol says -- one key,
    nothing spoken. The cards are the ones the call read whole makes (the
    proactive condition's), kept back; each press brings up the one that
    fits the line on the participant's screen."""
    from test_surface_queue import a_card, an_intent, ranked
    from assistant.action.action_proposal import ActionProposal
    from assistant.models import Surfaceable
    from assistant.recall import FormSelector
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="press")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow(""), study_log=log, press_prepares=True)
    app.state.nudge_client = None
    client = TestClient(app)
    assert app.state.proactive_loop is not None and app.state.proactive_loop.digest_calls, "the call is read whole, as in proactive"
    client.post("/study/hold", json={"hold": True, "source": "call"})
    client.post("/study/hold", json={"hold": False, "source": "call"})
    assert app.state.recall_queue.pause_gate.held, "the call ended, the cards stay back"
    # what the call read whole made, offered unasked, in the order it came
    proposal = lambda component, content: ActionProposal(intent_id=an_intent().id, expires_at=Surfaceable.expiry(600), skill=component.lower(), component=component,
                                                         content=content, rationale="from the call")
    email = proposal("EmailDraft", {"to": ["andrea.moretti@meridian-freight.example"], "subject": "Incident summary", "body": "I will send it by Tuesday."})
    note = proposal("Note", {"title": "Deployments", "body": "A second reviewer, never on Fridays."})
    answer = a_card("The outage lasted 47 minutes.", ttl=600)
    app.state.action_queue.offer(an_intent(user_initiated=False), email, ranked("a"), FormSelector())
    app.state.action_queue.offer(an_intent(user_initiated=False), note, ranked("b"), FormSelector())
    app.state.recall_queue.offer(an_intent(user_initiated=False), answer, ranked("c"), FormSelector())
    state = client.get("/queue").json()
    assert state["recall"]["live"] is None and state["action"]["live"] is None, "nothing shows unasked"

    def press_on(app_name, line, task):
        client.post("/wizard/task", json={"task": task, "action": "start"})
        client.post("/study/seen", json={"app": app_name, "text": line})
        return client.post("/press", json={"kind": "auto"}).json()

    t1 = press_on("Chat", "Daniela Ferri: Leonardo, how long was the outage on Thursday, in minutes?", "T1")
    assert t1["card"]["id"] == str(answer.id) and t1["trace"]["read"] == "prepared"
    client.post("/dismiss", json={"surface_id": t1["card"]["id"], "reason": "skip"})
    t2 = press_on("Task", "Confirm by email the thing Giulia asked you to do in the call.", "T2")
    assert t2["card"]["id"] == str(email.id), "the email, though the note waited too"
    client.post("/dismiss", json={"surface_id": t2["card"]["id"], "reason": "skip"})
    t3 = press_on("Task", "Update the project plan to what was decided about deployments.", "T3")
    assert t3["card"]["id"] == str(note.id)
    rows = [json.loads(l) for l in Path(log.path).read_text().splitlines()]
    assert [r["card_id"] for r in rows if r["event"] == "press"] == [str(answer.id), str(email.id), str(note.id)]
    assert any(r["event"] == "seen_posted" and r.get("app") == "Task" and r.get("read") is False for r in rows), "an instruction is not read as speech"


def test_a_key_only_press_with_nothing_prepared_takes_the_screens_line_as_the_request() -> None:
    from test_press_routing import build
    client, _ = build("")
    client.app.state.press_prepares = True
    client.post("/study/seen", json={"app": "Chat", "text": "Daniela Ferri: what was the round trip efficiency?"})
    r = client.post("/press", json={"kind": "auto"}).json()
    assert r["card"] and "80%" in r["card"]["text"] and r["trace"]["read"] == "screen line"


def test_what_a_key_only_press_asks_for_follows_the_screen() -> None:
    from assistant.app import _screen_wants
    assert _screen_wants("Task", "Confirm by email the thing Giulia asked you to do in the call.") == "email"
    assert _screen_wants("Task", "Update the project plan to what was decided about the release date.") == "note"
    assert _screen_wants("Chat", "Daniela Ferri: Leonardo, how many beta users did I say we have? It goes in the plan.") == "recall"


def test_a_key_only_press_waits_for_the_card_the_call_reading_is_still_making(tmp_path) -> None:
    """e2e46, 2026-10-19: the plan note was made one second after the T3
    press, which fell back to the screen's line (28 s) and left the note
    waiting. A press now waits for the reading under way."""
    import threading
    from test_surface_queue import an_intent, ranked
    from assistant.action.action_proposal import ActionProposal
    from assistant.models import Surfaceable
    from assistant.recall import FormSelector
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="press")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow(""), study_log=log, press_prepares=True)
    app.state.nudge_client = None
    client = TestClient(app)
    note = ActionProposal(intent_id=an_intent().id, expires_at=Surfaceable.expiry(600), skill="note", component="Note",
                          content={"title": "Deployments", "body": "A second reviewer, never on Fridays."}, rationale="from the call")
    app.state.study_reading_call = True

    def reading_ends():
        app.state.action_queue.offer(an_intent(user_initiated=False), note, ranked("a"), FormSelector())
        app.state.study_reading_call = False

    threading.Timer(1.0, reading_ends).start()
    client.post("/wizard/task", json={"task": "T3", "action": "start"})
    client.post("/study/seen", json={"app": "Task", "text": "Update the project plan to what was decided about deployments."})
    r = client.post("/press", json={"kind": "auto"}).json()
    assert r["card"]["id"] == str(note.id) and r["trace"]["read"] == "prepared" and r["trace"]["waited_s"] >= 0.9
    assert app.state.press_phase is None and not app.state.press_waits_for_reading


class _Devices:
    """screenpipe's audio devices, as the capture client sees them."""

    def __init__(self, **running):
        self.on = dict(running)
        self.answering = True
        self.calls = []

    def running_devices(self):
        return [d for d, on in self.on.items() if on] if self.answering else None

    def stop_device(self, name):
        self.calls.append(("stop", name)); self.on[name] = False
        return True

    def start_device(self, name):
        self.calls.append(("start", name)); self.on[name] = True
        return True


def _study_app(tmp_path, condition="press"):
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition=condition)
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow(""), study_log=log)
    return app, TestClient(app), log


def test_the_experimenter_pauses_the_capture_and_lets_it_run_again(tmp_path) -> None:
    """2026-10-20: one button on the experimenter's page stops the
    capture at once when the participant on Zoom asks something, and starts
    it again at once; the services stay up."""
    app, client, log = _study_app(tmp_path)
    devices = _Devices(**{"System Audio (output)": True})
    app.state.nudge_client = devices
    paused = client.post("/study/capture", json={"on": False}).json()
    assert paused["paused"] and paused["confirmed"] and paused["devices"] == ["System Audio (output)"]
    assert devices.on["System Audio (output)"] is False
    assert client.get("/study").json()["capture"]["paused"] is True
    assert client.post("/study/capture", json={"on": False}).json()["note"] == "already paused"
    resumed = client.post("/study/capture", json={"on": True}).json()
    assert not resumed["paused"] and resumed["confirmed"] and devices.on["System Audio (output)"] is True
    events = [json.loads(l)["event"] for l in Path(log.path).read_text().splitlines()]
    assert events.count("capture_paused") == 1 and events.count("capture_resumed") == 1


def test_the_pause_exists_only_in_a_study_session_and_never_pretends(tmp_path) -> None:
    plain, _ = build("you: hello")
    assert plain.post("/study/capture", json={"on": False}).status_code == 409
    app, client, _ = _study_app(tmp_path)
    devices = _Devices(**{"System Audio (output)": True})
    devices.answering = False
    app.state.nudge_client = devices
    r = client.post("/study/capture", json={"on": False})
    assert r.status_code == 503 and "NOT paused" in r.json()["detail"]
    assert client.get("/study").json()["capture"]["paused"] is False


def test_a_resume_leaves_off_what_the_proactive_block_stopped_after_its_call(tmp_path) -> None:
    app, client, _ = _study_app(tmp_path, condition="proactive")
    devices = _Devices(**{"System Audio (output)": True})
    app.state.nudge_client = devices
    client.post("/study/capture", json={"on": False})
    app.state.study_capture_stopped_by_rule = True   # the call ended during the pause
    resumed = client.post("/study/capture", json={"on": True}).json()
    assert devices.on["System Audio (output)"] is False and "stays off" in resumed["note"]


def test_while_paused_a_device_a_restart_brought_back_is_stopped_again(tmp_path) -> None:
    app, client, log = _study_app(tmp_path)
    devices = _Devices(**{"System Audio (output)": True})
    app.state.nudge_client = devices
    client.post("/study/capture", json={"on": False})
    devices.on["System Audio (output)"] = True   # screenpipe restarted with every device on
    assert client.get("/study").json()["capture"]["paused"] is True
    assert devices.on["System Audio (output)"] is False
    assert "capture_paused_again" in [json.loads(l)["event"] for l in Path(log.path).read_text().splitlines()]
