"""Study mode (2026-10-05): the interaction log, the chat tool and the
proactive loop -- the three things the October study needs that the press
did not. Everything here is off unless asked for; the last test pins that."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from conftest import FakeLLM, make_claim
from test_press_routing import _confirm, build, press

from assistant.action.skills import EmailDraft
from assistant.pipeline.card_reviser import proposal_revision
from assistant.pipeline.proactive_loop import ProactiveLoop, ProactiveReader, ProactiveReading, worth_reading
from assistant.pipeline.request_reader import RequestReading
from assistant.pipeline.study_log import StudyLog

LECTURE = ("Each project group sends its architecture diagram to the professor, Marianella Marini, and books one "
           "supervision meeting with her. The date is fixed by email to Marianella Marini at marianella.marini@campus.example.")
EMAIL = EmailDraft(to=["marianella.marini@campus.example"], subject="Architecture diagram",
                   body="Dear Professor Marini,\n\nOur architecture diagram is attached.\n\nFatih")
ASKED = EMAIL.model_copy(update={"body": EMAIL.body.replace("attached.", "attached. Would Thursday afternoon work?")})


# --- the log keeps no content ---------------------------------------------------

def test_the_log_writes_labels_numbers_and_ids_never_what_was_said(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="chat")
    said = "send the architecture diagram to the professor before thursday afternoon please, it is important"
    log.event("chat_turn", message=said, latency_ms=1200, next_kind="revision", reason=said)
    log.card("confirm", {"id": "c1", "kind": "action_proposal", "component": "EmailDraft", "content": {"body": said}}, outcome="approved")
    rows = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert rows[0]["participant"] == "p01" and rows[0]["condition"] == "chat" and rows[0]["event"] == "chat_turn"
    assert rows[0]["message_chars"] == len(said) and rows[0]["reason_chars"] == len(said) and rows[0]["latency_ms"] == 1200
    assert rows[1] == {**rows[1], "card_id": "c1", "component": "EmailDraft", "outcome": "approved"}
    assert "professor" not in (tmp_path / "log.jsonl").read_text()


def test_a_shown_card_keeps_its_text_and_nothing_else_does(tmp_path) -> None:
    """2026-10-20: the assistant's cards are kept as they were shown;
    still nothing the participant said."""
    from assistant.pipeline.study_log import card_text_of
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p02", condition="press")
    answer = {"id": "r1", "kind": "recall_card", "text": "The outage lasted 47 minutes."}
    email = {"id": "e1", "kind": "action_proposal", "component": "EmailDraft",
             "content": {"to": ["andrea.moretti@meridian-freight.example"], "cc": [], "subject": "Incident summary",
                         "body": "Hi Andrea,\n\nI will send it by Tuesday.\n\nLeonardo"}}
    assert card_text_of(answer) == "The outage lasted 47 minutes."
    assert card_text_of(email) == ("to: andrea.moretti@meridian-freight.example\nsubject: Incident summary\n\n"
                                   "Hi Andrea,\n\nI will send it by Tuesday.\n\nLeonardo"), "fields, then the body; empty cc left out"
    log.card_shown("e1", card_text_of(email), kind="action_proposal", component="EmailDraft")
    log.event("chat_turn", message="email andrea that I will send it by tuesday")
    rows = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert rows[0]["event"] == "card_text" and rows[0]["card_id"] == "e1" and "by Tuesday" in rows[0]["card_text"]
    assert "andrea" not in json.dumps(rows[1]).lower(), "the participant's words are still never kept"


def test_no_log_file_means_no_log() -> None:
    log = StudyLog(None)
    assert not log.enabled and log.event("press", latency_ms=1) is None


# --- chat: the same answers, typed ------------------------------------------------

def chat(client, message):
    return client.post("/chat", json={"message": message}).json()


def test_a_chat_message_drafts_and_the_next_one_revises_the_same_card(tmp_path) -> None:
    Rev = proposal_revision(EmailDraft)
    client, window = build("you: (nothing was said aloud)", results=[make_claim(text=LECTURE)],
                           answers={RequestReading: RequestReading(kind="do", skill="email", request="send the architecture diagram to the professor"),
                                    EmailDraft: EMAIL, Rev: Rev(related=True, content=ASKED, note="asked about Thursday")})
    first = chat(client, "The diagram's done, let's send it to the professor.")
    assert first["card"]["component"] == "EmailDraft" and first["card"]["content"]["to"] == ["marianella.marini@campus.example"]

    client.app.state.request_reader.llm.answers[RequestReading] = RequestReading(kind="change", request="ask if Thursday afternoon works")
    second = chat(client, "Ask if Thursday afternoon works.")
    assert second["trace"]["next_kind"] == "revision", second["trace"]
    assert "Thursday afternoon" in second["card"]["content"]["body"]
    assert window.corrections_asked == [], "typed words are the words: the chat never listens"
    assert _confirm(client, second["card"]["id"])["outcome"]["outcome"] == "approved"
    assert chat(client, "   ")["trace"]["reason"] == "nothing typed"


# --- the proactive loop --------------------------------------------------------------

T0 = datetime(2026, 10, 5, 10, 0, tzinfo=timezone.utc)


def turn(at: float, text: str, device: str = "output") -> dict:
    start = T0 + timedelta(seconds=at)
    return {"start_time": start.isoformat(), "end_time": (start + timedelta(seconds=4)).isoformat(), "text": text, "device_type": device}


class Rig:
    """A loop on a scripted room: what was said, a clock, and what was offered."""

    def __init__(self, reading: ProactiveReading, turns: list[dict], **kw) -> None:
        self.now = T0 + timedelta(seconds=30)
        self.turns = turns
        self.offers: list[ProactiveReading] = []
        self.card_up = False
        self.llm = FakeLLM({ProactiveReading: reading})
        self.loop = ProactiveLoop(read=lambda s, e: [t for t in self.turns if s <= datetime.fromisoformat(t["start_time"]) <= e],
                                  reader=ProactiveReader(self.llm), offer=self._offer, busy=lambda: self.card_up,
                                  now=lambda: self.now, **kw)

    def _offer(self, reading, situation):
        self.offers.append(reading)
        return {"id": "card"}

    def later(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


SAID = turn(10, "each group should send me the architecture diagram before the supervision meeting")
OFFER = ProactiveReading(kind="offer_action", skill="email", request="send the architecture diagram before the supervision meeting")


def test_something_to_do_is_offered_once_without_a_press() -> None:
    rig = Rig(OFFER, [SAID])
    assert rig.loop.tick() == "offer_action: offered"
    assert [o.skill for o in rig.offers] == ["email"]
    rig.later(200)
    assert rig.loop.tick() in ("nothing said", "nothing new"), "the same words are never read twice"
    assert len(rig.offers) == 1 and len(rig.llm.calls) == 1


def test_talk_with_no_cue_costs_no_model_call() -> None:
    rig = Rig(OFFER, [turn(10, "yeah the weather was really nice over there")])
    assert rig.loop.tick() == "no cue" and rig.llm.calls == [] and rig.offers == []
    assert worth_reading("can you send it tomorrow") and not worth_reading("the weather was nice")


def test_nothing_is_offered_over_a_card_or_right_after_one_was_closed() -> None:
    rig = Rig(OFFER, [SAID])
    rig.card_up = True
    assert rig.loop.tick().startswith("busy") and rig.llm.calls == []
    rig.card_up = False
    rig.loop.note_closed()
    assert rig.loop.tick() == "held: a card was just closed"
    rig.later(121)
    rig.turns = [turn(140, "and please send me the architecture diagram before the supervision meeting on thursday")]
    assert rig.loop.tick() == "offer_action: offered"


def test_offers_are_spaced_and_an_invented_request_is_no_offer() -> None:
    rig = Rig(OFFER, [SAID])
    assert rig.loop.tick() == "offer_action: offered"
    rig.later(20)
    rig.turns = [turn(45, "also remind everyone about the deadline on friday")]
    assert rig.loop.tick() == "held: an offer was made a moment ago"

    made_up = ProactiveReading(kind="offer_action", skill="email", request="book a flight to Tokyo for Marianella next Friday morning")
    rig = Rig(made_up, [SAID])
    assert rig.loop.tick().startswith("nothing: invented") and rig.offers == []


def test_the_app_offers_a_draft_nobody_pressed_for_and_logs_it(tmp_path) -> None:
    """End to end through the real spine: the reader's verdict becomes a
    non-user-initiated intent, the Blank-reminder gate lets it through only
    because memory adds the address, and the proposal can be confirmed."""
    from fastapi.testclient import TestClient
    from test_press_routing import RoutingWindow
    from assistant.action.execution import DryRunExecutor
    from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
    from assistant.action.blank_reminder_gate import UpliftVerdict
    from assistant.app import create_app
    from conftest import FakeMemory, registry

    llm = FakeLLM({ProactiveReading: OFFER, ActionQueryDraft: ActionQueryDraft(query="supervision meeting"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="the professor's address"), EmailDraft: EMAIL})
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([make_claim(text=LECTURE)]), llm=llm, registry=registry(), executor=DryRunExecutor(),
                     similarity_floor=0.0, press_window=RoutingWindow("you: hello"), study_log=log, proactive=True)
    loop = app.state.proactive_loop
    loop.read = lambda s, e: [dict(SAID, start_time=(e - timedelta(seconds=20)).isoformat(), end_time=(e - timedelta(seconds=16)).isoformat())]
    assert loop.tick() == "offer_action: offered", loop.last
    client = TestClient(app)
    queue = client.get("/queue").json()
    card = queue["action"]["live"] or {}
    events = [json.loads(l)["event"] for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert "offer" in events
    if card:   # shown at once when nobody is talking; otherwise held for a pause
        assert card["component"] == "EmailDraft"
        assert client.post("/confirm", json={"proposal_id": card["id"], "approved": True}).json()["outcome"]["outcome"] == "approved"
        assert "confirm" in [json.loads(l)["event"] for l in (tmp_path / "log.jsonl").read_text().splitlines()]


def test_with_study_mode_off_there_is_no_loop_and_no_log() -> None:
    client, _ = build("you: what was the round trip figure")
    assert client.app.state.proactive_loop is None
    assert client.app.state.study_log.enabled is False
    press(client)


def test_speech_said_during_a_hold_is_read_when_the_hold_ends() -> None:
    """2026-10-05 live: a meeting proposed during the cool-down was outside
    the 60 s window by the time the loop looked again."""
    rig = Rig(OFFER, [SAID])
    assert rig.loop.tick() == "offer_action: offered"
    rig.loop.note_closed()
    rig.later(30)
    rig.turns = [SAID, turn(50, "let's meet on thursday at three to review the plan")]
    assert rig.loop.tick().startswith("held")
    rig.later(125)   # the cool-down is over; the sentence is 135 s old
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="calendar", request="meet on thursday at three to review the plan")
    assert rig.loop.tick() == "offer_action: offered", rig.loop.last
    assert [o.skill for o in rig.offers] == ["email", "calendar"]
    shown = rig.llm.users[-1]
    assert shown.startswith("Already considered (context only):") and "\n\nNew:\n" in shown
    assert "architecture diagram" in shown.split("\n\nNew:\n")[0] and "thursday at three" in shown.split("\n\nNew:\n")[1]


def test_as_requested_in_a_message_is_content_and_in_notes_is_narration() -> None:
    from assistant.action.slot_filling import strip_narration
    line = "We are sending our architecture diagram ahead of the supervision meeting, as requested in the lecture."
    assert strip_narration(line) == line
    assert strip_narration("Kickoff. Moved to 16:15 as requested.", notes=True) == "Kickoff."


def test_the_queue_log_keeps_the_reasons_label_not_the_models_note(tmp_path) -> None:
    Rev = proposal_revision(EmailDraft)
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="chat")
    from fastapi.testclient import TestClient
    from test_press_routing import RoutingWindow
    from assistant.action.execution import DryRunExecutor
    from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
    from assistant.action.blank_reminder_gate import UpliftVerdict
    from assistant.app import create_app
    from conftest import FakeMemory, registry
    llm = FakeLLM({RequestReading: RequestReading(kind="do", skill="email", request="send the architecture diagram to the professor"),
                   ActionQueryDraft: ActionQueryDraft(query="x"), UpliftVerdict: UpliftVerdict(uplift=True, what="address"),
                   EmailDraft: EMAIL, Rev: Rev(related=True, content=ASKED, note="Added a question about Thursday afternoon for the professor")})
    client = TestClient(create_app(memory=FakeMemory([make_claim(text=LECTURE)]), llm=llm, registry=registry(), executor=DryRunExecutor(),
                                   similarity_floor=0.0, press_window=RoutingWindow("you: x"), study_log=log))
    chat(client, "The diagram's done, let's send it to the professor.")
    llm.answers[RequestReading] = RequestReading(kind="change", request="ask if Thursday afternoon works")
    chat(client, "Ask if Thursday afternoon works.")
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    # 2026-10-20: the card's own text is kept, in its card_text line only; no
    # other line holds what was said or what the model noted
    text = "\n".join(l for l in lines if json.loads(l)["event"] != "card_text")
    assert '"reason": "revised"' in text and "Thursday" not in text and "professor" not in text
    shown = [json.loads(l) for l in lines if json.loads(l)["event"] == "card_text"]
    assert len(shown) == 2 and "Thursday" in shown[-1]["card_text"], "the revised draft, as the person saw it"
    assert "Ask if Thursday afternoon works." not in "\n".join(lines), "the participant's typed words are never kept"
    study_now = client.get("/study").json()
    on_screen = study_now.pop("on_screen")
    assert study_now == {"condition": "chat", "participant": "p01", "log": True, "proactive": None, "press_phase": None,
                         "waiting": 0, "voice": None, "capture": {"paused": False, "since": None, "devices": []}}
    assert on_screen["kind"] == "action_proposal" and on_screen["component"] == "EmailDraft" and on_screen["title"], "the draft on screen, for the experimenter"


def test_a_sentence_still_being_spoken_is_not_judged_until_it_pauses() -> None:
    """2026-10-05 live: the loop read half a sentence."""
    rig = Rig(OFFER, [turn(27, "each group should send me the architecture diagram before")])   # ends at 31 s; now = 30 s
    assert rig.loop.tick() == "listening: speech is still arriving" and rig.llm.calls == []
    rig.later(15)
    rig.turns.append(turn(32, "the supervision meeting"))   # ended 9 s ago: a pause
    assert rig.loop.tick() == "offer_action: offered"
    # someone who never pauses is read anyway
    rig = Rig(OFFER, [SAID])
    rig.loop.max_wait_seconds = 10.0
    rig.turns = [turn(10, "each group should send me the architecture diagram"), turn(27, "before the supervision meeting")]
    assert rig.loop.tick() == "offer_action: offered"


def test_the_reader_can_run_on_its_own_model() -> None:
    llm = FakeLLM({ProactiveReading: OFFER})
    reader = ProactiveReader(llm, model="azure/gpt-5-nano")
    assert reader._tier().model == "azure/gpt-5-nano" and reader._tier().reasoning_effort == "low"
    assert ProactiveReader(llm)._tier().model == llm.t1.model, "unset: the T1 model as before"


def test_a_card_made_during_the_call_waits_unseen_and_shows_when_the_call_ends(tmp_path) -> None:
    """2026-10-14: the cards are built during the call, not shown while
    it plays, and come out in order when it ends."""
    from fastapi.testclient import TestClient
    from test_press_routing import RoutingWindow
    from assistant.action.execution import DryRunExecutor
    from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
    from assistant.action.blank_reminder_gate import UpliftVerdict
    from assistant.app import create_app
    from conftest import FakeMemory, registry

    llm = FakeLLM({ProactiveReading: OFFER, ActionQueryDraft: ActionQueryDraft(query="supervision meeting"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="the professor's address"), EmailDraft: EMAIL})
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([make_claim(text=LECTURE)]), llm=llm, registry=registry(), executor=DryRunExecutor(),
                     similarity_floor=0.0, press_window=RoutingWindow("you: hello"), study_log=log, proactive=True)
    app.state.nudge_client = None
    client = TestClient(app)
    loop = app.state.proactive_loop
    loop.read = lambda s, e: [dict(SAID, start_time=(e - timedelta(seconds=20)).isoformat(), end_time=(e - timedelta(seconds=16)).isoformat())]
    client.post("/study/hold", json={"hold": True, "source": "call"})
    assert loop.tick() == "offer_action: offered (held until the call ends)", loop.last
    queue = client.get("/queue").json()
    assert queue["action"]["live"] is None and queue["action"]["waiting"] == 1, "made, and unseen while the call plays"
    assert client.get("/study").json()["waiting"] == 1
    assert loop.trace[-1]["card"]["component"] == "EmailDraft", "the experimenter sees the card made"
    client.post("/study/hold", json={"hold": False, "source": "call"})
    live = client.get("/queue").json()["action"]["live"]
    assert live is not None and live["component"] == "EmailDraft", "shown as soon as the call ends"


# -- the everyday switch (2026-10-27): the loop outside study mode -------------

def _app_from_env(monkeypatch, **env):
    from assistant.action.execution import DryRunExecutor
    from assistant.app import create_app
    from conftest import FakeMemory, registry
    for k in ("ASSISTANT_STUDY_CONDITION", "ASSISTANT_PROACTIVE", "ASSISTANT_STUDY_LOG",
              "ASSISTANT_PROACTIVE_MIN_GAP_SECONDS", "ASSISTANT_PROACTIVE_COOLDOWN_SECONDS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor())


def test_the_everyday_switch_starts_the_loop_without_study_mode(monkeypatch) -> None:
    app = _app_from_env(monkeypatch, ASSISTANT_PROACTIVE="on")
    loop = app.state.proactive_loop
    try:
        assert loop is not None
        # the everyday timings, not the study's 15 s and no cool-down
        assert loop.min_gap_seconds == 60.0 and loop.cooldown_seconds == 120.0
        # no study: nothing is held and nothing is read whole after a call
        assert not loop.held and not loop.digest_calls
    finally:
        loop.stop()


def test_without_the_switch_or_the_study_condition_there_is_no_loop(monkeypatch) -> None:
    for value in ("", "off", "0"):
        app = _app_from_env(monkeypatch, ASSISTANT_PROACTIVE=value)
        assert app.state.proactive_loop is None
