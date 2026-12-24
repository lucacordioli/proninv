"""What the first dry run of the study's phase 2 found (2026-10-12, call D
played through the speakers, then the three tasks): four defects, each
pinned here so it stays fixed."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from test_press_routing import RoutingWindow, build, press

from assistant.action.execution import DryRunExecutor
from assistant.action.skills import EmailDraft, Note
from assistant.action.slot_filling import ground_addresses, unsupported_recipients
from assistant.app import create_app
from assistant.pipeline.hybrid_memory import merge
from assistant.pipeline.request_reader import RequestReading
from assistant.pipeline.study_log import StudyLog
from assistant.pipeline.wizard import Wizard
from conftest import FakeLLM, FakeMemory, make_claim, registry
from test_study_mode import T0 as T0_

NOW = datetime(2026, 10, 12, 1, 28, tzinfo=timezone.utc)


def speech(minutes_ago: float, text: str, hits: int = 0) -> dict:
    ts = NOW - timedelta(minutes=minutes_ago)
    return {"id": f"a{minutes_ago}", "kind": "speech", "speaker": "someone", "text": text, "timestamp": ts.isoformat(),
            "in_recent_window": minutes_ago <= 20, "keyword_hits": hits, "source": "raw"}


# --- T1: the call that just ended is evidence, whatever the horizon ------------------

def test_a_calls_utterances_are_not_capped_like_a_notification_burst() -> None:
    wiki = [{"id": "w1", "text": "the weekly sync", "score": 1.0}, {"id": "w2", "text": "Project Atlas", "score": 1.0},
            {"id": "w3", "text": "overview", "score": 1.0}]
    raw = [speech(9, "the portal was down on thursday from eleven twelve", hits=2),
           speech(8, "that is 47 minutes of downtime", hits=0),
           speech(7, "the client called on thursday afternoon", hits=1),
           speech(6, "the alert thresholds by wednesday"), speech(5, "a deployment freeze, two weeks")]
    merged = merge(wiki, raw, horizon="past", now=NOW, n_keywords=3)
    kept_raw = [c for c in merged if c["source"] == "raw"]
    assert len(kept_raw) == 5, "every utterance of the call stays a candidate"
    assert "raw" in {c["source"] for c in merged[:3]}, "a fresh row with the question's words reaches the top mix on a past question"
    promoted = next(c for c in merged[:3] if c["source"] == "raw")
    assert promoted["score"] >= min(c["score"] for c in merged[:3] if c["source"] == "wiki"), "promoted in score too, so the ranker keeps it in the pages read"
    # screens are still capped per app
    frames = [{**speech(m, f"frame {m}"), "kind": "screen", "app_name": "Mail", "speaker": None} for m in (1, 2, 3, 4)]
    merged = merge(wiki, frames, horizon="recent", now=NOW)
    assert len([c for c in merged if c["source"] == "raw"]) == 2


def test_a_past_question_with_no_fresh_evidence_keeps_the_wiki_on_top() -> None:
    wiki = [{"id": "w1", "text": "a", "score": 1.0}, {"id": "w2", "text": "b", "score": 1.0}, {"id": "w3", "text": "c", "score": 1.0}]
    raw = [speech(200, "something from this morning", hits=1), speech(5, "fresh but no keyword")]
    merged = merge(wiki, raw, horizon="past", now=NOW, n_keywords=2)
    assert {c["source"] for c in merged[:3]} == {"wiki"}


# --- T2: a remembered address is not a placeholder ------------------------------------

def test_an_address_memory_holds_verbatim_is_kept_even_on_a_reserved_domain() -> None:
    evidence = "Hakan Ozturk is the head of operations at Meridian Freight. Email hakan.ozturk@meridian-freight.example."
    draft = EmailDraft(to=["hakan.ozturk@meridian-freight.example"], subject="Incident summary", body="Hi Hakan,")
    assert unsupported_recipients(draft, evidence) == []
    kept, dropped = ground_addresses(draft, evidence)
    assert kept.to == ["hakan.ozturk@meridian-freight.example"] and dropped == []
    # an invented placeholder is still refused
    made_up = EmailDraft(to=["hakan@example.com"], subject="x", body="y")
    assert unsupported_recipients(made_up, evidence) == [("to", "hakan@example.com")]
    assert ground_addresses(made_up, evidence)[1] == ["hakan@example.com"]


def test_a_recipient_said_aloud_and_misheard_becomes_the_address_memory_holds() -> None:
    """2026-10-13, Phase 2 proactive: the Hakan email went to "Hakkinawstuk";
    the spoken correction became "Haqqan Ashturk". The person's address was a
    page away in memory."""
    from assistant.action.slot_filling import SlotFilling, address_like
    people = ["hakan.ozturk@meridian-freight.example", "nadia.petrova@meridian-freight.example", "daniela.ferri@lumen-logistics.example",
              "marco.bianchi@lumen-logistics.example", "giulia.conti@lumen-logistics.example", "tomas.lindqvist@meridian-freight.example",
              "jonas.weber@boreal-cloud.example", "priya.raman@raman-audit.example", "ayla.kaya@lumen-logistics.example"]
    for heard in ("Hakkinawstuk", "Haqqan Ashturk", "Hacken-Arstuck", "Hack and OSDirk"):
        assert address_like(heard, people) == "hakan.ozturk@meridian-freight.example", heard
    assert address_like("Julia Conti", people) == "giulia.conti@lumen-logistics.example"
    assert address_like("Bob", people) is None, "too short to sound like anyone"
    assert address_like("Nadia", ["nadia.petrova@x.example", "nadine.petrov@x.example"]) is None, "two close ones: neither"
    filling = SlotFilling(registry(), llm=None, lookup=lambda words: people)
    draft = EmailDraft(to=["Haqqan Ashturk at Meridian Freight"], cc=["Marco"], subject="Incident summary", body="Hi Hakan,")
    evidence = "Marco Bianchi (marco.bianchi@lumen-logistics.example) is the tech lead."
    out = filling.resolve_names(draft, evidence)
    assert out.to == ["hakan.ozturk@meridian-freight.example"], "the name that sounds like Hakan is his address"
    assert out.cc == ["marco.bianchi@lumen-logistics.example"], "a name a word of which is in an address of the evidence"
    unknown = filling.resolve_names(EmailDraft(to=["Someone Nobody Knows"], subject="x", body="y"), evidence)
    assert unknown.to == ["Someone Nobody Knows"], "nothing close: left as said"
    # the greeting follows the recipient when memory names the address's owner
    from assistant.action.slot_filling import SYSTEM_PROMPT, display_name_for
    page = "Hakan Ozturk is the head of operations at Meridian Freight. Email hakan.ozturk@meridian-freight.example."
    assert display_name_for("hakan.ozturk@meridian-freight.example", page) == "Hakan Ozturk"
    assert display_name_for("hakan.ozturk@meridian-freight.example", "no names here") == ""
    named = SlotFilling(registry(), llm=None, lookup=lambda words: [page])
    out = named.resolve_names(EmailDraft(to=["Hakkinawstuk"], subject="Incident summary", body="Hi Hakkinawstuk,\n\nAttached is the summary."), "")
    assert out.to == ["hakan.ozturk@meridian-freight.example"] and out.body.startswith("Hi Hakan Ozturk,")
    # the asker is not the recipient: the drafting prompt says so (13 Oct: "confirm by email
    # the thing Giulia asked me to do" was drafted to Giulia)
    assert "The person who asked for the task is not its recipient" in SYSTEM_PROMPT


# --- T3: "update the plan" with nothing on screen ----------------------------------------

def test_a_change_read_with_no_card_up_is_something_to_make() -> None:
    client, _ = build("you: (typed)", results=[make_claim(text="deployments continue with a second reviewer")],
                      answers={RequestReading: RequestReading(kind="change", request="update the project plan: deployments continue with a second reviewer"),
                               Note: Note(title="Project plan: deployments", body="Deployments continue with a second reviewer, never on Fridays.")})
    from assistant.action.skill_router import SkillChoice
    client.app.state.request_reader.llm.answers[SkillChoice] = SkillChoice(skill="notes")
    body = press(client, request="Update the project plan: deployments continue with a second reviewer and never on Fridays")
    assert body["trace"]["routed_to"] == "action" and body["trace"]["read"] == "do", body["trace"]
    assert body["card"]["component"] == "Note"


# --- Phase 2: the control page without the wizard ----------------------------------------

def test_in_phase_two_the_control_page_serves_the_markers_and_refuses_pushes(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="press")
    wizard = Wizard(token="t", active=False, log=log.event)
    client = TestClient(create_app(memory=FakeMemory([make_claim(text="the round trip is 80%")]), llm=FakeLLM({}), registry=registry(),
                                   executor=DryRunExecutor(), press_window=RoutingWindow("you: what was the round trip figure"),
                                   study_log=log, wizard=wizard))
    assert client.get("/wizard").status_code == 200, "no token needed on this Mac in phase 2"
    assert client.get("/wizard/state").json()["active"] is False
    assert client.post("/wizard/task", json={"task": "T1", "action": "start"}).json() == {"task": "T1"}
    assert client.post("/wizard/push", json={"card": {"id": "x", "kind": "recall", "text": "no"}}).status_code == 409
    # the model answers: a press does not wait for anyone
    assert client.post("/press", json={"kind": "auto"}).json()["card"]["kind"] == "recall_card"
    assert "wizard" not in client.get("/study").json()
    assert "task_start" in [json.loads(l)["event"] for l in Path(log.path).read_text().splitlines()]


def test_study_mode_without_the_switch_builds_the_page_from_the_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ASSISTANT_STUDY_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("ASSISTANT_STUDY_CONDITION", "press")
    monkeypatch.delenv("ASSISTANT_STUDY_WIZARD", raising=False)
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(), press_window=RoutingWindow("you: x"))
    assert app.state.wizard is not None and app.state.wizard.active is False
    assert TestClient(app).get("/wizard").status_code == 200


# --- proactive: one card per person per few minutes ---------------------------------------

def test_a_second_request_about_the_same_person_minutes_later_is_not_offered() -> None:
    from test_study_mode import OFFER, Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReading, _names_in
    assert _names_in("send Nadia Petrova the release-notes draft by Thursday") == {"nadia", "petrova"}
    assert _names_in("tell Nadia the release dates") == {"nadia"}
    assert _names_in("remind everyone about the deadline on friday") == set()
    rig = Rig(ProactiveReading(kind="offer_action", skill="email", request="send Nadia Petrova the release-notes draft by Thursday"),
              [turn(10, "Leonardo, please send Nadia Petrova the release-notes draft by Thursday")])
    assert rig.loop.tick() == "offer_action: offered"
    rig.later(90)
    rig.turns = [turn(100, "and the release notes draft Leonardo sends her should say the seventh, so send Nadia at Meridian the dates")]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="notes", request="send Nadia at Meridian the release dates")
    assert rig.loop.tick() == "held: about the same person as a recent offer", "one shared name is enough"
    assert [o.skill for o in rig.offers] == ["email"]
    # a different person is a new offer
    rig.later(70)
    rig.turns = [turn(170, "and Marco, send Jonas Weber the signed agreement by Monday")]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="email", request="send Jonas Weber the signed agreement by Monday")
    assert rig.loop.tick() == "offer_action: offered"


def test_a_different_task_about_the_same_person_is_still_offered() -> None:
    """2026-10-13, Phase 2 block 2: the plan update after the email to Nadia
    was dropped as "the same person" -- a scripted call has the same four
    people in every task. A repeat shares a name AND the matter."""
    from test_study_mode import Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReading, _same_matter
    email = "send Nadia Petrova the release-notes draft by Thursday"
    assert _same_matter(email, "send Nadia at Meridian the release dates"), "the same email said again"
    assert not _same_matter(email, "update the project plan: the mobile app releases on the 7th of next month, beta closes on the 2nd")
    assert _same_matter("tell Marco", "ask Marco"), "nothing but names: judged by the names"
    rig = Rig(ProactiveReading(kind="offer_action", skill="email", request=email),
              [turn(10, "Leonardo, please send Nadia Petrova the release-notes draft by Thursday")])
    assert rig.loop.tick() == "offer_action: offered"
    rig.later(90)
    rig.turns = [turn(100, "so we should update the plan: the mobile app releases on the 7th of next month, Nadia gets the notes before")]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="notes",
                                                         request="update the project plan: the mobile app releases on the 7th of next month, Nadia gets the notes before")
    assert rig.loop.tick() == "offer_action: offered", "a different matter about the same person is a new offer"
    assert [o.skill for o in rig.offers] == ["email", "notes"]


def test_a_task_the_reader_gives_to_someone_else_is_not_offered() -> None:
    """2026-10-13, Phase 2 proactive: "Daniela to add the alert thresholds by
    Wednesday" came as a card for Leonardo. The reader now says who is to
    do it and code refuses another's task."""
    from test_study_mode import Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReading, someone_else
    assert someone_else("Daniela", "Leonardo") and someone_else("Marco Bianchi", "Leonardo Riva")
    for own in ("", "me", "Me", "the group", "everyone", "Leonardo", "leonardo and Marco"):
        assert not someone_else(own, "Leonardo"), own
    assert not someone_else("Daniela", ""), "no name known: nothing is refused"
    # for_whom left empty: the request's own doer decides (13 Oct, "Add alert thresholds with Daniela" came as a card)
    assert someone_else("", "Leonardo", "Daniela to add alert thresholds for the pool and the queue by Wednesday")
    assert someone_else("", "Leonardo", "Marco Bianchi will finalise the pricing table by Wednesday")
    assert not someone_else("", "Leonardo", "send Hakan the incident summary by Tuesday")
    assert not someone_else("", "Leonardo", "Leonardo sends Nadia the release notes by Thursday")
    assert not someone_else("", "Leonardo", "Monday is the deadline for the report")
    from assistant.pipeline.proactive_loop import ProactiveReader
    rig = Rig(ProactiveReading(kind="offer_action", skill="notes", for_whom="Daniela",
                               request="Daniela adds the alert thresholds for the pool and the queue by Wednesday"),
              [turn(10, "Daniela adds the alert thresholds for the pool and the queue by Wednesday. I will add them.")])
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    out = rig.loop.tick()
    assert out.startswith("nothing: Daniela's task") and rig.offers == []
    rig.later(70)
    rig.turns = [turn(80, "Leonardo, please send Hakan the incident summary by Tuesday")]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="email", for_whom="me",
                                                         request="send Hakan the incident summary by Tuesday")
    assert rig.loop.tick() == "offer_action: offered"


def test_screen_lines_are_read_once_and_never_from_the_assistants_own_window() -> None:
    """13 Oct 2026: use the screen too. Lines of a frame, menus and
    labels dropped, the assistant's own cards never read as cues."""
    from assistant.pipeline.proactive_loop import screen_lines, worth_reading
    frames = [
        {"start_time": "2026-10-13T10:00:05+00:00", "app_name": "Safari", "window_name": "Project Atlas — team chat",
         "text": "File Edit View\nDaniela Ferri: Leonardo, how many open tickets did I say we had this morning?\nSend"},
        {"start_time": "2026-10-13T10:00:02+00:00", "app_name": "proninv", "window_name": "proninv",
         "text": "Support queue this morning 12 open tickets all small"},
        {"start_time": "2026-10-13T10:00:08+00:00", "app_name": "Mail", "text": "Hi Leonardo\nthe pricing table for Meridian by Wednesday please"},
    ]
    lines = screen_lines(frames, name="Leonardo")
    assert [a for _, a, _ in lines] == ["Safari", "Mail", "Mail"], "oldest first, the assistant's window left out"
    assert lines[0][2].startswith("Daniela Ferri: Leonardo, how many") and lines[1][2] == "Hi Leonardo", "a short line with the name stays"
    assert not any(l in ("File Edit View", "Send") for _, _, l in lines)
    assert worth_reading("Leonardo, how many open tickets", "Leonardo") and not worth_reading("the weather was nice", "Leonardo")


def test_a_chat_line_on_screen_addressed_to_the_person_is_a_cue_read_once() -> None:
    """The proactive loop reads the screen beside the speech: a chat message
    with the person's name is a cue; the same frame again is nothing new."""
    from test_study_mode import Rig
    from assistant.pipeline.proactive_loop import ProactiveReader, ProactiveReading
    frame = {"start_time": (T0_ + timedelta(seconds=20)).isoformat(), "app_name": "Safari",
             "text": "Team chat\nDaniela Ferri: Leonardo, how many open tickets did I say we had this morning?"}
    shown: list[dict] = [frame]
    rig = Rig(ProactiveReading(kind="offer_recall", request="how many open tickets Daniela said there were this morning", for_whom="me"),
              [], see=lambda s, e: shown)
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    assert rig.loop.tick() == "offer_recall: offered"
    assert "seen (Safari): Daniela Ferri: Leonardo, how many" in (rig.llm.users[-1] if rig.llm.users else ""), "the reader saw the screen line"
    rig.later(70)   # past the gap after an offer; OCR captures the same text again
    shown[:] = [dict(frame, start_time=(T0_ + timedelta(seconds=95)).isoformat())]
    assert rig.loop.tick() == "nothing new", "the same line is read once"
    # a whole window of lines: the one with the name comes first and a reading sees at most 30
    rig.later(70)
    noise = "\n".join(f"line number {i} of a long document about nothing in particular" for i in range(80))
    shown[:] = [{"start_time": (T0_ + timedelta(seconds=160)).isoformat(), "app_name": "Safari",
                 "text": noise + "\nDaniela Ferri: Leonardo, and the response time I gave, do you have it?"}]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_recall", request="the response time Daniela gave", for_whom="me")
    assert rig.loop.tick() == "offer_recall: offered"
    shown_text = rig.llm.users[-1]
    assert shown_text.count("seen (Safari)") <= 30 + 12 and "Leonardo, and the response time" in shown_text.split("line number")[0]
    # the assistant's own window never counts
    rig.later(70)   # past the gap after the offer
    shown[:] = [{"start_time": (T0_ + timedelta(seconds=250)).isoformat(), "app_name": "proninv", "text": "Did you need this? Yes No Close"}]
    assert rig.loop.tick() == "nothing said"


def test_the_reader_is_told_who_the_person_is() -> None:
    from assistant.pipeline.proactive_loop import NAMED_PERSON, PROACTIVE_PROMPT, ProactiveReader, ProactiveReading
    llm = FakeLLM({ProactiveReading: ProactiveReading(kind="nothing")})
    named = ProactiveReader(llm, name="Leonardo")
    assert named.prompt == PROACTIVE_PROMPT + NAMED_PERSON.format(name="Leonardo") and "Leonardo" in named.prompt
    named.read("heard: Marco, the pricing table by Wednesday. I will finalise it.")
    assert [c[1] for c in llm.calls] == ["ProactiveReading"], "one reading, on the named prompt"
    assert ProactiveReader(llm).prompt == PROACTIVE_PROMPT, "no name: the prompt as before"
    assert ProactiveReader(llm, name="  ").name is None


def test_deferred_offers_about_the_same_person_are_dropped_too() -> None:
    from test_study_mode import Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReading
    rig = Rig(ProactiveReading(kind="offer_action", skill="notes", request="finalise the pricing table for Meridian by Wednesday"),
              [turn(10, "I will finalise the pricing table for Meridian by Wednesday")])
    rig.loop.hold(True)
    assert rig.loop.tick() == "offer_action: offered (held until the call ends)"
    rig.later(70)
    rig.turns = [turn(80, "let's meet about the pricing table for Meridian on Wednesday")]
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="calendar", request="meet about the pricing table for Meridian on Wednesday")
    assert rig.loop.tick() == "held: about the same person as a recent offer"
    assert [o.skill for o in rig.offers] == ["notes"], "the repeat about the same matter is dropped during the call too"


def test_the_request_said_aloud_is_not_its_own_evidence() -> None:
    """13 Oct 2026: the press's own words took a raw slot from the call's decision line."""
    from assistant.pipeline.raw_memory import same_words
    assert same_words("you: Update the project plan with what was decided about the release date.",
                      "Update the project plan with what was decided about the release date")
    assert not same_words("The release is on the seventh of next month.", "update the project plan with what was decided about the release date")
    assert not same_words("", "anything")


def test_a_first_person_promise_heard_on_the_speakers_is_not_the_persons() -> None:
    """13 Oct 2026, the calibration run: Daniela's "I will add the alert
    thresholds by Wednesday" came over the speakers and the reader called it
    "me". The person's own voice is the microphone."""
    from test_study_mode import Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReader, ProactiveReading
    reading = ProactiveReading(kind="offer_action", skill="notes", for_whom="me",
                               request="I will add the alert thresholds for the pool and the queue by Wednesday")
    rig = Rig(reading, [turn(10, "I will add the alert thresholds for the pool and the queue by Wednesday", device="output")])
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    assert rig.loop.tick().startswith("nothing: a promise someone else made") and rig.offers == []
    # said into the person's own microphone it is theirs
    rig2 = Rig(reading, [turn(10, "I will add the alert thresholds for the pool and the queue by Wednesday", device="input")])
    rig2.loop.reader = ProactiveReader(rig2.llm, name="Leonardo")
    assert rig2.loop.tick() == "offer_action: offered"


def test_a_microphone_line_that_the_speakers_also_carry_is_the_speakers() -> None:
    """13 Oct 2026: the laptop's microphone hears its own speakers, so the
    call's "I will add the alert thresholds" came back as the person's own."""
    from test_study_mode import Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReader, ProactiveReading, without_leakage
    said = "I will add the alert thresholds for the pool and the queue by Wednesday"
    turns = [turn(10, said, device="output"), turn(12, "I will add the alert thresholds for the pool and the queue by Wednesday.", device="input"),
             turn(40, "and I should write the summary tonight", device="input")]
    out = without_leakage(turns)
    assert [t["device_type"] for t in out] == ["output", "output", "input"] and out[1].get("leaked") is True
    reading = ProactiveReading(kind="offer_action", skill="notes", for_whom="me", request=said)
    rig = Rig(reading, turns[:2])
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    assert rig.loop.tick().startswith("nothing: a promise someone else made"), "the leaked copy does not make it the person's"


def test_the_raw_store_drops_the_microphones_copy_of_the_speakers() -> None:
    """13 Oct 2026: the same chunk, once as "you" and once as "someone", took both raw slots."""
    from assistant.pipeline.raw_memory import without_leakage
    t = "2026-10-13T16:30:00+00:00"
    rows = [{"kind": "speech", "device_type": "output", "timestamp": t, "text": "The release is on the seventh of next month."},
            {"kind": "speech", "device_type": "input", "timestamp": "2026-10-13T16:30:04+00:00", "text": "The release is on the seventh of next month"},
            {"kind": "speech", "device_type": "input", "timestamp": "2026-10-13T16:30:40+00:00", "text": "update the project plan please"},
            {"kind": "screen", "device_type": None, "timestamp": t, "text": "The release is on the seventh of next month."}]
    out = without_leakage(rows)
    assert [(r["kind"], r.get("device_type")) for r in out] == [("speech", "output"), ("speech", "input"), ("screen", None)]
    assert out[1]["text"] == "update the project plan please"


def test_a_screen_line_without_the_persons_name_is_not_a_cue_on_its_own() -> None:
    """13 Oct 2026: the participant page's instruction "write the weekly update
    while the tasks come in" came as a card; only a line naming the person is."""
    from test_study_mode import Rig
    from assistant.pipeline.proactive_loop import ProactiveReader, ProactiveReading
    frame = {"start_time": (T0_ + timedelta(seconds=20)).isoformat(), "app_name": "Safari",
             "text": "Assistant 1\nThe call is about to start. Afterwards, write the weekly update while the tasks come in."}
    rig = Rig(ProactiveReading(kind="offer_action", skill="notes", for_whom="me", request="write the weekly update while the tasks come in"),
              [], see=lambda s, e: [frame])
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    assert rig.loop.tick().startswith("nothing: on screen, but not addressed") and rig.offers == []


def test_during_the_call_the_screen_is_not_read_and_the_player_never_is() -> None:
    """13 Oct 2026: during the call only the call matters, no noise."""
    from test_study_mode import Rig
    from assistant.pipeline.proactive_loop import ProactiveReader, ProactiveReading, screen_lines
    from assistant.pipeline.raw_rows import ocr_row_to_claim
    chat = {"start_time": (T0_ + timedelta(seconds=20)).isoformat(), "app_name": "Safari",
            "text": "Daniela Ferri: Leonardo, how long was the outage on Thursday, in minutes?"}
    player = {"start_time": (T0_ + timedelta(seconds=20)).isoformat(), "app_name": "QuickTime Player",
              "text": "Project Atlas weekly sync, week 17\nGiulia Conti Marco Bianchi Daniela Ferri Leonardo (you)\nLeonardo, please send the summary"}
    assert screen_lines([player], name="Leonardo") == [], "the player's frames are never screen text"
    rig = Rig(ProactiveReading(kind="offer_recall", request="how long the outage lasted", for_whom="me"), [], see=lambda s, e: [chat])
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    rig.loop.hold(True)
    assert rig.loop.tick() == "nothing said", "held: the screen is not read while the call plays"
    rig.loop.hold(False)
    rig.later(20)
    assert rig.loop.tick() == "offer_recall: offered", "read once the hold ends"
    frame = {"timestamp": (T0_ + timedelta(seconds=20)).isoformat(), "app_name": "QuickTime Player", "text": "Project Atlas weekly sync, week 17 Giulia Conti"}
    assert ocr_row_to_claim(frame, keywords=["atlas"]) is None, "the player's frames never reach memory"


def test_the_experimenter_sees_what_the_loop_decided_and_what_is_on_screen() -> None:
    """2026-10-14: the experimenter must see whether the system is
    producing something and whether it is shown."""
    from test_study_mode import Rig, turn
    from assistant.pipeline.proactive_loop import ProactiveReader, ProactiveReading, _card_summary
    rig = Rig(ProactiveReading(kind="offer_action", skill="email", for_whom="me", request="send Andrea the incident summary by Tuesday"),
              [turn(10, "Leonardo, please send Andrea the incident summary by Tuesday")])
    rig.loop.reader = ProactiveReader(rig.llm, name="Leonardo")
    assert rig.loop.tick() == "offer_action: offered"
    last = rig.loop.trace[-1]
    assert last["verdict"] == "offer_action: offered" and last["request"] == "send Andrea the incident summary by Tuesday"
    assert last["card"] == {"id": "card", "kind": None, "component": None, "title": None}
    rig.later(70)   # past the gap after an offer
    assert rig.loop.tick() == "nothing new" and len(rig.loop.trace) == 1, "quiet rounds are not traced"
    assert _card_summary({"id": "0123456789", "kind": "action_proposal", "component": "EmailDraft",
                          "content": {"to": ["andrea.moretti@meridian-freight.example"], "subject": "Incident summary"}})["title"] == "Incident summary"
    assert _card_summary(None) is None


def test_the_study_route_carries_the_trace_and_the_card_on_screen(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log, proactive=True)
    app.state.nudge_client = None
    body = TestClient(app).get("/study").json()
    assert body["proactive"]["trace"] == [] and body["on_screen"] is None and body["press_phase"] is None
