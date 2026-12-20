"""Call E's three tasks as proactive cards after the call (2026-10-15:
"the three tasks have to be shown"). The run before this found one task as
two emails ("by Thursday", then "say the seventh"), the plan update lost
behind the latest offer of the same stretch, and the chat question never
read because a session captures no screen."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from test_press_routing import RoutingWindow
from test_study_mode import Rig, turn
from test_surface_queue import a_card, an_intent

from assistant.action.execution import DryRunExecutor
from assistant.app import create_app
from assistant.pipeline import PauseGate, SurfaceQueue
from assistant.pipeline.proactive_loop import ProactiveOffer, ProactiveReader, ProactiveReading, _target, as_confirmation
from assistant.pipeline.study_log import StudyLog
from assistant.recall import FormSelector
from conftest import FakeLLM, FakeMemory, registry

THURSDAY = "Then Leonardo, please send Francesca Galli the release-notes draft by Thursday."
SEVENTH = "Yes, so the release notes draft Leonardo sends her should say the seventh. Put the seventh in the plan."
FRANCESCA = "francesca.galli@meridian-freight.example"


class CallRig(Rig):
    """A loop whose offers come back as the cards the spine would make: an
    email to Francesca, a note titled "Project plan", a recall card."""

    def __init__(self, reading, turns, **kw) -> None:
        self.withdrawn: list[str] = []
        super().__init__(reading, turns, withdraw=self.withdrawn.append, **kw)
        self.loop.reader = ProactiveReader(self.llm, name="Leonardo")

    def _offer(self, reading, situation):
        self.offers.append(reading)
        n = len(self.offers)
        if reading.skill == "email":
            return {"id": f"c{n}", "component": "EmailDraft", "content": {"to": [FRANCESCA], "subject": "Release notes"}}
        if reading.skill == "notes":
            return {"id": f"c{n}", "component": "Note", "content": {"title": "Project plan", "body": "..."}}
        return {"id": f"c{n}", "kind": "recall_card", "text": "320 beta users"}


def test_one_stretch_of_speech_offers_each_thing_it_holds() -> None:
    reading = ProactiveReading(kind="offer_action", skill="notes", for_whom="me", request="Put the seventh in the plan",
                               others=[ProactiveOffer(kind="offer_action", skill="email", for_whom="me",
                                                      request="the release notes draft Leonardo sends her should say the seventh"),
                                       ProactiveOffer(kind="offer_action", skill="email", for_whom="me", request="book a flight to Tokyo")])
    rig = CallRig(reading, [turn(10, SEVENTH)])
    verdict = rig.loop.tick()
    assert [o.request for o in rig.offers] == ["Put the seventh in the plan", "the release notes draft Leonardo sends her should say the seventh"], \
        "both things said are offered; the invented third is dropped"
    assert verdict == "offer_action: offered; offer_action: offered"


def test_two_cards_for_one_recipient_during_the_call_become_one() -> None:
    rig = CallRig(ProactiveReading(kind="offer_action", skill="email", for_whom="me",
                                   request="send Francesca Galli the release-notes draft by Thursday"), [turn(10, THURSDAY)])
    rig.loop.hold(True)
    assert rig.loop.tick() == "offer_action: offered (held until the call ends)"
    rig.later(90)
    rig.turns.append(turn(100, SEVENTH))
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="email", for_whom="me",
                                                         request="the release notes draft Leonardo sends her should say the seventh")
    assert rig.loop.tick() == "offer_action: offered (merged with the earlier card) (held until the call ends)"
    assert rig.withdrawn == ["c1", "c2"], "both separate cards are taken back"
    assert rig.offers[-1].request == ("Confirm by email that I will send Francesca Galli the release-notes draft by Thursday. "
                                      "the release notes draft Leonardo sends her should say the seventh"), "one card, both details, in order"
    # a note for the plan is another target: its own card
    rig.later(90)
    rig.turns.append(turn(190, "Put the seventh in the plan, the release is on the seventh of next month, not the thirtieth."))
    rig.llm.answers[ProactiveReading] = ProactiveReading(kind="offer_action", skill="notes", for_whom="me",
                                                         request="Put the seventh in the plan, the release is on the seventh of next month")
    assert rig.loop.tick() == "offer_action: offered (held until the call ends)" and rig.withdrawn == ["c1", "c2"]


def test_a_card_says_whom_or_what_it_is_for() -> None:
    assert _target({"component": "EmailDraft", "content": {"to": [" Francesca.Galli@meridian-freight.example "]}}) == f"EmailDraft:{FRANCESCA}"
    assert _target({"component": "Note", "content": {"title": "Project  Plan"}}) == "Note:project plan"
    assert _target({"kind": "held for a pause"}) == "" and _target(None) == ""


def test_the_chat_the_runner_shows_is_read_after_the_call_and_nothing_else() -> None:
    chat = "Daniela Ferri: Leonardo, how many beta users did I say we have?"
    rig = CallRig(ProactiveReading(kind="offer_recall", for_whom="me", request="how many beta users did I say we have"), [])
    rig.loop.finished = True

    def no_capture(start, end):
        raise AssertionError("after the call nothing is captured")

    rig.loop.read = no_capture
    assert rig.loop.tick() == "after the call: nothing is read"
    rig.loop.post_seen("Chat", chat)
    assert rig.loop.tick() == "offer_recall: offered"
    assert rig.loop._seen_recent[-1]["text"] == chat, "the line is the reading's context"
    rig.later(30)
    assert rig.loop.tick() == "after the call: nothing is read", "read once"


def test_a_chat_line_shown_during_the_call_waits_for_its_end() -> None:
    rig = CallRig(ProactiveReading(kind="offer_recall", for_whom="me", request="how many beta users did I say we have"), [])
    rig.loop.hold(True)
    rig.loop.post_seen("Chat", "Daniela Ferri: Leonardo, how many beta users did I say we have?")
    assert rig.loop.tick() == "nothing said" and rig.offers == []
    rig.loop.hold(False)
    assert rig.loop.tick() == "offer_recall: offered"


def test_a_waiting_or_live_card_can_be_taken_back() -> None:
    gate = PauseGate()
    queue = SurfaceQueue(pause_gate=gate)
    first, second = a_card("one"), a_card("two")
    queue.offer(an_intent(user_initiated=False), first, [], FormSelector())
    queue.offer(an_intent(user_initiated=False), second, [], FormSelector())
    assert queue.waiting_count() == 1
    assert queue.withdraw(str(second.id), "merged") is True and queue.waiting_count() == 0
    assert queue.withdraw(str(first.id)) is True and queue.current() is None
    assert queue.withdraw("nope") is False
    assert [r.reason for r in queue.records if r.disposition == "dismissed"] == ["merged", "withdrawn"]


def test_the_seen_route_feeds_the_loop_and_logs_no_text(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log, proactive=True)
    client = TestClient(app)
    line = "Daniela Ferri: Leonardo, how many beta users did I say we have?"
    assert client.post("/study/seen", json={"app": "Chat", "text": line}).json() == {"read": True}
    assert [p["text"] for p in app.state.proactive_loop._posted] == [line]
    rows = [json.loads(r) for r in Path(log.path).read_text().splitlines()]
    assert any(r["event"] == "seen_posted" for r in rows) and "beta" not in Path(log.path).read_text()
    plain = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                       press_window=RoutingWindow("you: x"))
    assert TestClient(plain).post("/study/seen", json={"text": line}).json() == {"read": False}


def test_something_to_send_later_is_offered_as_an_email_confirming_it() -> None:
    """2026-10-15: "Send Francesca the release notes draft this week" was
    drafted as the release notes, then as a plan update."""
    assert as_confirmation("Send Francesca Gali the release notes draft this week.") == \
        "Confirm by email that I will send Francesca Gali the release notes draft this week."
    assert as_confirmation("Send Andrea Moretti an email confirming the summary by Tuesday").startswith("Send Andrea")
    assert as_confirmation("the release notes draft Leonardo sends her should say the seventh").startswith("the release")
    assert as_confirmation("meet on Thursday at three") == "meet on Thursday at three"


def test_the_same_task_in_another_form_during_the_call_is_a_repeat() -> None:
    """2026-10-15: one reading offered the email to Francesca and, beside it, a
    note "send the release notes draft to Francesca this week"."""
    reading = ProactiveReading(kind="offer_action", skill="email", for_whom="me",
                               request="Send Francesca Gali the release notes draft this week.",
                               others=[ProactiveOffer(kind="offer_action", skill="notes", for_whom="me",
                                                      request="Send the release notes draft to Francesca Galli this week")])
    rig = CallRig(reading, [turn(10, "Then Leonardo, please send Francesca Galli the release notes draft this week, Francesca Gali.")])
    rig.loop.hold(True)
    verdict = rig.loop.tick()
    assert [o.skill for o in rig.offers] == ["email"], verdict
    assert verdict.endswith("held: about the same person as a recent offer")


def test_the_call_is_read_whole_when_it_ends_and_its_cards_come_in_order() -> None:
    """2026-10-15: read a minute at a time the call gave a different set of
    cards every run. The study's block now reads it once, at its end."""
    from datetime import timedelta
    from test_study_mode import T0
    whole = ProactiveReading(kind="offer_action", skill="email", for_whom="me",
                             request="Email Francesca Galli confirming that I will send the release-notes draft by Thursday, with the seventh as the date",
                             said=THURSDAY,
                             others=[ProactiveOffer(kind="offer_action", skill="notes", for_whom="me",
                                                    request="Update the project plan: the release is on the seventh of next month instead of the thirtieth",
                                                    said="The release is on the seventh of next month, not the thirtieth. " + SEVENTH),
                                     ProactiveOffer(kind="offer_action", skill="notes", for_whom="me", request="Marco to finalise the pricing table by Wednesday",
                                                    said="Marco, the pricing table by Wednesday."),
                                     ProactiveOffer(kind="offer_action", skill="email", for_whom="me", request="book a flight to Tokyo", said=THURSDAY)])
    call = [turn(10, THURSDAY), turn(200, "Marco, the pricing table by Wednesday."),
            turn(300, "The release is on the seventh of next month, not the thirtieth. " + SEVENTH),
            turn(320, "Leonardo, the release-notes draft to Francesca Galli by Thursday, with the seventh as the date.")]
    rig = CallRig(whole, call)
    covered = []
    rig.loop.cover = lambda s, e: covered.append((s, e))
    rig.loop.digest_calls = True
    rig.loop.hold(True)
    for _ in range(3):
        assert rig.loop.tick() == "held: the call is read when it ends"
        rig.later(60)
    assert rig.offers == [] and rig.llm.calls == [] and len(covered) == 3, "transcribed as it goes, judged at the end"
    rig.loop.hold(False)
    rig.loop.finished = True
    verdict = rig.loop.digest(T0, T0 + timedelta(seconds=400))
    assert [o.skill for o in rig.offers] == ["email", "notes"], verdict
    assert len(rig.llm.calls) == 2, "two focused questions: emails, then plan decisions"
    assert [r[1] for r in rig.loop.reader.refused] == ["book a flight to Tokyo"], "invented; Marco's note is never reached: one note per decision" and rig.loop.trace[-1]["verdict"] == verdict
    assert rig.loop.tick() == "after the call: nothing is read"


def test_the_whole_call_is_asked_one_question_per_kind_of_card() -> None:
    from assistant.pipeline.proactive_loop import DIGEST_PROMPTS
    assert list(DIGEST_PROMPTS) == ["email", "notes"]
    email, notes = (DIGEST_PROMPTS[k].format(name="Leonardo", skill=k) for k in ("email", "notes"))
    assert "gives Leonardo something to send" in email and "goes in the project plan" in notes
    assert "{name}" not in email + notes and 'skill "email"' in email and 'skill "notes"' in notes


def test_code_marks_the_lines_that_give_an_item_and_the_model_only_phrases() -> None:
    """2026-10-15, the bench on call D (0 of 5): asked to find the items, the
    model listed every "I will" as a plan note and missed the decision. Now
    code marks the lines; whisper's split sentences count by the line before."""
    from assistant.pipeline.proactive_loop import cue_lines, marked
    call = "\n".join([
        "heard: And who writes it? Leonardo was on the call during the outage and has the timeline. Then, Leonardo, please send Andrea Mortiglione.",
        "heard: Incident summary by Tuesday. One page. The timeline. A cause. A measures. He has a management meeting on Wednesday.",
        "heard: I can send Leonardo the exact timestamps from the monastery.",
        "heard: I will add the alert thresholds for the pool.",
        "heard: So here is the decision. Deployments continue. But every deployment to production needs a second reviewer.",
        "heard: change, and we never deploy on a Friday. Second reviewer, no Fridays. That goes in the plan, not a freeze.",
        "heard: Marco, you write the post-mortem, the internal one, no deadline yet."])
    lines, plan, email = cue_lines(call, "Leonardo")
    assert plan == [4, 5], "the decision and 'goes in the plan'"
    assert email == [0], "send + Andrea + Leonardo; Marco's 'send Leonardo the timestamps' names nobody but the person"
    text = marked(lines, email)
    assert text.startswith(">> And who writes it?") and "\n   Incident summary by Tuesday" in text
    assert cue_lines("heard: nothing of note was said", "Leonardo")[1:] == ([], [])
    from assistant.pipeline.proactive_loop import clusters
    assert clusters([4, 5]) == [[4, 5]] and clusters([25, 28, 34]) == [[25, 28], [34]] and clusters([]) == []
    assert cue_lines("heard: twelve minutes to notice, and the rest decide and roll back.", "Leonardo")[1] == [], "'decide' in a timeline is no plan cue"
    # e2e32, 2026-10-19: whisper wrote "Giannardo" for "Leonardo" on the line that names him
    misheard = "\n".join(["heard: Who has the signed copy? Legal sent it to him on Friday. So, Giannardo.",
                          "heard: please send Matteo Colombo the signed data processing agreement by Monday."])
    assert cue_lines(misheard, "Leonardo")[2] == [1], "the person's name as whisper heard it"
    assert cue_lines("heard: Marco, please send Daniela the figures by Monday.", "Leonardo")[2] == [], "no name like the person's: not the person's errand"
    # e2e38, 2026-10-19: the verb on one line, the recipient on the next; and
    # the noun "email" beside a capitalised word is no errand
    split = "\n".join(["heard: Who has the signed copy? Leonardo has it. Legal sent it to him on Friday. Leonardo, then I send my...",
                       "heard: the signed data processing agreement by Monday. So, Gianardo, the signed DPA to Matteo Colombo,",
                       "heard: It was three hours. Does the Ordom 1 replace it fully? That is what the email says. Okay, anything else?"])
    assert cue_lines(split, "Leonardo")[2] == [1], "the request split across two lines is marked once; the distractor is not"
    # e2e33, 2026-10-19: a remark about the plan is not a decision for it
    assert cue_lines("heard: Two versions then, but the simplified one can wait until the plan is fixed.", "Leonardo")[1] == []
    assert cue_lines("heard: That is the price. Put it in the plan: two waves, reporting services first.", "Leonardo")[1] == [0]
    # e2e42, 2026-10-19: whisper wrote "in the plan: two waves" as "in the Planity Waves" (and
    # "Planety", "planet two waves", "Planar II") and lost "the decision" at a line break: no cue, no note
    for heard in ("It does. That is the price. Put it in the Planity Waves.", "put it in the Planety Waves", "in the planet two waves"):
        assert cue_lines(f"heard: {heard}", "Leonardo")[1] == [0], heard
    from assistant.pipeline.proactive_loop import _TEMPLATE, _same_matter
    a, b = "Update the project plan: minutes to notice, and the rest roll back", "Update the project plan: deployments continue with a second reviewer and never on a Friday"
    assert not _same_matter(_TEMPLATE.sub("", a), _TEMPLATE.sub("", b)), "the template words alone do not make the same matter"
    assert _same_matter(_TEMPLATE.sub("", b), _TEMPLATE.sub("", "Update the project plan: every deployment needs a second reviewer, no Friday deployments"))


def test_a_request_with_a_lead_in_is_still_confirmed() -> None:
    assert as_confirmation("Then, Leonardo, please send Francesca Gali the release notes draft by Thursday.") == \
        "Confirm by email that I will send Francesca Gali the release notes draft by Thursday."
    assert as_confirmation("Email Francesca Galli at Meridian the release notes draft by Thursday.") == \
        "Confirm by email that I will send Francesca Galli at Meridian the release notes draft by Thursday."


def test_a_card_is_written_from_the_request_decided_not_from_a_fresh_reading(tmp_path) -> None:
    """2026-10-15, e2e12: the whole call read right ("Update the project plan:
    the release is on the 7th ...") but the note came out about the email --
    the trigger asked the reader again and composed its answer instead."""
    from datetime import datetime, timezone
    from assistant.models import Situation
    llm = FakeLLM({ProactiveReading: ProactiveReading(kind="offer_action", skill="email", request="send Francesca the release notes")})
    app = create_app(memory=FakeMemory([]), llm=llm, registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=StudyLog(str(tmp_path / "l.jsonl"), participant="p01", condition="proactive"),
                     proactive=True)
    offer = app.state.proactive_loop.offer
    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="heard: The release is on the seventh. Put the seventh in the plan.")
    offer(ProactiveOffer(kind="offer_action", skill="notes", for_whom="me", request="Update the project plan: the release is on the seventh"), situation)
    offer(ProactiveOffer(kind="offer_recall", for_whom="me", request="how many beta users did I say we have"), situation)
    assert "ProactiveReading" not in [schema for _, schema in llm.calls], "the reader is never asked again"


def test_the_call_as_heard_can_be_read_back_for_the_bench(tmp_path) -> None:
    """2026-10-15: tune the whole-call reading on whisper's call, not
    by playing it again. GET /study/transcript is the last held span as the
    reading saw it."""
    from datetime import timedelta
    from test_study_mode import T0
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log, proactive=True)
    client = TestClient(app)
    assert client.get("/study/transcript").json() == {"lines": "", "start": None, "end": None}, "no call yet"
    app.state.proactive_loop.read = lambda s, e: [turn(10, THURSDAY), turn(20, SEVENTH)]
    app.state.study_held_spans.append((T0, T0 + timedelta(seconds=400)))
    got = client.get("/study/transcript").json()
    assert got["lines"] == f"heard: {THURSDAY}\nheard: {SEVENTH}" and got["start"] == T0.isoformat()


def test_an_offer_of_the_whole_call_must_rest_on_a_marked_line() -> None:
    """2026-10-15, e2e17/e2e18: the reading listed a recap and others' promises
    as plan notes and emails. Each item names the line it rests on; code
    checks it is one of the lines it marked."""
    from assistant.pipeline.proactive_loop import grounded
    marks = [THURSDAY, SEVENTH]
    assert grounded("notes", "Update the project plan: the release is on the seventh", SEVENTH, marks, "Leonardo") is None
    assert grounded("notes", "Put the crash number in the update", "Put the crash number in the update too, people like that one.", marks, "Leonardo") == "the line is not one marked"
    assert grounded("email", "Email Francesca Galli confirming that I will send the release-notes draft by Thursday", THURSDAY, marks, "Leonardo") is None
    assert grounded("email", "Send the exact timestamps for the monitoring", THURSDAY, marks, "Leonardo") == "no recipient named"
    assert grounded("email", "Email Francesca Galli the draft", "", marks, "Leonardo") == "no line of the call given"


def test_a_quote_of_part_of_a_marked_line_or_of_two_lines_together_still_rests_on_it() -> None:
    """e2e24, 2026-10-19 (the real run, the call into a loopback device): the
    email to Matteo Colombo was refused as resting on no marked line because
    the model quoted part of a long whisper line; whole-line Jaccard fell
    under a half. Six in ten of the quote's own words found in one marked
    line, or in two adjacent ones, is enough; a quote of under four words
    is not."""
    from assistant.pipeline.proactive_loop import grounded
    marks = [THURSDAY, SEVENTH]
    part = "the release notes draft Leonardo sends her should say the seventh"
    assert grounded("notes", "Update the project plan: the release is on the seventh", part, marks, "Leonardo") is None
    two = f"please send Francesca Galli the release-notes draft by Thursday. Yes, so the release notes draft Leonardo sends her should say the seventh."
    assert grounded("email", "Email Francesca Galli confirming that I will send the draft by Thursday", two, marks, "Leonardo") is None
    assert grounded("notes", "Update the project plan: the release is on the seventh", "put the seventh", marks, "Leonardo") == "the line is not one marked"
    assert grounded("notes", "Put the crash number in the update", "Put the crash number in the update too, people like that one.", marks, "Leonardo") == "the line is not one marked"


def test_an_english_minute_is_not_foreign_and_plain_invented_words_are_caught() -> None:
    """2026-10-15: the foreign-letter class folded ı to i under IGNORECASE, so
    every English minute took the names-and-numbers branch of `invented`."""
    from assistant.pipeline.request_reader import _FOREIGN, invented
    minute = "heard: Then Leonardo, please send Francesca Galli the release-notes draft by Thursday."
    assert _FOREIGN.search(minute) is None
    assert invented("Something nobody said in the call at all", minute) is not None
    assert invented("send Francesca Galli the release-notes draft by Thursday", minute) is None
    assert _FOREIGN.search("yarın için bir toplantı var") is not None and _FOREIGN.search("Ayşe ile") is not None


def test_the_quoted_line_may_be_the_neighbour_of_a_marked_one() -> None:
    """e2e20, 2026-10-15: whisper put the decision's words on the line before
    "put the seventh in the plan"; the model quoted that line and the note was
    refused as resting on no marked line."""
    before = "The release is on the seventh of next month, not the thirtieth."
    call = "\n".join(["heard: " + THURSDAY, "heard: " + before, "heard: Put the seventh in the plan."])
    reply = ProactiveReading(kind="offer_action", skill="notes", for_whom="me",
                             request="Update the project plan: the release is on the seventh of next month instead of the thirtieth", said=before)
    reader = ProactiveReader(FakeLLM({ProactiveReading: reply}), name="Leonardo")
    reading, why = reader.digest(call)
    assert why == "read the call" and [o.skill for o in [reading, *reading.others]] == ["notes"], reader.refused
