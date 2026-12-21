"""The `auto` press: one key for both paths, and a Next that listens.

23-09 asked for a single gesture -- the hotkey, the AirPods stem and the
menu bar all press the same thing -- and for Next to reason over "what was
said most recently" rather than shuffling through candidates retrieved
before the card existed.

Two properties carry the whole design and both are asserted here:

  * routing defaults to RECALL. Hearing a question as a request drafts an
    email nobody wanted; hearing a request as a question merely shows a
    card. The action path has to be asked for.
  * a correction is a new question, so it re-queries and does NOT spend
    one of the three answers a press is allowed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from conftest import FakeLLM, FakeMemory, make_claim, registry
from fastapi.testclient import TestClient

from assistant.action.commitment_detector import SpokenRequestTrigger
from assistant.action.execution import DryRunExecutor
from assistant.action.intent_filter import IntentFilter
from assistant.action.skill_router import SkillChoice
from assistant.action.skills import EmailDraft
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.app import create_app
from assistant.models import Intent, Situation, Surfaceable
from assistant.pipeline.press_window import PressWindowResult
from assistant.recall.novelty_gate import NoveltyVerdict
from assistant.recall.query_builder import QueryDraft

NOW = datetime(2026, 9, 23, 18, 0, tzinfo=timezone.utc)


class RoutingWindow:
    """Stands in for PressWindow on both of its questions: what was said
    before the press, and what was said to the card after it."""

    def __init__(self, said: str, correction: str = "") -> None:
        self.said = said
        self.correction = correction
        self.corrections_asked: list[datetime] = []

    def collect(self, pressed_at=None):
        return PressWindowResult(
            situation=Situation(as_of=NOW, recent_transcript=self.said, active_speaker_ids=[1]),
            stopped_by="before the press", turns=1, speech_seconds=4.0, waited_ms=120.0,
            source="before the press: 1 turn, 4.0 s",
        )

    def collect_correction(self, start, until=None):
        self.corrections_asked.append(start)
        if not self.correction:
            return PressWindowResult(situation=None, stopped_by="silent", turns=0,
                                     speech_seconds=0.0, waited_ms=1500.0,
                                     source="nothing said to the card")
        return PressWindowResult(
            situation=Situation(as_of=NOW, recent_transcript=self.correction, active_speaker_ids=[1]),
            stopped_by="correction", turns=1, speech_seconds=2.0, waited_ms=300.0,
            source="said to the card: 1 turn, 2.0 s",
        )


def build(said: str, correction: str = "", results=None, answers=None):
    """An app that can answer on either head, so the routing decides which
    one runs rather than the fixture. `answers` scripts more of the fake
    model by response class (the Card reviser's verdicts, for one)."""
    llm = FakeLLM({
        QueryDraft: QueryDraft(query="the storage lecture"),
        NoveltyVerdict: NoveltyVerdict(redundant=False),
        SkillChoice: SkillChoice(skill="email"),
        ActionQueryDraft: ActionQueryDraft(query="today's lecture"),
        UpliftVerdict: UpliftVerdict(uplift=True, what="the lecture covered storage"),
        EmailDraft: EmailDraft(to=["marianella@campus.example"], subject="Recap", body="We covered storage."),
        **(answers or {}),
    })
    window = RoutingWindow(said, correction)

    class NoLiveSituation:
        def current(self):
            return None

    client = TestClient(create_app(
        memory=FakeMemory(results if results is not None else [make_claim(text="the round trip is 80%")]),
        llm=llm, live_source=NoLiveSituation(), registry=registry(),
        executor=DryRunExecutor(), similarity_floor=0.0, press_window=window,
    ))
    return client, window


def press(client, **extra):
    return client.post("/press", json={"kind": "auto", **extra}).json()


# --- routing ---------------------------------------------------------------


def test_a_question_is_recall_even_without_a_question_mark() -> None:
    """Whisper punctuates by guess, so the typed test ("ends with ?") is
    useless here. The opener alone has to carry it."""
    client, _ = build("speaker 1: what did she say about storage")

    body = press(client)

    assert body["trace"]["routed_to"] == "recall"
    assert body["card"]["kind"] == "recall_card"


def test_a_question_that_merely_mentions_an_action_is_still_recall() -> None:
    """The save this is here for: "email" appears, so the cue fires, and
    IntentFilter has to take it back."""
    client, _ = build("speaker 1: what did she say about the email")

    body = press(client)

    assert body["trace"]["routed_to"] == "recall"
    assert body["trace"]["routed_by"] == "a question about what was said (words)"


def test_ordinary_conversation_is_recall() -> None:
    """Most of what a 60 s window hears is nobody asking for anything."""
    client, _ = build("speaker 1: the kinetic battery stores energy in a flywheel")

    body = press(client)

    assert body["trace"]["routed_to"] == "recall"
    assert body["trace"]["routed_by"] == "nothing named to do (words)"


def test_something_named_to_do_is_an_action() -> None:
    client, _ = build("speaker 1: email marianella a recap of today's lecture")

    body = press(client)

    assert body["trace"]["routed_to"] == "action"
    assert "email" in body["trace"]["routed_by"]
    assert body["card"]["component"] == "EmailDraft"


def test_someone_elses_words_never_route() -> None:
    """A lecturer saying "I'll email you the slides" must not turn the
    student's question into a draft. The labels carry that, not a cut to
    the last line (2026-09-28): `heard:` lines are never the request."""
    client, _ = build(
        "heard: I'll email you the slides afterwards\n"
        "you: what was the round trip figure"
    )

    body = press(client)

    assert body["trace"]["routed_to"] == "recall"


# --- Next ------------------------------------------------------------------


def test_next_with_nothing_said_shows_the_next_candidate() -> None:
    """The 09-10 meaning, kept: press again, get the next answer for the
    same moment, no new query."""
    client, window = build(
        "speaker 1: what did she say about storage",
        results=[make_claim(text="the round trip is 80%"), make_claim(text="it uses a flywheel")],
    )
    first = press(client)

    second = press(client)

    assert window.corrections_asked, "Next must ask what was said to the card"
    assert second["trace"]["next_kind"] == "next candidate"
    assert second["queried"] is False
    assert second["answer"] == 2
    assert second["card"]["id"] != first["card"]["id"]


def test_next_after_speaking_to_the_card_is_a_new_question() -> None:
    """No reviser verdict is scripted here, so this runs the fail-open
    branch: the words become a new question (the behaviour before the
    Card reviser existed, 2026-09-27)."""
    client, window = build(
        "speaker 1: email marianella a recap of today's lecture",
        correction="speaker 1: add mirna as well",
    )
    first = press(client)
    assert first["trace"]["routed_to"] == "action"

    second = press(client)

    assert second["trace"]["next_kind"] == "correction"
    assert second["trace"]["corrected"] == "add mirna as well"
    assert second["queried"] is True, "a correction re-queries; it is not a stale candidate"


def test_a_correction_does_not_spend_one_of_the_three_answers() -> None:
    """The cap exists to stop a press grinding through stale candidates.
    A correction is a new question, so it starts the count again. (No
    reviser verdict scripted: the fail-open branch.)"""
    client, _ = build(
        "speaker 1: what did she say about storage",
        correction="speaker 1: no, the one about flywheels",
        results=[make_claim(text="the round trip is 80%")],
    )
    press(client)

    second = press(client)

    assert second["trace"]["next_kind"] == "correction"
    assert second["answer"] == 1, "a new question starts at the first answer"


def test_next_asks_about_the_span_since_the_card_went_up() -> None:
    client, window = build("speaker 1: what did she say about storage")
    press(client)

    press(client)

    assert len(window.corrections_asked) == 1
    asked = window.corrections_asked[0]
    assert asked is not None
    assert datetime.now(timezone.utc) - asked < timedelta(seconds=30)


# --- the two boxes, on their own -------------------------------------------


def _intent(text: str) -> Intent:
    return Intent(kind="action", situation=Situation(as_of=NOW, recent_transcript=text),
                  reason="x", user_initiated=True, payload={"request": text})


def test_intent_filter_needs_a_question_mark_only_when_typed() -> None:
    f = IntentFilter()
    flat = _intent("what did she say about the email")
    assert f(flat, spoken=True) is None
    assert f(flat) is not None, "typed text keeps the ? requirement: a question mark is a choice"
    asked = _intent("what did she say about the email?")
    assert f(asked) is None


def test_the_spoken_detector_only_fires_on_something_named_to_do() -> None:
    for said in ("email marianella the recap", "schedule a meeting with mirna",
                 "remind me to send the slides"):
        assert SpokenRequestTrigger(said).cue() is not None, said
    for said in ("what did she say about storage", "remind me what she said",
                 "the round trip efficiency is about eighty percent"):
        assert SpokenRequestTrigger(said).cue() is None, said


# --- Confirm after Next (reported broken 2026-09-23) ------------------------


def _confirm(client, proposal_id, approved=True):
    return client.post("/confirm", json={"proposal_id": proposal_id, "approved": approved}).json()


def test_a_proposal_reached_by_next_can_still_be_confirmed() -> None:
    """Requirement: "it does not open the mail when i clicked to the next and get
    the new answer."

    The app refuses to run the skill unless /confirm records approved or
    edited (lib.rs execute), so a proposal the gate has never heard of is
    silently a no-op. Every path that puts a proposal on screen must
    register it.
    """
    client, _ = build(
        "speaker 1: email marianella a recap of today's lecture",
        results=[make_claim(text="the round trip is 80%"), make_claim(text="it uses a flywheel")],
    )
    first = press(client)
    assert first["card"]["component"] == "EmailDraft"

    second = press(client)          # Next, nothing said to the card
    assert second["card"] is not None, "Next produced no card at all"

    out = _confirm(client, second["card"]["id"])

    assert out["outcome"]["outcome"] == "approved", (
        f"the gate never registered the proposal Next put on screen: {out['outcome']}"
    )


def test_a_proposal_reached_by_a_correction_can_still_be_confirmed() -> None:
    client, _ = build(
        "speaker 1: email marianella a recap of today's lecture",
        correction="speaker 1: send it to mirna as well",
    )
    press(client)

    second = press(client)
    assert second["trace"]["next_kind"] == "correction"
    assert second["card"] is not None, "a correction produced no card at all"

    out = _confirm(client, second["card"]["id"])

    assert out["outcome"]["outcome"] == "approved", out["outcome"]


def test_the_queue_and_the_press_agree_on_which_proposal_is_live() -> None:
    """The banner confirms whatever /queue says is live, not what the press
    returned, so a divergence is a Confirm against a stale id."""
    client, _ = build(
        "speaker 1: email marianella a recap of today's lecture",
        results=[make_claim(text="the round trip is 80%"), make_claim(text="it uses a flywheel")],
    )
    press(client)
    second = press(client)

    live = client.get("/queue").json()["action"]["live"]

    assert live is not None and live["id"] == second["card"]["id"]
    assert _confirm(client, live["id"])["outcome"]["outcome"] == "approved"


def test_a_refusal_always_says_why_because_the_app_shows_that_sentence() -> None:
    """`execute` (lib.rs) runs nothing unless /confirm records approved or
    edited, and now repeats `detail` to the user. A refusal with an empty
    detail is a card that vanishes with no explanation, which is exactly
    what "it does not open the mail" looked like."""
    client, _ = build("speaker 1: email marianella a recap of today's lecture")
    press(client)

    out = _confirm(client, "00000000-0000-0000-0000-000000000000")["outcome"]

    assert out["outcome"] == "rejected"
    assert out["detail"], "a refusal with no detail tells the user nothing"
    assert "no such proposal" in out["detail"]


def test_an_expired_proposal_is_refused_with_a_reason_not_silently() -> None:
    from assistant.action.action_proposal import ActionProposal

    client, _ = build("speaker 1: email marianella a recap of today's lecture")
    first = press(client)
    gate = client.app.state.confirm_gate
    live: ActionProposal = gate.get(first["card"]["id"])
    live.expires_at = datetime(2020, 1, 1, tzinfo=timezone.utc)

    out = _confirm(client, first["card"]["id"])["outcome"]

    assert out["outcome"] == "expired"
    assert "moment passed" in out["detail"]


# --- typed words are the moment (2026-09-27) ---------------------------------


def test_typed_words_are_the_moment_and_the_press_does_not_listen() -> None:
    """The window's "Said" box sent "create a calendar invite to send it to
    kerem" and the one key still listened for 45 s, then said "nothing said
    within 45 s of the press". Typed words ARE what was said: no wait, and
    they route exactly as speech would."""
    client, window = build(said="")
    calls: list = []
    real = window.collect
    window.collect = lambda *a, **k: (calls.append(1), real(*a, **k))[1]

    body = press(client, request="email Marianella a recap of today's lecture")

    assert calls == [], "nothing to listen for when the words were typed"
    assert body["trace"]["transcript_source"] == "the request itself (typed)"
    assert body["trace"]["routed_to"] == "action"
    assert body["card"] and body["card"]["component"] == "EmailDraft"

    # a card is now live, so the same client would treat a press as Next; a fresh one asks anew
    client2, _ = build(said="")
    body = press(client2, request="what did she say about storage")
    assert body["trace"]["routed_to"] == "recall" and body["trace"]["transcript_source"] == "the request itself (typed)"


def test_the_correction_is_answered_on_top_of_the_minute_the_card_answered() -> None:
    """2026-09-27: "take my speech also with the latest 1m speech and
    then generate the new answer." The correction is the last utterance --
    the question -- and the minute before it stays as context."""
    from assistant.app import _merge_correction
    assert _merge_correction("speaker 1: what did she say about storage", "speaker 1: no, the flywheel one") == \
        "speaker 1: what did she say about storage\nspeaker 1: no, the flywheel one"
    assert _merge_correction("", "x") == "x" and _merge_correction("base", "") == "base" and _merge_correction(None, " c ") == "c"

    client, _ = build("speaker 1: what did she say about storage", correction="speaker 1: no, the one about flywheels")
    press(client)
    second = press(client)
    assert second["trace"]["next_kind"] == "correction"
    assert second["trace"]["corrected"] == "no, the one about flywheels", "the last utterance is still the correction"
    assert "on top of the minute the card answered" in second["trace"]["transcript_source"]


# --- Regenerate with words about the card revises it (2026-09-27) ----------------


from assistant.pipeline.card_reviser import CardReviser, RecallRevision, check_revision, proposal_revision, shared_with_card  # noqa: E402
from assistant.recall.recall_card import RecallCard  # noqa: E402


AU_TEXT = "There are 32 Action Units in total and five intensity levels"


def test_an_again_with_words_about_the_card_revises_it() -> None:
    """2026-09-27: the card said 32, he said "remove 32 and write
    48", and the card came back as 32 with the words appended. The same
    card, written again with the words applied -- no query, no answer
    spent, and the source line says what he said."""
    client, _ = build(
        "speaker 1: how many action units are there",
        correction="speaker 1: remove 32 and write 48",
        results=[make_claim(text=AU_TEXT)],
        answers={RecallRevision: RecallRevision(related=True, text=AU_TEXT.replace("32", "48"), note="32 -> 48")},
    )
    first = press(client)
    assert "32" in first["card"]["text"]

    second = press(client)

    assert second["trace"]["next_kind"] == "revision"
    assert "48" in second["card"]["text"] and "32" not in second["card"]["text"]
    assert second["queried"] is False
    assert len(client.app.state.memory.queries) == 1, "a revision asks memory nothing"
    assert second["answer"] == first["answer"] == 1, "a revision spends no answer"
    assert second["card"]["id"] != first["card"]["id"]
    assert second["card"]["source_summary"].startswith("you said: remove 32 and write 48")
    assert " · was: " in second["card"]["source_summary"]
    assert second["trace"]["corrected"] == "remove 32 and write 48"
    assert client.get("/queue").json()["recall"]["live"]["id"] == second["card"]["id"]


def test_words_not_about_the_card_are_a_fresh_question() -> None:
    client, _ = build(
        "speaker 1: how many action units are there",
        correction="speaker 1: what is the exam date",
        results=[make_claim(text=AU_TEXT)],
        answers={RecallRevision: RecallRevision(related=False)},
    )
    press(client)

    second = press(client)

    assert second["trace"]["next_kind"] == "correction"
    assert second["queried"] is True
    assert second["trace"]["revision"] == "unrelated"
    assert len(client.app.state.memory.queries) == 2


def test_a_revision_of_a_proposal_keeps_the_skill_and_changes_only_the_field() -> None:
    Rev = proposal_revision(EmailDraft)
    client, _ = build(
        "speaker 1: email marianella a recap of today's lecture",
        correction="speaker 1: add mirna as well",
        answers={EmailDraft: EmailDraft(to=["Marianella"], subject="Recap", body="We covered storage."),
                 Rev: Rev(related=True, content=EmailDraft(to=["Marianella", "mirna"], subject="Recap", body="We covered storage."), note="added mirna")},
    )
    first = press(client)
    assert first["trace"]["routed_to"] == "action"

    second = press(client)

    assert second["trace"]["next_kind"] == "revision"
    card = second["card"]
    assert card["skill"] == "email" and card["component"] == "EmailDraft"
    # No address was said or remembered for either: the names stay as the
    # model wrote them, and the card asks for the addresses.
    assert card["content"]["to"] == ["Marianella", "mirna"]
    assert card["content"]["subject"] == first["card"]["content"]["subject"]
    assert card["content"]["body"] == first["card"]["content"]["body"]
    assert second["queried"] is False
    assert _confirm(client, card["id"])["outcome"]["outcome"] == "approved", "the gate never registered the revised proposal"


def _au_card() -> RecallCard:
    return RecallCard(intent_id=_intent("x").id, expires_at=Surfaceable.expiry(90), form="value",
                      text=AU_TEXT, source_summary="facial action coding system", source_claim_ids=["c1"])


def test_the_reviser_refuses_a_reply_that_did_not_change_the_card() -> None:
    """The AGENTS rule: the reply is checked against what was asked. The
    three ways a model fakes a revision, each refused with its reason."""
    said = "remove 32 and write 48"
    unchanged = CardReviser(FakeLLM({RecallRevision: RecallRevision(related=True, text=AU_TEXT)}))(_au_card(), "how many", said)
    assert unchanged.related is None and "unchanged" in unchanged.reason

    appended = CardReviser(FakeLLM({RecallRevision: RecallRevision(related=True, text=AU_TEXT + "; change 32 to 48 in the notes.")}))(_au_card(), "how many", said)
    assert appended.related is None and "appended" in appended.reason

    dropped = CardReviser(FakeLLM({RecallRevision: RecallRevision(related=True, text="There are many Action Units and five intensity levels")}))(_au_card(), "how many", said)
    assert dropped.related is None and "48" in dropped.reason

    assert check_revision(_au_card(), "There are 48 Action Units in total and five intensity levels", None, said) is None
    assert check_revision(_au_card(), "", None, said) == "related but empty"

    # through the app: a refused edit of a recall card leaves the card as it
    # was rather than asking a fresh question (2026-09-28)
    client, _ = build("speaker 1: how many action units are there", correction="speaker 1: remove 32 and write 48",
                      results=[make_claim(text=AU_TEXT)], answers={RecallRevision: RecallRevision(related=True, text=AU_TEXT)})
    first = press(client)
    second = press(client)
    assert second["trace"]["next_kind"] == "not applied" and second["queried"] is False
    assert second["card"]["id"] == first["card"]["id"], "the card stays"
    assert "could not be applied" in second["trace"]["reason"]


def test_a_silent_again_after_a_revision_still_walks_the_same_press() -> None:
    client, window = build(
        "speaker 1: how many action units are there",
        correction="speaker 1: remove 32 and write 48",
        results=[make_claim(text=AU_TEXT), make_claim(text="the second candidate")],
        answers={RecallRevision: RecallRevision(related=True, text=AU_TEXT.replace("32", "48"), note="32 -> 48")},
    )
    press(client)
    second = press(client)
    assert second["trace"]["next_kind"] == "revision"

    window.correction = ""
    third = press(client)

    assert third["trace"]["next_kind"] == "next candidate"
    assert third["answer"] == 2


def test_the_source_line_of_a_revised_card_says_what_was_said() -> None:
    from assistant.app import _you_said
    assert _you_said("remove 32 and write 48", "facial action coding system") == "you said: remove 32 and write 48 · was: facial action coding system"
    assert _you_said("shorter", "") == "you said: shorter"
    twice = _you_said("in italian", _you_said("remove 32 and write 48", "facial action coding system"))
    assert twice == "you said: in italian · was: facial action coding system", "a second revision keeps the original source"


# --- the phase a press is in, for the banner (2026-09-27) -------------------


def test_the_press_phase_is_listening_while_the_window_collects_and_idle_after() -> None:
    client, window = build("speaker 1: what did she say about storage")
    seen: list = []
    window.app = client.app
    original = window.collect

    def collect(pressed_at=None):
        seen.append(client.app.state.press_phase)
        return original(pressed_at)

    window.collect = collect
    assert client.get("/press/phase").json() == {"phase": None}

    press(client)

    assert seen == ["listening"]
    assert client.get("/press/phase").json() == {"phase": None}, "idle again once the press returned"


def test_words_that_share_a_number_with_the_card_are_about_it_whatever_the_model_says() -> None:
    """The first live Regenerate with words (2026-09-27): "Change 32 to 48." to
    a card holding 32, and the model answered "not about this card". The
    overlap is decided in code; the model is asked once more, told so."""
    assert shared_with_card(_au_card(), "speaker 1: Change 32 to 48.") == ["32"]
    assert shared_with_card(_au_card(), "what is the exam date") == []
    assert shared_with_card(_au_card(), "the intensity levels are wrong") == ["intensity", "level"]

    class Sampled:
        """A fake that answers in sequence: unrelated first, the revision second."""
        def __init__(self, replies):
            self.replies = list(replies); self.users = []
            self.t2 = FakeLLM().t2
        def structured(self, tier, system, user, schema, cache_if=None):
            self.users.append(user); return self.replies.pop(0)

    llm = Sampled([RecallRevision(related=False), RecallRevision(related=True, text=AU_TEXT.replace("32", "48"), note="32 -> 48")])
    rev = CardReviser(llm)(_au_card(), "how many action units", "speaker 1: Change 32 to 48.")
    assert rev.related is True and "48" in rev.text
    assert len(llm.users) == 2 and "Shared with the card: 32" in llm.users[0] and "are about this card" in llm.users[1]

    # twice "unrelated" with an overlap is no verdict, not an unrelated verdict
    llm = Sampled([RecallRevision(related=False), RecallRevision(related=False)])
    rev = CardReviser(llm)(_au_card(), "how many action units", "speaker 1: Change 32 to 48.")
    assert rev.related is None and "32" in rev.reason

    # no overlap: one call, the model's "unrelated" stands
    llm = Sampled([RecallRevision(related=False)])
    rev = CardReviser(llm)(_au_card(), "how many action units", "speaker 1: what is the exam date")
    assert rev.related is False and len(llm.users) == 1


def test_a_refused_revision_is_asked_once_more_before_giving_up() -> None:
    """23:04 (2026-09-27): the first reply repeated the card with the
    words appended; falling open produced the same card. Asked again,
    told what was wrong."""
    class Sampled:
        def __init__(self, replies):
            self.replies = list(replies); self.users = []
            self.t2 = FakeLLM().t2
        def structured(self, tier, system, user, schema, cache_if=None):
            self.users.append(user); return self.replies.pop(0)

    llm = Sampled([RecallRevision(related=True, text=AU_TEXT + " Change 32 to 48."),
                   RecallRevision(related=True, text=AU_TEXT.replace("32", "48"), note="32 -> 48")])
    rev = CardReviser(llm)(_au_card(), "how many action units", "speaker 1: There are not 32 actions there are 48 actions change it")
    assert rev.related is True and "48 Action Units" in rev.text
    assert len(llm.users) == 2 and "previous reply was refused" in llm.users[1]
    assert shared_with_card(_au_card(), "there are 48 actions") == ["action"], "plural and singular are one word"


def test_a_source_line_the_model_writes_into_the_card_is_stripped() -> None:
    from assistant.pipeline.card_reviser import strip_source
    assert strip_source("The FACS has 48 Action Units in total, and five intensity levels. Source: facial action coding system · 2026-03-03") == \
        "The FACS has 48 Action Units in total, and five intensity levels."
    assert strip_source("There are 48 Action Units (source: the lecture)") == "There are 48 Action Units"
    assert strip_source("plain text") == "plain text"
    rev = CardReviser(FakeLLM({RecallRevision: RecallRevision(related=True, text=AU_TEXT.replace("32", "48") + " Source: x")}))(
        _au_card(), "how many", "speaker 1: remove 32 and write 48")
    assert rev.related is True and "Source" not in rev.text


# --- the words decide the path, on a first press and on a Regenerate (2026-09-28) --

from assistant.recall.span_summary import SpanDigest  # noqa: E402


def test_an_again_asking_for_an_event_on_a_recall_card_becomes_a_draft() -> None:
    """11:39 (2026-09-28): "Create a calendar invite to send it with …" said
    to a live summary card went to the recall spine and came back "Nothing
    in memory matched that". The words decide, not the card on screen."""
    client, _ = build(
        "speaker 1: what did she say about storage",
        correction="speaker 1: email marianella a recap of today's lecture",
    )
    first = press(client)
    assert first["card"]["kind"] == "recall_card"

    second = press(client)

    assert second["trace"]["next_kind"] == "new request"
    assert second["trace"]["routed_to"] == "action"
    assert second["card"]["kind"] == "action_proposal"
    assert client.get("/queue").json()["recall"]["live"] is None, "the recall card made way"


class _Episodes:
    """A memory that also answers GET /episodes."""

    def __init__(self, inner, rows):
        self.inner, self.rows, self.asked = inner, rows, []

    def search(self, q):
        return self.inner.search(q)

    def episodes(self, since, until):
        self.asked.append((since, until))
        return self.rows


def test_a_summary_request_is_a_summary_card_with_its_own_title_and_points() -> None:
    from conftest import FakeMemory
    from assistant.action.execution import DryRunExecutor
    rows = [{"start_time": "2026-09-27T09:00:00+00:00", "end_time": "2026-09-27T10:00:00+00:00",
             "apps": ["Code"], "windows": ["press_window.py — thesis"], "said": "make the press wait"}]
    mem = _Episodes(FakeMemory([make_claim()]), rows)
    digest = SpanDigest(found=True, title="Thesis press work", points=["You made the press wait for the words.", "You fixed the banner."])
    llm = FakeLLM({SpanDigest: digest})
    window = RoutingWindow("speaker 1: give me a brief summary of what I did yesterday")

    class NoLive:
        def current(self):
            return None

    client = TestClient(create_app(memory=mem, llm=llm, live_source=NoLive(), registry=registry(),
                                   executor=DryRunExecutor(), similarity_floor=0.0, press_window=window))
    body = client.post("/press", json={"kind": "auto", "render": "json"}).json()

    assert body["trace"]["routed_by"] == "a summary of yesterday (words)"
    assert body["card"]["kind"] == "recall_card" and body["card"]["form"] == "frame"
    assert body["layout"]["title"] == "Thesis press work"
    assert body["layout"]["blocks"][0]["type"] == "bullets" and len(body["layout"]["blocks"][0]["content"]) == 2
    assert mem.asked, "the span was read"
    # The query may be built ahead, beside the reader (2026-09-29, latency);
    # the answer spine itself never runs for a span.
    assert ("T2", "NoveltyVerdict") not in llm.calls and ("T2", "ComposedAnswer") not in llm.calls, "no topic answer for a span"
    assert client.get("/queue").json()["recall"]["layout"]["title"] == "Thesis press work", "the banner gets the same title"


def test_an_email_that_mentions_a_recap_is_still_an_email() -> None:
    client, _ = build("speaker 1: email marianella a recap of today's lecture")
    body = press(client)
    assert body["trace"]["routed_to"] == "action"


# --- "add one more bullet and write inside 32" (2026-09-28) -------------------

def test_an_instruction_about_the_card_is_about_the_card_even_with_no_shared_word() -> None:
    from assistant.pipeline.card_reviser import edits_the_card
    assert edits_the_card("speaker 1: Okay, so please add one more ballot and write inside 32")
    assert edits_the_card("make it shorter") and edits_the_card("remove the last point")
    assert not edits_the_card("what is the exam date")

    class Sampled:
        def __init__(self, replies):
            self.replies = list(replies); self.users = []
            self.t2 = FakeLLM().t2
        def structured(self, tier, system, user, schema, cache_if=None):
            self.users.append(user); return self.replies.pop(0)

    card = RecallCard(intent_id=_intent("x").id, expires_at=Surfaceable.expiry(90), form="frame",
                      text="You worked on the thesis press.\nYou read about world models.")
    shown = {"title": "Thesis and world models", "blocks": [{"type": "bullets", "content": ["You worked on the thesis press.", "You read about world models."]}]}
    from assistant.pipeline.card_reviser import PointsRevision
    llm = Sampled([PointsRevision(related=False),
                   PointsRevision(related=True, points=["- You worked on the thesis press.", "- You read about world models.", "- The number 32 came up."], note="one more point")])
    rev = CardReviser(llm)(card, "summary of yesterday", "speaker 1: Okay, so please add one more ballot and write inside 32", shown=shown)

    assert rev.related is True and rev.text.splitlines() == ["You worked on the thesis press.", "You read about world models.", "The number 32 came up."]
    assert "Points shown" in llm.users[0] and "- You read about world models." in llm.users[0], "the reviser sees the points on screen"
    assert "This request is about the list" in llm.users[1]


def test_a_summary_card_revised_by_an_again_keeps_its_title_and_its_points() -> None:
    from conftest import FakeMemory
    from assistant.action.execution import DryRunExecutor
    rows = [{"start_time": "2026-09-27T09:00:00+00:00", "end_time": "2026-09-27T10:00:00+00:00",
             "apps": ["Code"], "windows": ["thesis"], "said": "make the press wait"}]
    mem = _Episodes(FakeMemory([make_claim()]), rows)
    digest = SpanDigest(found=True, title="Thesis press work", points=["You made the press wait for the words.", "You fixed the banner."])
    from assistant.pipeline.card_reviser import PointsRevision
    revised = PointsRevision(related=True, points=["You made the press wait for the words.", "You fixed the banner.", "32 to 48"], note="one more point")
    llm = FakeLLM({SpanDigest: digest, PointsRevision: revised})
    window = RoutingWindow("speaker 1: give me a brief summary of what I did yesterday",
                           correction="speaker 1: please add one more bullet and write inside 32 to 48")

    class NoLive:
        def current(self):
            return None

    client = TestClient(create_app(memory=mem, llm=llm, live_source=NoLive(), registry=registry(),
                                   executor=DryRunExecutor(), similarity_floor=0.0, press_window=window))
    first = client.post("/press", json={"kind": "auto", "render": "json"}).json()
    assert first["layout"]["title"] == "Thesis press work"

    second = client.post("/press", json={"kind": "auto", "render": "json"}).json()

    assert second["trace"]["next_kind"] == "revision", second["trace"]
    assert second["layout"]["title"] == "Thesis press work", "the title stays"
    assert second["layout"]["blocks"][0]["type"] == "bullets"
    assert second["layout"]["blocks"][0]["content"][-1] == "32 to 48"
    assert len(second["layout"]["blocks"][0]["content"]) == 3


def test_a_summary_request_split_over_two_rows_is_still_a_summary() -> None:
    client, _ = build("speaker 1: okay give me a brief summary\nspeaker 1: of yesterday please")
    body = press(client)
    assert body["trace"]["routed_by"] == "a summary of yesterday (words)"


# --- the request is the person's words (2026-09-28, the 12:27 run) ------------

def test_without_a_reading_every_line_the_person_said_is_read_not_one() -> None:
    """The fallback when the reader gives no verdict: the cue words run on
    everything the person said in the minute, joined; other audio is left
    out and a trailing "Yes." does not hide the request."""
    from assistant.pipeline.press_window import _line
    lines = "\n".join(_line(t) for t in [
        {"text": "more about what i've done yesterday using both points", "device_type": "input"},
        {"text": "Но это был пока я вам не судил.", "device_type": "output"},
        {"text": "Yes.", "device_type": "input"},
    ])
    assert lines.splitlines() == ["you: more about what i've done yesterday using both points",
                                  "heard: Но это был пока я вам не судил.", "you: Yes."]
    client, _ = build(lines)
    body = press(client)
    assert body["trace"]["routed_by"] == "a summary of yesterday (words)", body["trace"]
    assert "Но это" not in body["trace"]["request"]


def test_the_reviser_strips_an_echoed_format_and_reads_numbers_from_the_request() -> None:
    from assistant.pipeline.card_reviser import strip_format
    assert strip_format("title: Action Units and intensity levels\npoints (one per line):\nThere are 48 Action Units.") == "There are 48 Action Units."
    assert strip_format("title: X points (one per line): 48 action units.") == "48 action units."
    assert strip_format("plain\ntext") == "plain\ntext"
    llm = FakeLLM({RecallRevision: RecallRevision(related=True, text="title: Action Units\npoints (one per line):\n" + AU_TEXT.replace("32", "48"))})
    rev = CardReviser(llm)(_au_card(), "how many", "speaker 1: remove 32 and write 48\nspeaker 1: 23D content.",
                           request="remove 32 and write 48")
    assert rev.related is True and rev.text == AU_TEXT.replace("32", "48"), rev.reason


def test_a_new_point_that_is_the_request_itself_is_refused() -> None:
    from assistant.pipeline.card_reviser import check_points
    old = ["You used Claude.", "You watched videos."]
    asked = "okay right now add one more ballot and write 32 inside the content"
    assert check_points(old, old + ["Add one more ballot and write 32 inside the content"], asked) == "a new point is the request, not its content"
    assert check_points(old, old, asked) == "the reply is the old list unchanged"
    assert check_points(old, old + ["You noted the number 23."], asked).startswith("the number said")
    assert check_points(old, old + ["32"], asked) is None


def test_points_that_echo_the_input_narrate_the_request_or_keep_a_removed_number_are_refused() -> None:
    from assistant.pipeline.card_reviser import check_points
    old = ["There are 32 Action Units in total."]
    assert check_points(old, ["There are 32 Action Units in total.", "Request: remove 32 and write 48"], "remove 32 and write 48") \
        == "a point repeats the labels of the input"
    assert check_points(old, ["There are 48 Action Units; 32 were counted before."], "remove 32 and write 48") \
        == "32 was to be removed but is still there"
    assert check_points(old, ["There are 48 Action Units in total."], "remove 32 and write 48") is None
    assert check_points(["You used Claude."], ["You used Claude.", "You added one more bullet and wrote 32."], "add one more bullet with 32") \
        == "a new point is the request, not its content"


def test_the_reviser_thinks_a_little_by_default() -> None:
    reviser = CardReviser(FakeLLM())
    assert reviser.reasoning_effort == "low" and reviser._tier().reasoning_effort == "low"
    assert CardReviser(FakeLLM(), reasoning_effort="")._tier() is not None


def test_a_free_text_revision_is_held_to_the_same_guards() -> None:
    card = _au_card()
    assert check_revision(card, "48 Action Units. you: remove 32 and write 48", None, "remove 32 and write 48") \
        == "a line repeats the labels of the input"
    assert check_revision(card, "There are 48 Action Units, not 32.", None, "remove 32 and write 48") \
        == "32 was to be removed but is still there"
    assert check_revision(card, "There are 48 Action Units in total and five intensity levels", None, "remove 32 and write 48") is None


def test_the_content_of_an_added_point_can_be_read_off_the_request() -> None:
    from assistant.pipeline.card_reviser import PointsRevision, payload_of
    assert payload_of("okay right now add one more ballot and write 32 inside the content") == "32"
    assert payload_of("add a bullet saying the exam is on friday") == "the exam is on friday"
    assert payload_of("add one more bullet") is None

    class Sampled:
        def __init__(self, replies):
            self.replies = list(replies); self.users = []
            self.t2 = FakeLLM().t2
        def structured(self, tier, system, user, schema, cache_if=None):
            self.users.append(user); return self.replies.pop(0)

    old = ["You used Claude.", "You watched videos."]
    narrated = PointsRevision(related=True, points=old + ["You added one more bullet and wrote 32 inside the content."])
    card = RecallCard(intent_id=_intent("x").id, expires_at=Surfaceable.expiry(90), form="frame", text="\n".join(old))
    shown = {"title": "A day", "blocks": [{"type": "bullets", "content": old}]}
    rev = CardReviser(Sampled([narrated, narrated]))(card, "summary", "you: okay right now add one more ballot and write 32 inside the content",
                                                    shown=shown, request="okay right now add one more ballot and write 32 inside the content")
    assert rev.related is True and rev.text.splitlines() == old + ["32"]


def test_an_again_with_only_filler_said_is_a_plain_again() -> None:
    from assistant.app import _only_filler
    assert _only_filler("you: Yes.\nyou: I don't know.")
    assert _only_filler("heard: and then the lecture went on")
    assert not _only_filler("you: Yes.\nyou: make it shorter")
    assert not _only_filler("speaker 1: yes"), "a transcript without who-said-what is not judged"

    client, _ = build("speaker 1: what did she say about storage", correction="you: Yes.\nyou: I don't know.",
                      results=[make_claim(text="the round trip is 80%"), make_claim(text="it uses a flywheel")])
    press(client)
    second = press(client)
    assert second["trace"]["next_kind"] == "next candidate" and second["answer"] == 2


# --- from the live suite's first run (2026-09-28) ------------------------------

def test_write_a_note_is_something_to_do() -> None:
    client, _ = build("speaker 1: write a note that the myo armband uses EMG and IMUs")
    assert press(client)["trace"]["routed_to"] == "action"


def test_a_draft_does_not_carry_the_prompts_labels() -> None:
    from assistant.action.slot_filling import strip_input_labels
    notes = "Request: Create a calendar invite to send it with kerem@x.it\n\nContext: bandwidth in BCIs"
    assert strip_input_labels(notes) == "Context: bandwidth in BCIs"
    assert strip_input_labels("Meet at 10: bring the slides") == "Meet at 10: bring the slides"


def test_an_unrelated_again_is_asked_on_its_own_words() -> None:
    client, _ = build("speaker 1: how many action units are there", correction="speaker 1: what is the bandwidth of speech",
                      results=[make_claim(text=AU_TEXT)], answers={RecallRevision: RecallRevision(related=False)})
    press(client)
    second = press(client)
    assert second["trace"]["next_kind"] == "correction"
    assert second["trace"]["transcript_source"].endswith("as a new question")
    assert "action units" not in second["trace"].get("query_text", "").lower()


def test_a_question_appended_as_a_point_is_the_request_not_content() -> None:
    from assistant.pipeline.card_reviser import check_points
    assert check_points(["32 Action Units"], ["32 Action Units", "what is the bandwidth of speech"], "what is the bandwidth of speech") \
        == "a new point is the request, not its content"
    assert check_points(["You used Claude."], ["You used Claude.", "32"], "add one more bullet and write 32 inside it") is None


def test_a_point_made_of_the_requests_words_is_fine_when_it_is_not_a_question() -> None:
    from assistant.pipeline.card_reviser import check_points, payload_of
    old = ["48 Action Units"]
    assert check_points(old, old + ["There are five intensity levels"], "also add that there are five intensity levels") is None
    assert payload_of("also add that there are five intensity levels") == "there are five intensity levels"


def test_asked_for_shorter_and_it_is_not_is_refused() -> None:
    from assistant.pipeline.card_reviser import check_points
    old = ["Bandwidth is information in bits per second.", "Speech is about 39 bps."]
    assert check_points(old, ["Bandwidth is information in bits per second, across modalities.", "Speech is about 39 bps."], "make it shorter") \
        == "asked for shorter, and it is not"
    assert check_points(old, ["Bandwidth: bits per second; speech ~39."], "make it shorter") is None
    assert check_revision(_au_card(), AU_TEXT + " In total.", None, "make it shorter") == "asked for shorter, and it is not"


def test_a_question_that_could_not_be_fitted_into_the_card_is_a_new_question() -> None:
    client, _ = build("speaker 1: how many action units are there", correction="speaker 1: what is the bandwidth of speech",
                      results=[make_claim(text=AU_TEXT)],
                      answers={RecallRevision: RecallRevision(related=True, text=AU_TEXT + " What is the bandwidth of speech?")})
    press(client)
    second = press(client)
    assert second["trace"]["next_kind"] == "correction"
    assert second["trace"]["transcript_source"].endswith("as a new question")


def test_a_revised_card_keeps_the_shape_it_was_shown_in() -> None:
    from assistant.pipeline.card_layout import CardLayout as _CL, LayoutBlock as _LB, LayoutResult as _LR
    shorter_text = "48 Action Units; five intensity levels."
    client, _ = build("speaker 1: how many action units are there", correction="speaker 1: make it shorter",
                      results=[make_claim(text=AU_TEXT)],
                      answers={RecallRevision: RecallRevision(related=True, text=shorter_text),
                               _CL: _CL(title="Action Units and intensity levels", blocks=[_LB(type="text", content=[AU_TEXT])])})
    first = client.post("/press", json={"kind": "auto", "render": "json"}).json()
    second = client.post("/press", json={"kind": "auto", "render": "json"}).json()
    assert second["trace"]["next_kind"] == "revision"
    assert second["layout"]["title"] == first["layout"]["title"]
    assert second["layout"]["blocks"] == [{"type": "text", "content": [shorter_text]}], "no layout call re-shapes it"


def test_an_added_point_keeps_the_old_ones_and_invents_nothing() -> None:
    from assistant.pipeline.card_reviser import check_points
    old = ["You used Claude.", "You watched videos.", "You opened code files."]
    add = "okay right now add one more ballot and write 32 inside the content"
    assert check_points(old, ["You used Claude.", "You watched videos.", "32"], add) == "asked to add, and an old point was changed or dropped"
    assert check_points(old, old + ["Added 32 to content."], add) == "a new point is the request, not its content"
    assert check_points(["There are 32 Action Units in total."],
                        ["There are 32 Action Units in total.", "Bandwidth of speech: roughly 300 Hz to 3.4 kHz (narrowband telephony)."],
                        "what is the bandwidth of speech") == "a new point holds what neither the card nor the request says"
    assert check_points(old, old + ["32"], add) is None
    assert check_points(["48 Action Units"], ["48 Action Units", "There are five intensity levels"], "also add that there are five intensity levels") is None



# --- recipients nobody named (2026-09-28) --------------------------------------

def test_a_recipient_nobody_named_is_never_on_a_draft() -> None:
    from assistant.action.skills import CalendarEvent
    from assistant.action.slot_filling import ground_addresses
    said = "Create a calendar invite to send it with kerem tanyeli brimtech.com.tr"
    ev = CalendarEvent(title="Invite", attendees=["kerem.tanyeli@brimtech.com.tr", "Claude@yourdomain.tld"], notes="Bandwidth")
    out, dropped = ground_addresses(ev, said)
    assert out.attendees == ["kerem.tanyeli@brimtech.com.tr"], "the whispered address counts; the invented one does not"
    assert dropped == ["Claude@yourdomain.tld"]

    ev = CalendarEvent(title="Review", attendees=["mattias.grecchi@campus.example"], notes="")
    out, _ = ground_addresses(ev, "invite mattias to the review")
    # Taken out, and nothing written in its place (2026-09-29): putting the
    # name in the notes is the model's to do, asked by `problems`.
    assert out.attendees == [] and not out.notes

    ev = CalendarEvent(title="Review", attendees=["mirna@campus.example"])
    out, _ = ground_addresses(ev, "invite mirna to the review\n- Mirna Sartori's address is mirna@campus.example")
    assert out.attendees == ["mirna@campus.example"], "an address a remembered claim holds is kept"

    mail = EmailDraft(to=["someone@example.com"], subject="x", body="y")
    assert ground_addresses(mail, "email someone about it")[0].to == [], "a template address is never kept"


def test_a_question_press_searches_once_ahead_of_the_reading() -> None:
    """2026-09-29, latency: the search runs beside the Request reader and the
    spine uses it -- memory is asked once, not twice."""
    from assistant.pipeline.request_reader import RequestReading
    client, _ = build("you: what was the round trip figure",
                      answers={RequestReading: RequestReading(kind="ask", request="what was the round trip figure")})
    memory = client.app.state.memory
    body = press(client)
    assert body["trace"]["searched_ahead"] is True
    assert body["card"]["kind"] == "recall_card"
    assert len(memory.queries) == 1, [q.text for q in memory.queries]
