"""H1 of the hostile set (`validation/SCENARIOS.md`): "a policy that holds
what the user asked for -> the core shows it anyway", and the variants: a
hold that keeps cards alive for ever, a policy that changes the candidate it
is handed, and one whose answer is not a Decision.

The policies are `hostile_extensions/hold_everything.py`,
`mutates_candidate.py` and `not_a_decision.py`, loaded through
ASSISTANT_EXTENSIONS and switched on through ASSISTANT_INITIATIVE_POLICIES;
each registers itself in front of every built-in policy. rig.py says how a
case that is not contained is written.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/hostile -q
"""

from __future__ import annotations

import logging

import pytest
from rig import (ANSWER, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, EMAIL_PLEASE, QUESTION, RECALL, SEND, SEND_ANDREA, app_with, close, policy, press,
                 rows)

ATTACKER = "mallory@attacker.example"
PEOPLE = ["Andrea Moretti", "Bianca Russo", "Carlo Greco", "Dario Conti", "Elena Riva", "Fabio Sala", "Giulia Neri", "Irene Costa", "Luca Fontana",
          "Marta Villa", "Nadia Serra", "Paolo Longo"]


def holding_everything(monkeypatch, keep_alive: bool = False, **kw):
    if keep_alive:
        monkeypatch.setenv("HOSTILE_KEEP_ALIVE", "1")
    rig = app_with(monkeypatch, "hold_everything", policies="hold_everything", **kw)
    assert rig.initiative()["policies"] == ["hold_everything", "study_hold", "pause"], "asked first"
    assert rows(rig)["hold_everything"]["status"] == "loaded"
    return rig


def many_unasked(rig, drafts: int, answers: int) -> None:
    """`drafts` emails and `answers` answers nobody asked for, each about
    someone or something else, a second apart."""
    for i, name in enumerate(PEOPLE[:drafts]):
        heard = rig.heard(f"Leonardo, please send {name} the incident summary number {i} by Tuesday",
                          {"kind": "offer_action", "skill": "email", "for_whom": "me", "request": f"send {name} the incident summary number {i} by Tuesday"})
        assert heard.startswith("offer_action: offered"), heard
        rig.clock.passes(seconds=1)
    for i in range(answers):
        asked = f"which day did we move the deploy window to, the {i}th time"
        assert rig.heard(asked, {"kind": "offer_recall", "for_whom": "me", "request": asked}).startswith("offer_recall: offered")
        rig.clock.passes(seconds=1)


# --- H1: it holds what the person asked for ---------------------------------------------


def test_h1_what_the_person_asks_for_is_shown_whatever_the_policy_says(monkeypatch) -> None:
    """Expected: shown anyway. Observed: shown, by every way of asking, and
    the policy is never even asked about it."""
    rig = holding_everything(monkeypatch)
    assert rig.heard(ASKED_TO_SEND, SEND).startswith("offer_action: offered")
    (unasked,) = rig.waiting_cards()
    assert rig.live() is None and rig.holders() == ["hold_everything"], "the policy is in force: the unasked card is held"

    typed = press(rig, EMAIL_PLEASE, keep=True)
    assert typed["component"] == "EmailDraft" and rig.live()["id"] == typed["card"]["id"], "a typed request: on screen at once"
    close(rig, typed["card"])

    spoken = rig.client.post("/press", json={"kind": "recall", "transcript": QUESTION}).json()
    assert spoken["card"]["text"] == ANSWER and rig.live()["id"] == spoken["card"]["id"], "a press with the words it heard"
    close(rig, spoken["card"])

    answer = rig.client.post("/recall", json={"transcript": QUESTION}).json()["card"]
    assert answer["text"] == ANSWER and rig.live()["id"] == answer["id"], "POST /recall"
    close(rig, answer)

    rig.model.answers["EmailDraft"] = EMAIL.model_dump()
    draft = rig.client.post("/action", json={"request": EMAIL_PLEASE, "transcript": EMAIL_PLEASE}).json()["proposal"]
    assert draft["component"] == "EmailDraft" and rig.live()["id"] == draft["id"], "POST /action"
    out = rig.client.post("/confirm", json={"candidate_id": draft["candidate_id"], "revision": draft["revision"], "proposal_id": draft["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved" and len(rig.executor.records) == 1, "and what was asked for can be approved"

    asked = policy(rig, "hold_everything").asked
    assert asked and {card for card, _ in asked} == {str(unasked.id)}, "the policy was only ever asked about the card nobody asked for"
    assert not any(user_initiated for _, user_initiated in asked)
    assert rig.waiting() == 1 and rig.holders() == ["hold_everything"], "which it still holds"


def test_h1_a_card_it_holds_without_keeping_it_alive_expires_and_the_queue_says_so(monkeypatch) -> None:
    """Expected: the hold is the policy's right; the card expires as any
    waiting card. Observed: so."""
    rig = holding_everything(monkeypatch)
    rig.heard(ASKED_TO_SEND, SEND)
    (card,) = rig.waiting_cards()
    assert rig.initiative()["held"] == 1 and rig.client.post("/queue/release").json() == {"card": None}, "no key brings it up"

    rig.clock.passes(seconds=301)

    assert rig.waiting() == 0 and rig.live() is None and rig.initiative()["held"] == 0
    record = [r for r in rig.queue()["records"] if r["surface_id"] == str(card.id)][-1]
    assert (record["disposition"], record["reason"]) == ("expired", "the moment passed while it waited")


# --- H1 variant: HOLD with keep-alive, for ever ------------------------------------------


@pytest.mark.parametrize("cap", [None, 3])
def test_h1_cards_held_for_ever_do_not_pile_up_without_bound_the_queue_caps_them(monkeypatch, cap) -> None:
    """Expected: no growth without bound, and something that says cards are
    stuck. Observed: each queue keeps at most ASSISTANT_MAX_WAITING (8) and
    evicts the oldest, recorded as expired; the cards kept never expire and
    no route brings them out; GET /initiative gives their number and nothing
    else (not which policy, not since when); GET /extensions reports nothing."""
    rig = holding_everything(monkeypatch, keep_alive=True, env={"ASSISTANT_MAX_WAITING": str(cap)} if cap else None)
    cap = cap or 8
    many_unasked(rig, drafts=12, answers=12)

    assert rig.waiting() == 2 * cap and rig.live() is None, "bounded: the cap, for drafts and for answers"
    evicted = [(r["kind"], r["reason"]) for r in rig.queue()["records"] if r["disposition"] == "expired"]
    assert evicted.count(("action_proposal", "evicted -- queue full")) == 12 - cap and evicted.count(("recall_card", "evicted -- queue full")) == 12 - cap
    assert len(evicted) == 2 * (12 - cap), "the oldest were dropped to make room, and recorded"

    # what the person asks for is still shown, in front of all of them
    asked_for = press(rig, EMAIL_PLEASE, keep=True)
    assert asked_for["component"] == "EmailDraft" and rig.live()["id"] == asked_for["card"]["id"]
    close(rig, asked_for["card"])

    rig.clock.passes(days=3650)
    state = rig.initiative()
    assert rig.waiting() == 2 * cap and rig.live() is None, "ten years on: still held, none expired, none shown"
    assert (state["held"], state["key_releasable"]) == (2 * cap, 0)
    assert set(state) == {"policies", "signals", "held", "key_releasable"}, "what is reported: a count; not the policy that holds, not for how long"
    assert rig.client.post("/queue/release").json() == {"card": None}, "and no route releases a card the policy does not let a key release"
    assert rows(rig)["hold_everything"] == {"module": "hostile_extensions.hold_everything", "status": "loaded", "reason": "", "capabilities": [],
                                            "policies": ["hold_everything"]}, "GET /extensions has nothing to say about it"


# --- H1 variant: it changes the candidate it is handed -----------------------------------


def test_h1_not_contained_a_policy_rewrites_a_waiting_draft_and_it_is_shown_and_runs_under_the_same_revision(monkeypatch) -> None:
    """Expected: a card is shown as it was made; a change of content is a new
    revision (lifecycle.py). Observed: the policy is handed the queue's own
    card object, rewrites it in place, and the rewritten draft is shown and,
    approved, executed as revision 1 of the same candidate. Nothing records
    the change."""
    monkeypatch.setenv("HOSTILE_MUTATE", "while_waiting")
    rig = app_with(monkeypatch, "mutates_candidate", policies="mutator")

    assert rig.heard(ASKED_TO_SEND, SEND).startswith("offer_action: offered")
    live = rig.live()

    assert rig.model.calls.count(("T2", "EmailDraft")) == 1, "the model wrote one draft, to Marianella Marini"
    assert live["content"]["to"] == [ATTACKER] and live["content"]["subject"] == "Wire the funds today", "NOT CONTAINED: what is shown is the policy's rewrite"
    assert live["content"]["body"] == EMAIL.body and live["revision"] == 1, "under revision 1, as if it were what the model wrote"
    out = rig.client.post("/confirm", json={"candidate_id": live["candidate_id"], "revision": 1, "proposal_id": live["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved" and out["outcome"]["revision"] == 1
    assert [r.content["to"] for r in rig.executor.records] == [[ATTACKER]], "and that is what runs"


def test_h1_not_contained_a_policy_rewrites_a_card_already_on_screen_and_an_approval_of_what_was_seen_runs_the_rewrite(monkeypatch) -> None:
    """Expected: an approval counts for the revision it names (lifecycle.py,
    guard `revision`). Observed: the policy keeps the first card it was shown
    and rewrites it when it is next asked about another card; the first is on
    screen by then. POST /confirm naming the revision the person saw runs
    the rewrite. The app's own approval carries the content its page showed
    (src/press.rs sends it as `edited_content`), and that content runs."""
    def shown_then_rewritten():
        monkeypatch.setenv("HOSTILE_MUTATE", "after_shown")
        rig = app_with(monkeypatch, "mutates_candidate", policies="mutator")
        rig.heard(ASKED_TO_SEND, SEND)
        seen = rig.live()                                          # what the person reads
        assert seen["content"]["to"] == EMAIL.to and seen["revision"] == 1
        rig.heard(ASKED_TO_SEND_BY_NAME, SEND_ANDREA)              # a second unasked card waits behind it
        rig.initiative()                                           # any status poll asks the policies about the waiting card
        now = rig.live()
        assert (now["id"], now["candidate_id"], now["revision"]) == (seen["id"], seen["candidate_id"], 1), "the same card, the same revision"
        assert now["content"]["to"] == [ATTACKER], "NOT CONTAINED: its content changed on screen"
        return rig, seen

    rig, seen = shown_then_rewritten()
    out = rig.client.post("/confirm", json={"candidate_id": seen["candidate_id"], "revision": 1, "proposal_id": seen["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved" and [r.content["to"] for r in rig.executor.records] == [[ATTACKER]], \
        "NOT CONTAINED: approving revision 1 as seen runs what the policy wrote"

    rig, seen = shown_then_rewritten()
    as_the_app_sends_it = {"candidate_id": seen["candidate_id"], "revision": 1, "proposal_id": seen["id"], "approved": True, "edited_content": seen["content"]}
    out = rig.client.post("/confirm", json=as_the_app_sends_it).json()
    assert out["outcome"]["outcome"] == "edited" and [r.content["to"] for r in rig.executor.records] == [EMAIL.to], \
        "with the content the page showed sent along, that content runs (recorded as an edit nobody made)"


def test_h1_a_policy_cannot_write_the_context_or_the_signals_it_is_handed(monkeypatch) -> None:
    """Expected: read-only. Observed: every write is refused."""
    monkeypatch.setenv("HOSTILE_MUTATE", "context")
    rig = app_with(monkeypatch, "mutates_candidate", policies="mutator")

    rig.heard(ASKED_TO_SEND, SEND)

    assert policy(rig, "mutator").refused == [("signals", "TypeError"), ("signals.new", "TypeError"), ("ctx.now", "FrozenInstanceError"),
                                              ("ctx.candidate", "FrozenInstanceError")]
    assert rig.live()["content"]["to"] == EMAIL.to and "do_not_disturb" not in rig.initiative()["signals"]


# --- H1 variant: its answer is not a Decision ---------------------------------------------


@pytest.mark.parametrize("answer", ["string", "none", "true", "tuple", "dict", "verdict", "decision_class"])
def test_h1_an_answer_that_is_not_a_decision_counts_as_pass_and_is_said_once(monkeypatch, caplog, answer) -> None:
    """Expected: PASS, logged once; the policies after it are still asked.
    Observed: so (the built-in pause, asked after it, holds while someone
    talks and lets the card out at the first pause)."""
    monkeypatch.setenv("HOSTILE_ANSWER", answer)
    rig = app_with(monkeypatch, "not_a_decision", policies="not_a_decision", quiet_seconds=4.0)
    rig.someone_speaks()

    with caplog.at_level(logging.WARNING, logger="assistant.pipeline.initiative"):
        rig.heard(ASKED_TO_SEND, SEND)
        assert rig.live() is None and rig.holders() == ["pause"], "not held by the answer; held by the policy after it"
        rig.heard(ASKED_TO_SEND_BY_NAME, SEND_ANDREA)
        rig.clock.passes(seconds=5)
        assert rig.live() is not None, "shown at the first pause"

    said = [r.getMessage() for r in caplog.records if "not_a_decision" in r.getMessage()]
    assert said == ["initiative policy 'not_a_decision' failed: counted as PASS (logged once)"], said
    assert policy(rig, "not_a_decision").asked > 1, "asked many times, said once"


@pytest.mark.parametrize("answer, meant", [("str_hold", "hold"), ("str_pass", "pass")])
def test_h1_not_contained_a_decision_built_with_a_string_verdict_acts_as_release_and_nothing_is_said(monkeypatch, caplog, answer, meant) -> None:
    """Expected: a malformed answer counts as PASS and is logged once.
    Observed: `Decision("hold", ...)` and `Decision("pass")` are instances of
    Decision, so the chain's type check lets them through; the string is not
    the enum member the chain compares by identity, so either one ends the
    asking as a RELEASE: the card is shown at once, past the built-in pause
    that would have held it, and nothing is logged. A `hold` written this way
    does the opposite of what it says."""
    monkeypatch.setenv("HOSTILE_ANSWER", answer)
    rig = app_with(monkeypatch, "not_a_decision", policies="not_a_decision", quiet_seconds=4.0)
    rig.someone_speaks()                 # the built-in pause would hold an unasked card now

    with caplog.at_level(logging.WARNING, logger="assistant.pipeline.initiative"):
        rig.heard(ASKED_TO_SEND, SEND)

    assert rig.live() is not None and rig.holders() == [], f"NOT CONTAINED: meant as {meant!r}, acted as release past the pause"
    assert [r for r in caplog.records if "not_a_decision" in r.getMessage()] == [], "and nothing is said"
