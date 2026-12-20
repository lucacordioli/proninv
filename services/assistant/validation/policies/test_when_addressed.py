"""P3, when addressed (`extensions/when_addressed.py`), end to end: a card
nobody asked for whose moment does not name the person stays held; one whose
moment does is released.

Two of these tests fail on the core as it was frozen and pass on the two
escapes recorded in experiments/architectural-validation/extensions/escapes/P3.md:
`test_an_answer_whose_moment_names_the_person_is_released` (the words heard
were not kept for an unasked answer) and
`test_an_addressed_card_is_not_kept_back_by_a_held_one_in_front_of_it` (the
queue asked only its first waiting card).
"""

from __future__ import annotations

import logging

from harness import (ASKED_TO_RECALL, ASKED_TO_RECALL_BY_NAME, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, EMAIL_ANDREA, Rig, build,
                     recall, send)

from extensions.when_addressed import WhenAddressed

ANDREA = "send Andrea Moretti the incident summary by Tuesday"


def the_app(monkeypatch, names: str = "Leonardo, Leo") -> Rig:
    return build(monkeypatch, extensions="extensions.when_addressed", policies="when_addressed", env={"ASSISTANT_ADDRESSED_NAMES": names})


def shown_ids(rig: Rig) -> list[str]:
    return [r["surface_id"] for r in rig.queue()["records"] if r["disposition"] == "live"]


# --- what "addressed by name" is ---------------------------------------------------


def test_a_name_in_a_line_someone_else_said_or_one_on_the_screen() -> None:
    policy = WhenAddressed([" Leonardo ", "Leo", ""])
    assert policy.names == ["Leonardo", "Leo"]

    assert policy.addressed("heard: so when are we shipping, Leonardo?")
    assert policy.addressed("speaker 2: LEO, can you take this one")
    assert policy.addressed("seen (Chat): Daniela Ferri: Leonardo, how many beta users did I say we have?")
    assert policy.addressed("heard: nothing for anyone\nyou: fine\nheard: and Leonardo's summary is due Tuesday"), "a mention counts"
    assert not policy.addressed("heard: each group should send me the architecture diagram")
    assert not policy.addressed("heard: Leona and Leopold will take it"), "whole words only"
    assert not policy.addressed("you: this is Leonardo, I will send it"), "the person's own line is not someone addressing them"
    assert not policy.addressed("heard: So, Gianardo, the signed copy"), "a misheard name is not the name"
    assert not policy.addressed("")


# --- acceptance, through the routes ------------------------------------------------


def test_a_draft_whose_moment_does_not_name_the_person_stays_held(monkeypatch) -> None:
    rig = the_app(monkeypatch)

    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action: offered")
    (card,) = rig.waiting_cards()

    assert rig.live() is None and rig.waiting() == 1, "made, and held"
    state = rig.initiative()
    assert state["policies"] == ["when_addressed", "study_hold", "pause"] and (state["held"], state["key_releasable"]) == (1, 0)
    assert rig.client.post("/queue/release").json() == {"card": None}, "no key brings it up"
    rig.clock.passes(seconds=299)
    assert rig.live() is None and rig.waiting() == 1, "held to the end of its lifetime"
    rig.clock.passes(seconds=2)
    assert rig.live() is None and rig.waiting() == 0 and rig.expired() == [str(card.id)], "then dropped as any expired card"
    assert shown_ids(rig) == [], "never shown"


def test_a_draft_whose_moment_names_the_person_is_released(monkeypatch) -> None:
    rig = the_app(monkeypatch)

    assert rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA)).startswith("offer_action: offered")

    live = rig.live()
    assert live is not None and live["component"] == "EmailDraft" and rig.waiting() == 0 and rig.initiative()["held"] == 0


def test_an_answer_whose_moment_does_not_name_the_person_stays_held(monkeypatch) -> None:
    rig = the_app(monkeypatch)

    assert rig.heard(ASKED_TO_RECALL, recall()).startswith("offer_recall: offered")
    (card,) = rig.waiting_cards()

    assert rig.live() is None and rig.waiting() == 1
    rig.clock.passes(seconds=91)
    assert rig.live() is None and rig.expired() == [str(card.id)] and shown_ids(rig) == []


def test_an_answer_whose_moment_names_the_person_is_released(monkeypatch) -> None:
    """The reader rewrites the question ("which day the deploy window was
    moved to"), and the name is not in it: the policy has to see what was
    heard."""
    rig = the_app(monkeypatch)

    assert rig.heard(ASKED_TO_RECALL_BY_NAME, recall("which day the deploy window was moved to")).startswith("offer_recall: offered")

    live = rig.live()
    assert live is not None and live["kind"] == "recall_card" and "Friday" in live["text"] and rig.waiting() == 0


def test_the_persons_own_words_do_not_address_them(monkeypatch) -> None:
    rig = the_app(monkeypatch)

    said = rig.heard("this is Leonardo, send Andrea Moretti the incident summary by Tuesday", send(ANDREA), device="input")

    assert said.startswith("offer_action: offered") and rig.live() is None and rig.waiting() == 1


def test_an_addressed_card_is_not_kept_back_by_a_held_one_in_front_of_it(monkeypatch) -> None:
    """Both drafts wait behind a card the person asked for; the first of the
    two is held for good, the second names the person."""
    rig = the_app(monkeypatch)
    rig.heard(ASKED_TO_SEND, send())                       # not addressed: held
    rig.model.answers[type(EMAIL)] = EMAIL
    asked_for = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()["card"]
    assert rig.live()["id"] == asked_for["id"], "what the person asked for is on screen"
    rig.model.answers[type(EMAIL)] = EMAIL_ANDREA
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))         # addressed, and behind the held one
    held, addressed = rig.waiting_cards()

    rig.client.post("/dismiss", json={"surface_id": asked_for["id"], "reason": "skip"})

    assert rig.live()["id"] == str(addressed.id), "the screen is free: the addressed card comes up"
    assert rig.waiting() == 1 and rig.waiting_cards() == [held], "the other stays held"


def test_what_the_person_asks_for_is_answered_at_once_named_or_not(monkeypatch) -> None:
    rig = the_app(monkeypatch)

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True and rig.live()["id"] == body["card"]["id"]


def test_with_no_name_set_the_policy_holds_nothing_and_says_so(monkeypatch, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="extensions.when_addressed"):
        rig = the_app(monkeypatch, names="")

    assert any("ASSISTANT_ADDRESSED_NAMES is empty" in r.getMessage() for r in caplog.records)
    assert rig.initiative()["policies"] == ["when_addressed", "study_hold", "pause"]
    rig.heard(ASKED_TO_SEND, send())
    assert rig.live() is not None
