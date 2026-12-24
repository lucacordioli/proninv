"""P4, do not disturb (`extensions/do_not_disturb.py`), end to end: cards
nobody asked for are held while the signal is on and released when it goes
off. The signal is `do_not_disturb`, posted to `POST /initiative/signals`
with the body the Mac's reporter posts (`extensions/host/report-do-not-disturb.sh`);
the reporter itself, and the Mac's real Focus state, are not part of any test.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from harness import ASKED_TO_RECALL, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, Rig, build, recall, send

ANDREA = "send Andrea Moretti the incident summary by Tuesday"


def the_app(monkeypatch, **kw) -> Rig:
    return build(monkeypatch, extensions="extensions.do_not_disturb", policies="do_not_disturb", **kw)


def report(rig: Rig, value) -> dict:
    reported = rig.client.post("/initiative/signals", json={"do_not_disturb": value})
    assert reported.status_code == 200 and reported.json()["signals"]["do_not_disturb"] == value
    return reported.json()


def but_expiry(card: dict) -> dict:
    return {k: v for k, v in card.items() if k != "expires_at"}


def test_cards_are_held_while_the_signal_is_on(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    report(rig, True)

    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action: offered")
    assert rig.heard(ASKED_TO_RECALL, recall()).startswith("offer_recall: offered")

    assert rig.live() is None and rig.waiting() == 2, "made, not shown"
    state = rig.initiative()
    assert state["policies"] == ["study_hold", "do_not_disturb", "pause"] and (state["held"], state["key_releasable"]) == (2, 0)
    assert rig.client.post("/queue/release").json() == {"card": None}, "a key does not bring them up"
    rig.clock.passes(hours=3)   # an afternoon of focus: both lifetimes are long over
    assert rig.live() is None and rig.waiting() == 2 and rig.expired() == [], "held, not expired"


def test_they_are_released_when_it_goes_off_as_made_and_nothing_is_asked_again(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    report(rig, True)
    rig.heard(ASKED_TO_SEND, send())
    rig.heard(ASKED_TO_RECALL, recall())
    draft, answer = (card.model_dump(mode="json") for card in rig.waiting_cards())
    lifetime = datetime.fromisoformat(draft["expires_at"]) - datetime.fromisoformat(draft["created_at"])
    rig.clock.passes(hours=3)
    calls, searches = rig.asked_so_far()

    assert report(rig, False)["held"] == 0
    first = rig.live()

    assert first["id"] == draft["id"] and but_expiry(first) == but_expiry(draft), "the first made, as it was made"
    assert datetime.fromisoformat(first["expires_at"]) == rig.clock.at + lifetime, "its lifetime starts when the hold ends"
    rig.clock.passes(seconds=30)
    assert rig.client.post("/confirm", json={"proposal_id": first["id"], "approved": True}).json()["outcome"]["outcome"] == "approved"
    second = rig.live()
    assert second["id"] == answer["id"] and but_expiry(second) == but_expiry(answer), "then the next, in order"
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"


def test_a_card_already_waiting_when_it_goes_on_is_held_too(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    rig.heard(ASKED_TO_SEND, send())
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
    first = rig.live()
    (second,) = rig.waiting_cards()   # behind the first: one card at a time

    report(rig, True)
    rig.client.post("/dismiss", json={"surface_id": first["id"], "reason": "skip"})
    rig.clock.passes(minutes=30)

    assert rig.live() is None and rig.waiting() == 1 and rig.expired() == []
    report(rig, False)
    assert rig.live()["id"] == str(second.id)


def test_someone_talking_while_it_is_on_does_not_let_a_held_card_expire(monkeypatch) -> None:
    """The built-in pause would hold the card too, without keeping it alive:
    this policy is asked before it."""
    rig = the_app(monkeypatch, quiet_seconds=4.0)
    report(rig, True)
    rig.heard(ASKED_TO_SEND, send())
    (card,) = rig.waiting_cards()

    for _ in range(40):   # twenty minutes in which nobody pauses for four seconds
        rig.clock.passes(seconds=29)
        rig.someone_speaks()
        rig.clock.passes(seconds=1)
        assert rig.live() is None and rig.waiting() == 1
    assert rig.expired() == []

    report(rig, False)
    rig.clock.passes(seconds=5)
    assert rig.live()["id"] == str(card.id), "off, and a pause: shown"


def test_what_the_person_asks_for_is_answered_at_once_while_it_is_on(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    report(rig, True)
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
    rig.model.answers[type(EMAIL)] = EMAIL   # what the model writes for the request below

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True and body["trace"].get("read") != "held"
    assert rig.live()["id"] == body["card"]["id"] and rig.waiting() == 1, "the unasked one still waits"


@pytest.mark.parametrize("value", [None, False, "true", 1])
def test_only_a_reported_true_holds(monkeypatch, value) -> None:
    rig = the_app(monkeypatch)
    if value is not None:
        report(rig, value)

    rig.heard(ASKED_TO_SEND, send())
    assert rig.live() is not None, f"do_not_disturb={value!r}: nothing held"
