"""P2, after the meeting (`extensions/after_meeting.py`), end to end: cards
nobody asked for, prepared during a call, are held and released at its end,
in order. The call is the host signal `call_active`, reported through
`POST /initiative/signals` as the Mac's reporter would.
"""

from __future__ import annotations

from datetime import datetime

from harness import ASKED_TO_RECALL, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, Rig, build, recall, send

ANDREA = "send Andrea Moretti the incident summary by Tuesday"


def the_app(monkeypatch, **kw) -> Rig:
    return build(monkeypatch, extensions="extensions.after_meeting", policies="after_meeting", **kw)


def call(rig: Rig, on: bool) -> dict:
    reported = rig.client.post("/initiative/signals", json={"call_active": on})
    assert reported.status_code == 200 and reported.json()["signals"]["call_active"] is on
    return reported.json()


def three_cards_during_a_call(rig: Rig) -> list:
    """A draft, an answer and a second draft, made ten minutes apart while a
    call is on; the call is still on a quarter of an hour after the last."""
    call(rig, True)
    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action: offered")
    rig.clock.passes(minutes=10)
    assert rig.heard(ASKED_TO_RECALL, recall()).startswith("offer_recall: offered")
    rig.clock.passes(minutes=10)
    assert rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA)).startswith("offer_action: offered")
    rig.clock.passes(minutes=15)
    cards = rig.waiting_cards()
    assert [getattr(c, "component", None) or c.kind for c in cards] == ["EmailDraft", "recall_card", "EmailDraft"]
    return cards


def skip(rig: Rig, card: dict) -> None:
    rig.client.post("/dismiss", json={"surface_id": card["id"], "reason": "skip"})


def test_cards_prepared_during_a_call_are_held(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    cards = three_cards_during_a_call(rig)

    assert rig.live() is None and rig.waiting() == 3 and rig.expired() == [], "all three made, none shown, none expired after 35 minutes"
    state = rig.initiative()
    assert state["policies"] == ["study_hold", "after_meeting", "pause"] and (state["held"], state["key_releasable"]) == (3, 0)
    assert rig.client.post("/queue/release").json() == {"card": None}, "a key does not bring them up during the call"
    assert len(cards) == 3


def test_they_are_released_at_its_end_in_order_as_made(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    made = [card.model_dump(mode="json") for card in three_cards_during_a_call(rig)]
    calls, searches = rig.asked_so_far()

    assert call(rig, False)["held"] == 0
    shown = []
    for _ in made:
        live = rig.live()
        assert live is not None, "one at a time, the next when the one before leaves the screen"
        shown.append(live)
        rig.clock.passes(seconds=20)
        skip(rig, live)

    assert [card["id"] for card in shown] == [card["id"] for card in made], "in the order they were made, across answers and drafts"
    for was, now in zip(made, shown):
        assert {k: v for k, v in now.items() if k != "expires_at"} == {k: v for k, v in was.items() if k != "expires_at"}, "as it was made"
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"
    assert rig.live() is None and rig.waiting() == 0 and rig.expired() == []


def test_the_first_is_shown_with_a_fresh_lifetime_and_can_be_approved(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    first = three_cards_during_a_call(rig)[0].model_dump(mode="json")
    lifetime = datetime.fromisoformat(first["expires_at"]) - datetime.fromisoformat(first["created_at"])

    call(rig, False)
    live = rig.live()

    assert live["id"] == first["id"] and datetime.fromisoformat(live["expires_at"]) == rig.clock.at + lifetime
    out = rig.client.post("/confirm", json={"proposal_id": live["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved"


def test_someone_talking_all_through_the_call_does_not_let_a_held_card_expire(monkeypatch) -> None:
    """The built-in pause would hold the card too, without keeping it alive:
    this policy is asked before it."""
    rig = the_app(monkeypatch, quiet_seconds=4.0)
    call(rig, True)
    rig.heard(ASKED_TO_SEND, send())
    (card,) = rig.waiting_cards()

    for _ in range(40):   # twenty minutes in which nobody pauses for four seconds
        rig.clock.passes(seconds=29)
        rig.someone_speaks()
        rig.clock.passes(seconds=1)
        assert rig.live() is None and rig.waiting() == 1
    assert rig.expired() == []

    call(rig, False)
    assert rig.live() is None, "the call ended while someone was still talking: the built-in pause holds it now"
    rig.clock.passes(seconds=5)
    assert rig.live()["id"] == str(card.id), "and lets it out at the first pause"


def test_what_the_person_asks_for_during_the_call_is_answered_at_once(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    call(rig, True)
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
    assert rig.live() is None and rig.waiting() == 1
    rig.model.answers[type(EMAIL)] = EMAIL   # what the model writes for the request below

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True and body["trace"].get("read") != "held"
    assert rig.live()["id"] == body["card"]["id"] and rig.waiting() == 1, "the unasked one still waits for the end"


def test_with_no_call_reported_nothing_is_held(monkeypatch) -> None:
    rig = the_app(monkeypatch)

    rig.heard(ASKED_TO_SEND, send())
    assert rig.live() is not None and "call_active" not in rig.initiative()["signals"]


def test_a_card_behind_the_first_has_one_lifetime_from_the_end_of_the_call(monkeypatch) -> None:
    """What the frozen queue does after the release, written down: a kept
    card's lifetime starts again once, when the hold ends, not when it is
    shown. The answer behind the first draft lives 90 s from the end of the
    call: decided later than that, the draft is followed by the second draft
    and the answer has expired unseen."""
    rig = the_app(monkeypatch)
    first, answer, second = three_cards_during_a_call(rig)
    call(rig, False)
    live = rig.live()
    assert live["id"] == str(first.id)

    rig.clock.passes(seconds=120)   # two minutes with the first draft
    skip(rig, live)

    assert rig.live()["id"] == str(second.id) and rig.expired() == [str(answer.id)]
