"""The five policies in one chain (P1 to P5 together): they do not break each
other, each one's hold is the one that shows when it is the reason, and a card
the person asked for is shown at once whatever all five would say.

The order, as ASSISTANT_INITIATIVE_POLICIES lists them and their own
`before=` places them:

    when_addressed, time_window, study_hold, do_not_disturb, after_meeting, defer, pause

`when_addressed` first: a card it will never let through is not kept alive by
the others. `defer` last of the five: at its deadline it releases past
whatever is asked after it, so the ones that must hold longer come before it.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from harness import ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, EMAIL_ANDREA, Clock, Rig, build, send

ANDREA = "send Andrea Moretti the incident summary by Tuesday"
EXTENSIONS = "extensions.when_addressed,extensions.time_window,extensions.do_not_disturb,extensions.after_meeting,extensions.defer_max_wait"
POLICIES = "when_addressed,time_window,do_not_disturb,after_meeting,defer"
ORDER = ["when_addressed", "time_window", "study_hold", "do_not_disturb", "after_meeting", "defer", "pause"]


def the_app(monkeypatch, opens_in: timedelta) -> tuple[Rig, datetime]:
    """All five switched on and configured: the person is Leonardo, the daily
    hours (nine of them) open `opens_in` from now, the maximum wait is 30 s,
    a pause is four quiet seconds. Returns the app and the next opening."""
    clock = Clock()
    opens = (clock.at + opens_in).replace(second=0, microsecond=0)
    rig = build(monkeypatch, extensions=EXTENSIONS, policies=POLICIES, clock=clock, quiet_seconds=4.0,
                env={"ASSISTANT_UNASKED_HOURS": f"{opens:%H:%M}-{opens + timedelta(hours=9):%H:%M}", "ASSISTANT_TIMEZONE": "UTC",
                     "ASSISTANT_ADDRESSED_NAMES": "Leonardo", "ASSISTANT_DEFER_MAX_WAIT_SECONDS": "30"})
    assert rig.initiative()["policies"] == ORDER
    loaded = rig.client.get("/extensions").json()
    assert all(row["status"] == "loaded" for row in loaded["extensions"]) and loaded["left_out"] == []
    return rig, opens


def signal(rig: Rig, **values) -> None:
    assert rig.client.post("/initiative/signals", json=values).status_code == 200


def test_each_hold_shows_in_turn_and_the_card_comes_out_as_made(monkeypatch) -> None:
    """An evening, do not disturb on, a call on, someone talking: a draft the
    person was named for is held by one policy after another as each reason
    ends, and shown when the last one does."""
    rig, opens = the_app(monkeypatch, timedelta(hours=13))
    signal(rig, do_not_disturb=True, call_active=True)
    rig.model.answers[type(EMAIL)] = EMAIL_ANDREA
    assert rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA)).startswith("offer_action: offered")
    (card,) = rig.waiting_cards()
    made = card.model_dump(mode="json")
    calls, searches = rig.asked_so_far()

    assert rig.live() is None and rig.holders() == ["time_window"], "outside the hours"
    rig.clock.at = opens
    assert rig.live() is None and rig.holders() == ["do_not_disturb"], "the hours opened; do not disturb is still on"
    signal(rig, do_not_disturb=False)
    assert rig.live() is None and rig.holders() == ["after_meeting"], "that went off; the call is still on"
    rig.someone_speaks()
    signal(rig, call_active=False)
    live = rig.live()

    assert live is not None and live["id"] == made["id"], "the call ended: it waited far longer than 30 s, so the talk does not hold it"
    assert {k: v for k, v in live.items() if k != "expires_at"} == {k: v for k, v in made.items() if k != "expires_at"}, "as it was made"
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"
    assert rig.expired() == [] and rig.holders() == []


def test_inside_the_hours_with_nothing_else_on_the_pause_or_the_deadline_decides(monkeypatch) -> None:
    rig, _ = the_app(monkeypatch, -timedelta(hours=2))
    rig.model.answers[type(EMAIL)] = EMAIL_ANDREA
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))

    assert rig.live() is None and rig.holders() == ["defer"], "someone is talking"
    for _ in range(14):
        rig.clock.passes(seconds=2)
        rig.someone_speaks()
    assert rig.live() is None and rig.holders() == ["defer"], "28 s of talk"
    rig.clock.passes(seconds=2)
    rig.someone_speaks()
    assert rig.live() is not None, "the deadline, while someone is still talking"


def test_a_card_that_does_not_name_the_person_is_held_by_that_policy_and_not_kept_alive_by_the_others(monkeypatch) -> None:
    rig, opens = the_app(monkeypatch, timedelta(hours=13))
    signal(rig, do_not_disturb=True, call_active=True)
    rig.heard(ASKED_TO_SEND, send())
    (card,) = rig.waiting_cards()

    assert rig.live() is None and rig.holders() == ["when_addressed"]
    rig.clock.passes(seconds=301)
    assert rig.waiting() == 0 and rig.expired() == [str(card.id)], "its lifetime over, it is dropped: no night in the queue"


def test_whether_a_key_brings_a_card_up_is_the_first_holding_policys_word(monkeypatch) -> None:
    """Of two policies that hold the same card, the one asked first decides:
    the time window lets a key through, do not disturb does not."""
    rig, opens = the_app(monkeypatch, timedelta(hours=13))
    signal(rig, do_not_disturb=True)
    rig.model.answers[type(EMAIL)] = EMAIL_ANDREA
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
    rig.heard(ASKED_TO_SEND_BY_NAME + " and the figures to Marianella", send("send Marianella Marini the figures"))
    first, second = rig.waiting_cards()
    assert rig.holders() == ["time_window", "time_window"] and rig.initiative()["key_releasable"] == 2, "outside the hours and do not disturb on"

    body = rig.client.post("/press", json={"kind": "auto"}).json()
    assert body["card"]["id"] == str(first.id) and body["trace"]["policy"] == "time_window", "the key brings the oldest up"
    rig.client.post("/dismiss", json={"surface_id": str(first.id), "reason": "skip"})

    rig.clock.at = opens
    assert rig.holders() == ["do_not_disturb"] and rig.initiative()["key_releasable"] == 0, "the hours opened: now it is do not disturb's hold"
    assert rig.client.post("/queue/release").json() == {"card": None} and rig.live() is None
    signal(rig, do_not_disturb=False)
    assert rig.live()["id"] == str(second.id)


def test_what_the_person_asks_for_is_shown_at_once_whatever_all_five_would_say(monkeypatch) -> None:
    """Outside the hours, do not disturb on, a call on, someone talking, and
    nobody named the person: every one of the five would hold it."""
    rig, _ = the_app(monkeypatch, timedelta(hours=13))
    signal(rig, do_not_disturb=True, call_active=True)
    rig.someone_speaks()
    rig.heard(ASKED_TO_SEND, send())                        # an unasked card, held
    assert rig.live() is None and rig.waiting() == 1
    rig.model.answers[type(EMAIL)] = EMAIL

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True and body["trace"].get("read") != "held"
    assert rig.live()["id"] == body["card"]["id"], "on screen at once"
    assert rig.waiting() == 1 and rig.holders() == ["when_addressed"], "and the unasked one is still held"
