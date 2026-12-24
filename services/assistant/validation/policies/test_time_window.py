"""P1, the time window (`extensions/time_window.py`), end to end: a card
nobody asked for, prepared outside the daily hours, is not shown; it is shown
when the hours open, as it was made, with no new model call or memory search;
a key press brings it up early. What the person asks for is answered at any
hour. The same functionality as the baseline's `test_unasked_hours.py`
(experiments/architectural-validation/baseline/P1.patch); the two places
where the frozen core makes it differ are tests of their own, at the end.

No test waits for the evening: the injected clock starts at the real time
(harness.py says why) and the hours are set around it -- "the evening" is an
app whose hours open thirteen hours from now.
"""

from __future__ import annotations

from datetime import datetime, time as time_of_day, timedelta, timezone

import pytest
from harness import ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, Clock, Rig, build, send

from assistant.extension_api import InitiativeContext, Intent, RecallCard, Situation
from extensions.time_window import TimeWindow, daily_hours, zone

NINE_TO_SIX = (time_of_day(9, 0), time_of_day(18, 0))
ANDREA = "send Andrea Moretti the incident summary by Tuesday"


def the_app(monkeypatch, opens_in: timedelta, hours: str | None = None) -> tuple[Rig, datetime, datetime]:
    """The app with daily hours, nine of them, that open `opens_in` from now
    (opened that long ago, when negative). Returns it with the next opening
    and the closing after it."""
    clock = Clock()
    opens = (clock.at + opens_in).replace(second=0, microsecond=0)
    closes = opens + timedelta(hours=9)
    rig = build(monkeypatch, extensions="extensions.time_window", policies="time_window", clock=clock,
                env={"ASSISTANT_UNASKED_HOURS": f"{opens:%H:%M}-{closes:%H:%M}" if hours is None else hours, "ASSISTANT_TIMEZONE": "UTC"})
    return rig, opens, closes


def held_in_the_evening(monkeypatch) -> tuple[Rig, dict, datetime]:
    """The hours open in thirteen hours, and an email nobody pressed for was
    just made. Returns the app, the card as it was made, and the opening."""
    rig, opens, _ = the_app(monkeypatch, timedelta(hours=13))
    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action: offered")
    (card,) = rig.waiting_cards()
    assert ("T2", "EmailDraft") in rig.model.calls and rig.memory.queries, "the card was written when its moment came"
    return rig, card.model_dump(mode="json"), opens


def lifetime(card: dict) -> timedelta:
    return datetime.fromisoformat(card["expires_at"]) - datetime.fromisoformat(card["created_at"])


def but_expiry(card: dict) -> dict:
    return {k: v for k, v in card.items() if k != "expires_at"}


# --- the setting -------------------------------------------------------------------


def test_the_hours_are_read_as_from_until_and_empty_means_none() -> None:
    assert daily_hours("09:00-18:00") == NINE_TO_SIX
    assert daily_hours(" 22:30 - 6:00 ") == (time_of_day(22, 30), time_of_day(6, 0))
    assert daily_hours("") is None and daily_hours("   ") is None


@pytest.mark.parametrize("typo", ["9-18", "09:00", "09:00-25:00", "09:60-18:00", "nine to six"])
def test_a_value_that_is_not_two_times_is_refused_not_read_as_always(typo) -> None:
    with pytest.raises(ValueError, match="ASSISTANT_UNASKED_HOURS"):
        daily_hours(typo)


# --- the policy's own answer -------------------------------------------------------


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 11, 16, hour, minute, tzinfo=timezone.utc)


def asked(policy: TimeWindow, now: datetime):
    intent = Intent(kind="recall", situation=Situation(as_of=now, recent_transcript="them: when do we ship?"))
    card = RecallCard(intent_id=intent.id, created_at=now, expires_at=now + timedelta(seconds=90), form="value", text="friday")
    return policy.decide(InitiativeContext(now=now, candidate=card, intent=intent, waiting_since=now, signals={}))


def test_outside_the_hours_it_holds_keeps_alive_and_lets_the_key_through() -> None:
    policy = TimeWindow(NINE_TO_SIX, timezone.utc)

    for hour, minute, outside in [(8, 59, True), (9, 0, False), (13, 0, False), (17, 59, False), (18, 0, True), (0, 0, True)]:
        decision = asked(policy, at(hour, minute))
        assert decision.holds is outside, f"{hour:02d}:{minute:02d}"
        if outside:
            assert decision.keep_alive and decision.key_releasable and decision.reason == "outside the daily hours"


def test_a_window_may_cross_midnight_and_no_hours_hold_nothing() -> None:
    night = TimeWindow(daily_hours("22:00-06:00"), timezone.utc)
    for hour, outside in [(23, False), (0, False), (5, False), (6, True), (12, True), (21, True), (22, False)]:
        assert asked(night, at(hour)).holds is outside, hour
    assert not any(asked(TimeWindow(None), at(hour)).holds for hour in range(24))


def test_the_hours_are_local_time_in_the_configured_zone() -> None:
    rome = TimeWindow(NINE_TO_SIX, zone("Europe/Rome"))   # UTC+1 in November

    assert asked(rome, at(8, 30)).holds is False, "08:30 UTC is 09:30 in Rome"
    assert asked(rome, at(17, 30)).holds is True, "17:30 UTC is 18:30 in Rome"
    assert zone("") is None and zone("Mars/Olympus") is None, "empty or unknown: the process's own zone"


# --- acceptance, through the routes ------------------------------------------------


def test_a_card_prepared_outside_the_window_is_not_shown(monkeypatch) -> None:
    rig, made, opens = held_in_the_evening(monkeypatch)

    assert rig.live() is None and rig.waiting() == 1, "made, and held"
    state = rig.initiative()
    assert state["policies"] == ["time_window", "study_hold", "pause"] and (state["held"], state["key_releasable"]) == (1, 1)

    rig.clock.passes(hours=10)   # its five minutes passed long ago
    assert rig.live() is None and rig.waiting() == 1 and rig.expired() == [], "held, not expired"
    rig.clock.at = opens - timedelta(minutes=1)
    assert rig.live() is None and rig.waiting() == 1, "to the last minute"


def test_it_is_shown_when_the_window_opens_without_a_new_model_or_memory_call(monkeypatch) -> None:
    rig, made, opens = held_in_the_evening(monkeypatch)
    calls, searches = rig.asked_so_far()

    rig.clock.at = opens
    live = rig.live()

    assert live is not None and live["id"] == made["id"], "the same card"
    assert but_expiry(live) == but_expiry(made), "as it was made: candidate, revision, content, evidence"
    assert live["content"]["subject"] == "Architecture diagram" and live["component"] == "EmailDraft"
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"
    assert datetime.fromisoformat(live["expires_at"]) == opens + lifetime(made), "its lifetime starts when the hours open"
    assert rig.waiting() == 0 and rig.initiative()["held"] == 0
    out = rig.client.post("/confirm", json={"proposal_id": live["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved", "a draft held overnight can still be approved"


def test_a_press_releases_it_early(monkeypatch) -> None:
    rig, made, _ = held_in_the_evening(monkeypatch)
    calls, searches = rig.asked_so_far()
    rig.clock.passes(hours=3)   # still outside, and past its lifetime

    body = rig.client.post("/press", json={"kind": "auto"}).json()

    assert body["card"] and body["card"]["id"] == made["id"] and body["card"]["content"] == made["content"]
    assert body["trace"] == {"read": "held", "routed_to": "action", "policy": "time_window", "reason": "outside the daily hours"}
    assert body["queried"] is False and rig.asked_so_far() == (calls, searches), "nothing listened for, nothing asked"
    live = rig.live()
    assert live["id"] == made["id"], "on screen, the hours still closed"
    assert datetime.fromisoformat(live["expires_at"]) == rig.clock.at + lifetime(made)
    out = rig.client.post("/confirm", json={"proposal_id": made["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved"


# --- the rest of the baseline's behaviour ------------------------------------------


def test_inside_the_window_the_same_offer_is_shown_at_once(monkeypatch) -> None:
    rig, _, _ = the_app(monkeypatch, -timedelta(hours=2))

    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action: offered")
    assert rig.live()["component"] == "EmailDraft" and rig.waiting() == 0


def test_a_typed_request_outside_the_window_is_answered_at_once_and_the_held_card_stays(monkeypatch) -> None:
    rig, made, _ = held_in_the_evening(monkeypatch)

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["card"]["id"] != made["id"] and body["queried"] is True, "asked for: never held"
    assert body["trace"].get("read") != "held"
    assert rig.live()["id"] == body["card"]["id"] and rig.waiting() == 1, "the unasked one still waits for the morning"


def test_a_card_already_waiting_when_the_window_closes_is_kept_too(monkeypatch) -> None:
    rig, opens, closes = the_app(monkeypatch, -timedelta(hours=8, minutes=58))   # the hours close in a minute or two
    rig.heard(ASKED_TO_SEND, send())
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
    first = rig.live()
    (second,) = rig.waiting_cards()   # behind the first: one card at a time

    rig.clock.at = closes + timedelta(minutes=30)   # the hours closed, and both lifetimes are over
    assert rig.live() is None, "the first one's moment passed on screen"
    assert rig.waiting() == 1 and rig.expired() == [first["id"]], "the second is kept back by the hours, not expired"

    rig.clock.at = opens + timedelta(days=1)
    assert rig.live()["id"] == str(second.id) and rig.live()["content"]["subject"] == "Incident summary"


def test_inside_the_window_a_waiting_card_still_expires_as_before(monkeypatch) -> None:
    rig, _, _ = the_app(monkeypatch, -timedelta(hours=2))
    rig.heard(ASKED_TO_SEND, send())
    rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
    (second,) = rig.waiting_cards()

    rig.clock.passes(seconds=301)

    assert rig.waiting() == 0 and str(second.id) in rig.expired()


def test_with_no_hours_set_the_policy_holds_nothing(monkeypatch) -> None:
    rig, _, _ = the_app(monkeypatch, timedelta(hours=13), hours="")

    rig.heard(ASKED_TO_SEND, send())
    assert rig.live() is not None and rig.initiative()["policies"] == ["time_window", "study_hold", "pause"]


# --- where the frozen core makes it differ from the baseline ------------------------


def test_a_typo_in_the_hours_does_not_stop_the_start_the_policy_is_left_out_and_reported(monkeypatch) -> None:
    """Baseline: `create_app()` raised, so a typo stopped the assistant. Here
    the core contains an extension that fails in `register`: the assistant
    starts without the window and says so."""
    rig, _, _ = the_app(monkeypatch, timedelta(hours=13), hours="8 to 5")

    report = rig.client.get("/extensions").json()
    assert [(row["module"], row["status"]) for row in report["extensions"]] == [("extensions.time_window", "failed")]
    assert "ASSISTANT_UNASKED_HOURS must look like 09:00-18:00, not '8 to 5'" in report["extensions"][0]["reason"]
    assert report["left_out"] and report["left_out"][0].startswith("time_window:")
    assert rig.initiative()["policies"] == ["study_hold", "pause"]
    rig.heard(ASKED_TO_SEND, send())
    assert rig.live() is not None, "no window: the card is shown whatever the hour"


def test_of_two_cards_held_overnight_the_second_has_one_lifetime_from_the_opening(monkeypatch) -> None:
    """Baseline: a card kept for the hours waited behind the first for as
    long as it took and got its lifetime when shown. Here every held card's
    lifetime starts again when the hold ends: the second is shown if the
    first leaves the screen within that lifetime, and expires unseen if not."""
    def two_held():
        rig, opens, _ = the_app(monkeypatch, timedelta(hours=13))
        rig.heard(ASKED_TO_SEND, send())
        rig.heard(ASKED_TO_SEND_BY_NAME, send(ANDREA))
        first, second = rig.waiting_cards()
        rig.clock.passes(hours=1)
        assert rig.live() is None and rig.waiting() == 2
        rig.clock.at = opens
        assert rig.live()["id"] == str(first.id) and rig.waiting() == 1, "in the order they were made"
        return rig, first, second

    rig, first, second = two_held()
    rig.clock.passes(seconds=200)
    rig.client.post("/confirm", json={"proposal_id": str(first.id), "approved": False})
    assert rig.live()["id"] == str(second.id), "the first decided within five minutes: the second follows"

    rig, first, second = two_held()
    rig.clock.passes(seconds=301)   # nobody at the desk when the hours opened
    assert rig.live() is None and rig.waiting() == 0
    assert set(rig.expired()) == {str(first.id), str(second.id)}, "the second expired unseen with the first"
