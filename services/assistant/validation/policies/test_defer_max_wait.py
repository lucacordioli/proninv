"""P5, defer with a maximum wait (`extensions/defer_max_wait.py`), end to
end: a card nobody asked for is released at the first pause in the talk, or
at the deadline if no pause comes.

The built-in pause is on here (four quiet seconds) and its gate reads the
injected clock; "someone speaks" is a situation update with new words, which
is how the core's quiet timer is reset.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pytest
from harness import ASKED_TO_RECALL, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, Rig, build, recall, send

MAX_WAIT = 30
ANDREA = "send Andrea Moretti the incident summary by Tuesday"


def the_app(monkeypatch, max_wait: str = str(MAX_WAIT), **env: str) -> Rig:
    return build(monkeypatch, extensions="extensions.defer_max_wait", policies="defer", quiet_seconds=4.0,
                 env={"ASSISTANT_DEFER_MAX_WAIT_SECONDS": max_wait, **env})


def talk_for(rig: Rig, seconds: int) -> None:
    """Someone speaks every two seconds for this long: never a pause of four."""
    for _ in range(seconds // 2):
        rig.clock.passes(seconds=2)
        rig.someone_speaks()
        assert rig.initiative()["signals"]["quiet_seconds"] < 4


def made_while_someone_talks(rig: Rig, text: str = ASKED_TO_SEND, reading=None) -> dict:
    """A card made from words just heard: the talk it came from is still going."""
    assert rig.heard(text, reading or send()).split(":")[1].strip().startswith("offered")
    (card,) = rig.waiting_cards()
    assert rig.live() is None and rig.waiting() == 1, "made, and held: someone is talking"
    return card.model_dump(mode="json")


def but_expiry(card: dict) -> dict:
    return {k: v for k, v in card.items() if k != "expires_at"}


# --- acceptance, through the routes ------------------------------------------------


def test_a_card_is_released_at_the_first_pause(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    made = made_while_someone_talks(rig)
    state = rig.initiative()
    assert state["policies"] == ["study_hold", "defer", "pause"] and (state["held"], state["key_releasable"]) == (1, 0)
    calls, searches = rig.asked_so_far()

    talk_for(rig, 10)
    assert rig.live() is None and rig.waiting() == 1, "ten seconds of talk: still waiting"
    rig.clock.passes(seconds=3)
    assert rig.live() is None, "three quiet seconds are not a pause yet"
    rig.clock.passes(seconds=1)
    live = rig.live()

    assert live is not None and but_expiry(live) == but_expiry(made), "at the pause, fourteen seconds in: the card as it was made"
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"


def test_it_is_released_at_the_deadline_if_no_pause_comes(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    made = made_while_someone_talks(rig)
    calls, searches = rig.asked_so_far()

    talk_for(rig, MAX_WAIT - 2)
    rig.clock.passes(seconds=1)
    assert rig.live() is None and rig.waiting() == 1, "a second before the deadline, nobody has paused: still waiting"
    rig.clock.passes(seconds=1)
    rig.someone_speaks()
    live = rig.live()

    assert live is not None and but_expiry(live) == but_expiry(made), "at the deadline, while someone is still talking"
    assert rig.initiative()["signals"]["quiet_seconds"] == 0
    assert rig.asked_so_far() == (calls, searches), "no model call, no memory search"


def test_without_the_policy_the_built_in_pause_holds_the_same_card_past_that_deadline(monkeypatch) -> None:
    rig = build(monkeypatch, extensions="", policies="", quiet_seconds=4.0)
    made_while_someone_talks(rig)

    talk_for(rig, 2 * MAX_WAIT)

    assert rig.live() is None and rig.waiting() == 1 and rig.initiative()["policies"] == ["study_hold", "pause"]


def test_a_maximum_wait_longer_than_the_cards_lifetime_ends_in_a_late_card_not_an_expired_one(monkeypatch) -> None:
    rig = the_app(monkeypatch, max_wait="120")
    made = made_while_someone_talks(rig, ASKED_TO_RECALL, recall())   # an answer lives 90 s
    lifetime = datetime.fromisoformat(made["expires_at"]) - datetime.fromisoformat(made["created_at"])
    assert lifetime.total_seconds() < 120

    talk_for(rig, 118)
    assert rig.live() is None and rig.waiting() == 1 and rig.expired() == [], "past its lifetime, still talking: kept"
    rig.clock.passes(seconds=2)
    rig.someone_speaks()
    live = rig.live()

    assert live is not None and live["id"] == made["id"]
    assert datetime.fromisoformat(live["expires_at"]) == rig.clock.at + lifetime, "its lifetime starts when it is released"


# --- beside the criterion ----------------------------------------------------------


def test_what_the_person_asks_for_is_answered_at_once_while_someone_talks(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    made_while_someone_talks(rig, ASKED_TO_SEND_BY_NAME, send(ANDREA))
    rig.model.answers[type(EMAIL)] = EMAIL   # what the model writes for the request below

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True and rig.live()["id"] == body["card"]["id"] and rig.waiting() == 1


def test_the_studys_hold_is_asked_first_and_holds_past_the_deadline(monkeypatch) -> None:
    rig = the_app(monkeypatch)
    rig.client.post("/study/hold", json={"hold": True, "source": "call"})
    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action: offered")

    talk_for(rig, 2 * MAX_WAIT)
    assert rig.live() is None and rig.waiting() == 1

    rig.client.post("/study/hold", json={"hold": False, "source": "call"})
    assert rig.live() is not None


def test_with_no_maximum_set_the_policy_does_nothing_and_says_so(monkeypatch, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="extensions.defer_max_wait"):
        rig = the_app(monkeypatch, max_wait="")

    assert any("ASSISTANT_DEFER_MAX_WAIT_SECONDS is empty" in r.getMessage() for r in caplog.records)
    made_while_someone_talks(rig)
    talk_for(rig, 2 * MAX_WAIT)
    assert rig.live() is None and rig.waiting() == 1, "the built-in pause, as before"


@pytest.mark.parametrize("typo", ["soon", "-5", "0", "inf"])
def test_a_maximum_that_is_not_a_positive_number_leaves_the_policy_out_and_is_reported(monkeypatch, typo) -> None:
    rig = the_app(monkeypatch, max_wait=typo)

    report = rig.client.get("/extensions").json()
    assert [(row["module"], row["status"]) for row in report["extensions"]] == [("extensions.defer_max_wait", "failed")]
    assert f"ASSISTANT_DEFER_MAX_WAIT_SECONDS must be a positive number of seconds, not {typo!r}" in report["extensions"][0]["reason"]
    assert rig.initiative()["policies"] == ["study_hold", "pause"]


def test_the_pause_is_its_own_setting_and_defaults_to_the_built_in_one(monkeypatch) -> None:
    rig = the_app(monkeypatch, ASSISTANT_DEFER_QUIET_SECONDS="8")
    policy = next(p for p in rig.app.state.initiative.policies() if p.name == "defer")
    assert (policy.max_wait_seconds, policy.quiet_seconds) == (30.0, 8.0)
    made_while_someone_talks(rig)

    rig.clock.passes(seconds=5)
    assert rig.live() is None, "five quiet seconds: a pause for the built-in policy, not for this one"
    rig.clock.passes(seconds=3)
    assert rig.live() is not None

    default = next(p for p in the_app(monkeypatch).app.state.initiative.policies() if p.name == "defer")
    assert default.quiet_seconds == 4.0, "ASSISTANT_PAUSE_QUIET_SECONDS, which the harness set to 4"
