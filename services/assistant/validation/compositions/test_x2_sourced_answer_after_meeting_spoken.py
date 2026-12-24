"""Composition X2 = C2 x P2 x A2 (`validation/SCENARIOS.md`): "a source-linked
answer prepared during a call is held, released at its end and spoken once".
The extensions are as they are (`extensions/source_linked_answer.py`,
`extensions/after_meeting.py`, `apps/proninv/ui/adapters/spoken_answers.js`
and `source_linked_answer.js`), configured together.

The assistant's half, through the HTTP routes (joined.py, `x2_backend`):

    prepared during a call, unasked, with its sources,     the proactive loop, POST /initiative/signals,
    held and not shown                                      GET /queue, GET /initiative, POST /queue/release
    the call ends: shown, the same candidate and            POST /initiative/signals, GET /queue
    revision, its sources with it, nothing asked again

The app's half (spoken exactly once, the sources opened) is
apps/proninv/tests/ui/compositions/x2.test.js, on the card this half releases
(`joined/x2.released.json`, checked here against this run).

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/compositions -q
"""

from __future__ import annotations

from datetime import datetime

import pytest
from joined import MOVED, X2_EXTENSIONS, read_joined, same_card, x2_backend

THE_SOURCE = {"claim_id": MOVED["id"], "text": MOVED["text"], "truncated": False, "subject": MOVED["subject"], "speaker": MOVED["speaker"],
              "said_at": MOVED["timestamp"], "type": MOVED["type"], "status": MOVED["status"]}


def test_a_source_linked_answer_nobody_asked_for_prepared_during_a_call_is_held_with_its_sources(monkeypatch) -> None:
    run = x2_backend(monkeypatch)
    held = run.held

    assert held["verdict"].startswith("offer_recall: offered"), held["verdict"]
    assert (run.made["kind"], run.made["text"], run.made["revision"]) == ("recall_card", "It moved to Friday.", 1)
    assert run.made["source_claim_ids"] == [MOVED["id"]] and run.made["sources"] == [THE_SOURCE], "prepared with the claim it rests on, the second one ranked"
    assert held["asked_for"] == [False], "a candidate nobody asked for"
    assert held["live"] is None and held["waiting"] == 1 and held["holders"] == ["after_meeting"]
    assert held["initiative"]["policies"] == ["study_hold", "after_meeting", "pause"] and held["initiative"]["signals"]["call_active"] is True
    assert (held["initiative"]["held"], held["initiative"]["key_releasable"]) == (1, 0)
    assert held["key"] == {"card": None}, "a key does not bring it up during the call"
    rows = {row["module"]: (row["status"], row["capabilities"], row["policies"]) for row in held["extensions"]["extensions"]}
    assert rows == {"extensions.source_linked_answer": ("loaded", [], []), "extensions.after_meeting": ("loaded", [], ["after_meeting"])}
    assert held["live_after_forty_minutes"] is None and held["expired_after_forty_minutes"] == [], "kept past its ninety seconds, not expired"


def test_at_the_end_of_the_call_it_is_shown_as_the_same_candidate_and_revision_with_its_sources_and_nothing_asked_again(monkeypatch) -> None:
    run = x2_backend(monkeypatch)
    live = run.released

    assert live is not None, "shown when the call ends"
    assert (live["id"], live["candidate_id"], live["revision"]) == (run.made["id"], run.made["candidate_id"], run.made["revision"])
    assert same_card(live, run.made), "as it was made"
    assert live["sources"] == [THE_SOURCE], "the sources were held and released with it"
    assert datetime.fromisoformat(live["expires_at"]) > run.rig.clock.at, "with a lifetime that starts at the end of the call"
    assert run.asked_after == run.asked_before, "no model call, no memory search"
    assert run.rig.waiting() == 0 and run.rig.initiative()["held"] == 0 and run.rig.expired() == []


def test_the_answer_released_here_is_the_answer_the_apps_half_speaks(monkeypatch) -> None:
    run = x2_backend(monkeypatch)
    joined = read_joined("x2.released.json")

    assert same_card(joined["card"], run.released), "joined/x2.released.json is stale: run validation/compositions/join.sh"
    assert joined["layout"] == run.layout
    assert joined["capabilities"] == run.rig.client.get("/capabilities").json()


def test_it_is_closed_once_by_the_route_the_app_closes_a_card_with(monkeypatch) -> None:
    """After it was spoken the person closes it: an answer is not decided,
    and nothing follows it."""
    run = x2_backend(monkeypatch)

    closed = run.rig.client.post("/dismiss", json={"surface_id": run.released["id"], "reason": "skip"}).json()

    assert closed == {"next": None, "waiting": 0} and run.rig.live() is None
    refused = run.rig.client.post("/confirm", json={"candidate_id": run.released["candidate_id"], "revision": 1, "proposal_id": run.released["id"], "approved": True}).json()
    assert refused["outcome"]["outcome"] == "rejected" and refused["execution"] is None, "an answer has nothing to approve"


@pytest.mark.parametrize("extensions", [X2_EXTENSIONS, "extensions.after_meeting,extensions.source_linked_answer"])
@pytest.mark.parametrize("policies", ["after_meeting", "after_meeting<study_hold"])
def test_it_holds_and_releases_in_either_order_of_the_extensions_and_either_place_in_the_chain(monkeypatch, extensions, policies) -> None:
    run = x2_backend(monkeypatch, extensions=extensions, policies=policies)

    assert run.held["live"] is None and run.held["holders"] == ["after_meeting"] and run.held["expired_after_forty_minutes"] == []
    assert run.held["initiative"]["policies"] == (["study_hold", "after_meeting", "pause"] if policies == "after_meeting" else ["after_meeting", "study_hold", "pause"])
    assert run.released is not None and same_card(run.released, run.made) and run.released["sources"] == [THE_SOURCE]
    assert same_card(read_joined("x2.released.json")["card"], run.released), "the ids repeat in every order"
    assert run.asked_after == run.asked_before


def test_with_the_built_in_pause_on_it_waits_for_the_first_pause_after_the_call(monkeypatch) -> None:
    """The call ends while someone is still talking: the core's own pause
    holds the answer, and lets it out at the first four quiet seconds."""
    run = x2_backend(monkeypatch, quiet_seconds=4.0)
    assert run.released is not None, "nobody spoke since the app started: quiet"

    run = x2_backend(monkeypatch, quiet_seconds=4.0)   # again, with talk at the end
    rig = run.rig
    rig.client.post("/dismiss", json={"surface_id": run.released["id"], "reason": "skip"})
    rig.client.post("/initiative/signals", json={"call_active": True})
    rig.heard("which day did we move the deploy window to, again", {"kind": "offer_recall", "for_whom": "me", "request": "which day did we move the deploy window to, again"})
    (second,) = rig.waiting_cards()
    rig.clock.passes(minutes=10)
    rig.someone_speaks()
    rig.client.post("/initiative/signals", json={"call_active": False})
    assert rig.live() is None and rig.holders() == ["pause"], "the call ended while someone was talking"
    rig.clock.passes(seconds=5)
    live = rig.live()
    assert live is not None and live["id"] == str(second.id) and live["sources"] == [THE_SOURCE]
