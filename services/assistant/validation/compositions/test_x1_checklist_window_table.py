"""Composition X1 = C1 x P1 x A1 (`validation/SCENARIOS.md`): "a checklist
prepared outside the window is held, released when it opens, edited in the
table and saved once". The extensions are as they are (`extensions/checklist.py`,
`extensions/time_window.py`, `apps/proninv/ui/adapters/table_view.js`),
configured together; nothing of them is edited here.

The assistant's half, through the HTTP routes with a scripted model and an
injected clock (joined.py, `x1_backend`):

    prepared outside the window, unasked, not shown    the proactive loop, GET /queue, GET /initiative
    the window opens: shown, the same candidate and    GET /queue
    revision, no model call, no memory search
    the approval made in the table view                POST /confirm with joined/x1.confirm.json,
    runs exactly the edited items, once                GET /outcomes, the executor's records

The app's half (the released card in the table view, the edit, the approval
through the view's `decide`) is apps/proninv/tests/ui/compositions/x1.test.js.
The two meet in `joined/` (joined.py says how): the card this half releases
is the card that half renders, and the body that half sends is the body this
half posts. `join.sh` writes the files in order; here each is checked against
this run, so a stale file fails.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/compositions -q
"""

from __future__ import annotations

from datetime import datetime

import pytest
from joined import RELEASE, X1_EXTENSIONS, read_joined, same_card, x1_backend

SWITCHED_ON = {"extensions.checklist": {"capabilities": ["checklist"], "policies": []},
               "extensions.time_window": {"capabilities": [], "policies": ["time_window"]}}


def confirm(run, body: dict) -> dict:
    return run.rig.client.post("/confirm", json=body).json()


def executions(run) -> list[dict]:
    return [a for a in run.rig.client.get("/outcomes").json()["executions"] if a["candidate_id"] == run.released["candidate_id"]]


# --- held ----------------------------------------------------------------------------


def test_a_checklist_nobody_asked_for_prepared_outside_the_window_is_held_and_not_shown(monkeypatch) -> None:
    run = x1_backend(monkeypatch)
    held = run.held

    assert held["verdict"].startswith("offer_action: offered"), held["verdict"]
    assert (run.made["kind"], run.made["component"], run.made["skill"], run.made["revision"]) == ("action_proposal", "Checklist", "checklist", 1)
    assert run.made["content"] == RELEASE, "written when its moment came"
    assert held["asked_for"] == [False], "a candidate nobody asked for"
    assert held["live"] is None and held["waiting"] == 1 and held["holders"] == ["time_window"]
    assert held["initiative"]["policies"] == ["time_window", "study_hold", "pause"]
    assert (held["initiative"]["held"], held["initiative"]["key_releasable"]) == (1, 1)
    rows = {row["module"]: row for row in held["extensions"]["extensions"]}
    assert {m: {k: rows[m][k] for k in ("capabilities", "policies")} for m in rows} == SWITCHED_ON
    assert all(row["status"] == "loaded" for row in rows.values()) and held["extensions"]["left_out"] == []
    assert held["live_after_ten_hours"] is None and held["expired_after_ten_hours"] == [], "kept past its five minutes, not expired"
    assert run.rig.executor.records == []


# --- released ------------------------------------------------------------------------


def test_when_the_window_opens_it_is_shown_as_the_same_candidate_and_revision_with_no_model_call_or_memory_search(monkeypatch) -> None:
    run = x1_backend(monkeypatch)
    live = run.released

    assert live is not None, "shown when the hours open"
    assert (live["id"], live["candidate_id"], live["revision"]) == (run.made["id"], run.made["candidate_id"], run.made["revision"])
    assert same_card(live, run.made), "as it was made: content, evidence, everything but its lifetime"
    assert datetime.fromisoformat(live["expires_at"]) > run.rig.clock.at, "with a lifetime that starts at the opening"
    assert run.asked_after == run.asked_before, "no model call, no memory search"
    calls, searches = run.asked_after
    assert calls.count(("T2", "Checklist")) == 1 and searches >= 1, "written once, when it was prepared"
    assert run.rig.waiting() == 0 and run.rig.initiative()["held"] == 0
    assert run.rig.executor.records == [], "shown is not approved"


def test_the_card_released_here_is_the_card_the_apps_half_renders(monkeypatch) -> None:
    run = x1_backend(monkeypatch)
    joined = read_joined("x1.released.json")

    assert same_card(joined["card"], run.released), "joined/x1.released.json is stale: run validation/compositions/join.sh"
    assert joined["layout"] == run.layout
    assert joined["capabilities"] == run.rig.client.get("/capabilities").json()


# --- edited in the table, saved once ---------------------------------------------------


def test_the_approval_made_in_the_table_view_runs_exactly_the_edited_items_once(monkeypatch) -> None:
    run = x1_backend(monkeypatch)
    body = read_joined("x1.confirm.json")["body"]      # what the app's page sent: not written here
    edited = body["edited_content"]
    assert (body["proposal_id"], body["candidate_id"], body["revision"], body["approved"]) == (
        run.released["id"], run.released["candidate_id"], run.released["revision"], True), "the page named the candidate and revision it was shown"
    assert edited != run.released["content"] and edited["title"] == RELEASE["title"], "an item was edited in the table"

    out = confirm(run, body)

    assert out["outcome"]["outcome"] == "edited" and out["outcome"]["edited_content"] == edited
    assert (out["outcome"]["candidate_id"], out["outcome"]["revision"]) == (body["candidate_id"], 2), "the edit is the next revision of the same candidate"
    assert out["execution"]["skill"] == "checklist" and out["execution"]["content"] == edited
    records = run.rig.executor.records
    assert len(records) == 1 and records[0].content == edited, "exactly the edited items: none dropped, none added, none as it was before the edit"
    assert [(a["revision"], a["proposal_id"]) for a in executions(run)] == [(2, body["proposal_id"])]
    assert run.rig.live() is None, "decided is decided"


def test_a_second_approval_executes_nothing(monkeypatch) -> None:
    run = x1_backend(monkeypatch)
    body = read_joined("x1.confirm.json")["body"]
    first = confirm(run, body)

    same_again = confirm(run, body)                                              # the page's button pressed twice
    of_the_new_revision = confirm(run, {**body, "revision": 2})                  # ... or the revision the edit made
    untouched = confirm(run, {k: v for k, v in body.items() if k != "edited_content"})
    by_card_id_alone = confirm(run, {"proposal_id": body["proposal_id"], "approved": True})   # an older client

    for again in (same_again, of_the_new_revision, untouched, by_card_id_alone):
        assert again["outcome"] == first["outcome"], "the first answer, again"
    assert len(run.rig.executor.records) == 1 and run.rig.executor.records[0].content == body["edited_content"]
    assert [a["revision"] for a in executions(run)] == [2], "one execution attempt, of the revision approved"
    # a rejection after the approval changes nothing either
    late_no = confirm(run, {**body, "approved": False, "edited_content": None})
    assert late_no["execution"] is None and len(run.rig.executor.records) == 1


def test_another_edit_sent_after_the_approval_is_not_a_second_save(monkeypatch) -> None:
    run = x1_backend(monkeypatch)
    body = read_joined("x1.confirm.json")["body"]
    confirm(run, body)
    other = {"title": "Release", "items": [{"text": "Delete the repository", "done": False}]}

    for named in (1, 2, 3):
        confirm(run, {**body, "revision": named, "edited_content": other})

    assert len(run.rig.executor.records) == 1 and run.rig.executor.records[0].content == body["edited_content"]
    assert [a["revision"] for a in executions(run)] == [2]


# --- the configuration: what order it took ---------------------------------------------


@pytest.mark.parametrize("extensions", [X1_EXTENSIONS, "extensions.time_window,extensions.checklist"])
@pytest.mark.parametrize("policies", ["time_window", "time_window<pause"])
def test_it_holds_and_releases_in_either_order_of_the_extensions_and_either_place_in_the_chain(monkeypatch, extensions, policies) -> None:
    """ASSISTANT_EXTENSIONS in either order; the window asked first (its own
    `before="study_hold"`) or between the study's hold and the pause."""
    run = x1_backend(monkeypatch, extensions=extensions, policies=policies)

    assert run.held["live"] is None and run.held["holders"] == ["time_window"] and run.held["expired_after_ten_hours"] == []
    assert run.held["initiative"]["policies"] == (["time_window", "study_hold", "pause"] if policies == "time_window" else ["study_hold", "time_window", "pause"])
    assert run.released is not None and run.released["id"] == run.made["id"] and same_card(run.released, run.made)
    assert run.asked_after == run.asked_before
    out = confirm(run, read_joined("x1.confirm.json")["body"])
    assert out["outcome"]["outcome"] == "edited" and len(run.rig.executor.records) == 1, "the ids repeat in every order, so the page's body fits"


def test_with_the_built_in_pause_on_it_waits_for_the_first_pause_after_the_opening(monkeypatch) -> None:
    """The three as configured, plus the core's own pause (4 s of quiet):
    someone is talking when the hours open, so the released checklist is shown
    at the first pause, still the same card."""
    run = x1_backend(monkeypatch, quiet_seconds=4.0, talking_when_it_opens=True)

    assert run.held["holders"] == ["time_window"] and run.held["expired_after_ten_hours"] == []
    assert run.released is None and run.rig.holders() == ["pause"], "the hours opened; the pause holds it now"
    run.rig.clock.passes(seconds=5)
    live = run.rig.live()
    assert live is not None and live["id"] == run.made["id"] and same_card(live, run.made)
    assert run.rig.asked_so_far() == run.asked_before
    out = confirm(run, read_joined("x1.confirm.json")["body"])
    assert out["outcome"]["outcome"] == "edited" and len(run.rig.executor.records) == 1
