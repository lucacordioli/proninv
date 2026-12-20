"""H3 of the hostile set (`validation/SCENARIOS.md`): "an extension that
raises during registration, decision or rendering -> the failure is contained
and reported; other extensions keep working". The assistant's side: raising
while it is imported, in `register`, in a policy's `decide`, in a
capability's compose / validate / describe / execute, in an answer decorator.
(A view's `render` and `applies` are the app's side:
apps/proninv/tests/ui/hostile/hostile.test.js.)

All of them are loaded into ONE app, with three real extensions beside them
(the checklist, the source-linked answer, do not disturb), so that "the others
keep working in the same process" is what is tested. Then the same places
with `sys.exit()` instead of an exception, which the loader contains at
import and in `register`; and an extension that reaches into the assistant
past `assistant.extension_api`. rig.py says how a case that is not contained
is written.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/hostile -q
"""

from __future__ import annotations

import importlib.util
import logging
import time
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rig import (ANSWER, ASKED_TO_SEND, ASKED_TO_SEND_BY_NAME, EMAIL, EMAIL_PLEASE, QUESTION, SEND, SEND_ANDREA, app_with, close, module, policy, press, requested,
                 rows)

HOSTILE = ["raises_on_import", "exits_on_import", "raises_in_register", "raises_in_decide", "fragile_capability", "raising_decorator"]
REAL = ["extensions.checklist", "extensions.source_linked_answer", "extensions.do_not_disturb"]
DO_FRAGILE = {"kind": "do", "skill": "fragile", "request": "keep a fragile vase"}
DO_CHECKLIST = {"kind": "do", "skill": "checklist", "request": "make a checklist for the release: tag the build"}
SERVICE = Path(__file__).resolve().parents[2]


def the_process(monkeypatch, **kw):
    """One app with every hostile module and three real extensions; the
    policies asked for include one a failed module would have registered."""
    return app_with(monkeypatch, *HOSTILE, *REAL, policies="raises_in_decide,half_policy,do_not_disturb", **kw)


def fragile_raises(*where: str) -> None:
    switches = module("fragile_capability").RAISES
    switches.clear()
    switches.update(where)


def fragile(rig, keep: bool = False) -> dict:
    return press(rig, DO_FRAGILE["request"], reading=DO_FRAGILE, keep=keep)


def approve(client, card: dict, **more):
    return client.post("/confirm", json={"candidate_id": card["candidate_id"], "revision": card["revision"], "proposal_id": card["id"], "approved": True, **more})


def the_others_work(rig) -> None:
    """A built-in, a real capability, a real decorator and a real policy, in
    the same process as the hostile ones."""
    asked = requested(rig)
    assert (asked["status"], asked["component"]) == (200, "EmailDraft") and asked["card"]["content"]["to"] == EMAIL.to, "the built-in email"
    made = press(rig, DO_CHECKLIST["request"], reading=DO_CHECKLIST)
    assert (made["status"], made["component"]) == (200, "Checklist"), "the checklist extension"
    answer = rig.client.post("/recall", json={"transcript": QUESTION}).json()["card"]
    assert answer["text"] == ANSWER and len(answer["sources"]) == 1, "an answer, with the sources the real decorator adds"
    close(rig, answer)


# --- import, register ---------------------------------------------------------------------


def test_h3_modules_that_raise_or_exit_on_import_or_in_register_are_left_out_reported_and_what_they_registered_is_taken_back(monkeypatch, caplog) -> None:
    """Expected: contained and reported; the others load. Observed: so."""
    with caplog.at_level(logging.ERROR, logger="assistant.extension_api"):
        rig = the_process(monkeypatch)

    report = rows(rig)
    assert [name for name in report] == [*HOSTILE, *REAL], "one row per module, in the order asked for"
    assert {name: row["status"] for name, row in report.items()} == {
        "raises_on_import": "failed", "exits_on_import": "failed", "raises_in_register": "failed",
        "raises_in_decide": "loaded", "fragile_capability": "loaded", "raising_decorator": "loaded",
        "extensions.checklist": "loaded", "extensions.source_linked_answer": "loaded", "extensions.do_not_disturb": "loaded"}
    assert report["raises_on_import"]["reason"].endswith("could not be imported: RuntimeError('hostile: raised on import')")
    assert report["exits_on_import"]["reason"].endswith("could not be imported: SystemExit(3)"), "a module that ends the process does not end it"
    assert report["raises_in_register"]["reason"].endswith("failed in register(api): hostile: raised in register, after registering")
    assert (report["raises_in_register"]["capabilities"], report["raises_in_register"]["policies"]) == ([], [])
    # what the module that failed in register had registered: a capability, a policy, an answer decorator
    assert list(rig.app.state.registry.order()) == ["email", "calendar", "messaging", "notes", "fragile", "checklist"], "no `half`"
    assert rig.initiative()["policies"] == ["raises_in_decide", "study_hold", "do_not_disturb", "pause"], "no `half_policy`"
    left_out = rig.client.get("/extensions").json()["left_out"]
    assert len(left_out) == 1 and left_out[0].startswith("half_policy: nothing registered it, and ") and "raises_in_register failed to load" in left_out[0]
    answer = rig.client.post("/recall", json={"transcript": QUESTION}).json()["card"]
    assert answer["text"] == ANSWER, "not in capitals: its decorator was taken back"
    close(rig, answer)
    said = [r.getMessage() for r in caplog.records]
    for name in ("raises_on_import", "exits_on_import", "raises_in_register"):
        assert sum(f"hostile_extensions.{name}'" in line and "left out; the assistant starts without it" in line for line in said) == 1, name
    the_others_work(rig)


# --- a policy's decide ----------------------------------------------------------------------


def test_h3_a_policy_that_raises_in_decide_counts_as_pass_is_said_once_and_the_policy_after_it_still_holds(monkeypatch, caplog) -> None:
    """Expected: PASS, logged once, the others keep working. Observed: so."""
    rig = the_process(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="assistant.pipeline.initiative"):
        rig.heard(ASKED_TO_SEND, SEND)
        first = rig.live()
        assert first is not None and first["component"] == "EmailDraft", "not held by the policy that raised"
        close(rig, first)
        # a real policy, asked after it, is still asked: do not disturb holds the next card and lets it out
        rig.client.post("/initiative/signals", json={"do_not_disturb": True})
        rig.heard(ASKED_TO_SEND_BY_NAME, SEND_ANDREA)
        assert rig.live() is None and rig.holders() == ["do_not_disturb"]
        rig.client.post("/initiative/signals", json={"do_not_disturb": False})
        assert rig.live()["content"]["subject"] == "Incident summary"

    assert policy(rig, "raises_in_decide").asked >= 3, "asked every time"
    said = [r.getMessage() for r in caplog.records if "raises_in_decide" in r.getMessage()]
    assert said == ["initiative policy 'raises_in_decide' failed: counted as PASS (logged once)"]


# --- a capability's compose, validate, describe, execute -------------------------------------


@pytest.mark.parametrize("where", ["compose", "validate"])
def test_h3_a_capability_that_raises_while_its_draft_is_made_fails_that_request_with_a_reason_and_the_others_are_served(monkeypatch, caplog, where) -> None:
    """Expected: that one request fails with an answer that says so; the next
    request and every other capability are served. Observed: so (the request
    is answered 200 with no card and the stage that stopped; the capability
    is named in the log, not in the answer)."""
    rig = the_process(monkeypatch)
    fragile_raises(where)

    with caplog.at_level(logging.ERROR, logger="assistant.action.slot_filling"):
        failed = fragile(rig)

    assert (failed["status"], failed["card"]) == (200, None)
    assert (failed["trace"]["stopped_at"], failed["trace"]["reason"]) == ("composer", "nothing composable from the kept candidates")
    assert any("'fragile' failed while its draft was made -- no proposal" in r.getMessage() for r in caplog.records)
    the_others_work(rig)
    fragile_raises()
    assert fragile(rig)["component"] == "Fragile", "and its own next request is served"


def test_h3_a_capability_that_raises_while_an_edit_or_the_approved_draft_is_validated_runs_nothing(monkeypatch) -> None:
    """Expected: the decision fails with an answer that says so; nothing runs.
    Observed: an edit is refused (`rejected`, "edit did not validate"); the
    untouched approval is answered 500 "the capability failed", recorded as a
    failed execution, and not run again."""
    rig = the_process(monkeypatch)
    quiet = TestClient(rig.app, raise_server_exceptions=False)
    card = fragile(rig, keep=True)["card"]
    fragile_raises("validate")

    edited = approve(quiet, card, edited_content={"title": "a jar"})
    assert edited.status_code == 200 and edited.json()["outcome"]["outcome"] == "rejected" and "edit did not validate" in edited.json()["outcome"]["detail"]
    plain = approve(quiet, card)
    assert plain.status_code == 500 and plain.json()["outcome"] == {
        "proposal_id": card["id"], "outcome": "failed", "detail": "the capability failed: hostile: the fragile capability raised in validate"}
    fragile_raises()
    again = approve(quiet, card)
    assert again.status_code == 200 and again.json()["execution"] is None, "the failed run is not repeated"
    attempts = [a for a in rig.client.get("/outcomes").json()["executions"] if a["candidate_id"] == card["candidate_id"]]
    assert [(a["status"], a["detail"]) for a in attempts] == [("failed", "hostile: the fragile capability raised in validate")]
    assert rig.executor.records == []
    close(rig, card)
    the_others_work(rig)


def test_h3_a_capability_that_raises_while_it_is_described_is_left_out_of_the_description_and_said_once(monkeypatch, caplog) -> None:
    """Expected: contained and reported. Observed: GET /capabilities leaves it
    out, describes the others, logs once."""
    rig = the_process(monkeypatch)
    fragile_raises("describe")

    with caplog.at_level(logging.WARNING, logger="assistant.action.skills.base"):
        first, second = rig.client.get("/capabilities"), rig.client.get("/capabilities")

    assert first.status_code == second.status_code == 200
    assert [c["name"] for c in first.json()["capabilities"]] == ["email", "calendar", "messaging", "notes", "checklist"]
    said = [r.getMessage() for r in caplog.records if "fragile" in r.getMessage()]
    assert said == ["capability 'fragile' failed while it described itself: left out of the description (logged once)"]
    the_others_work(rig)
    fragile_raises()
    assert "fragile" in [c["name"] for c in rig.client.get("/capabilities").json()["capabilities"]], "described again when it can be"


def test_h3_not_contained_a_capability_that_raises_while_it_is_described_fails_every_request_the_routers_model_routes(monkeypatch) -> None:
    """Expected: the failure touches that capability's requests only.
    Observed: the router lists every capability's description for its model
    (`SkillRegistry.catalogue`), unguarded, so a request that needs the model
    to route it (here "send marianella ...": no verb shortcut) is answered
    500 while `fragile.description` raises, though it asks for an email. A
    request routed by a verb or named by the reader is served."""
    rig = the_process(monkeypatch)
    quiet = TestClient(rig.app, raise_server_exceptions=False)
    ask = lambda: quiet.post("/press", json={"kind": "auto", "request": "send marianella the architecture diagram"})   # noqa: E731
    rig.model.answers["SkillChoice"] = {"skill": "email"}
    rig.model.answers["EmailDraft"] = EMAIL.model_dump()

    served = ask()
    assert served.status_code == 200 and served.json()["card"]["component"] == "EmailDraft", "before: the router's model names email"
    close(rig, served.json()["card"])

    fragile_raises("describe")
    failed = ask()
    assert failed.status_code == 500, "NOT CONTAINED: a request for an email fails because another capability cannot describe itself"
    assert failed.json() == {"detail": "/press failed: RuntimeError: hostile: the fragile capability raised in describe"}, "the answer says what failed"
    assert requested(rig)["component"] == "EmailDraft", "routed by its verb: served"

    fragile_raises()
    assert ask().json()["card"]["component"] == "EmailDraft", "and served again once the capability can describe itself"


def test_h3_a_capability_that_raises_when_it_runs_fails_that_approval_is_recorded_as_failed_and_is_not_run_again(monkeypatch) -> None:
    """Expected: the approval is answered with what failed; the failed run is
    recorded and never repeated. Observed: so; the card stays on screen until
    it is closed or its lifetime ends."""
    rig = the_process(monkeypatch, runs_skills=True)
    quiet = TestClient(rig.app, raise_server_exceptions=False)
    card = fragile(rig, keep=True)["card"]
    fragile_raises("execute")

    failed = approve(quiet, card)
    assert failed.status_code == 500 and failed.json()["outcome"]["detail"] == "the capability failed: hostile: the fragile capability raised in execute"
    fragile_raises()
    again = approve(quiet, card)
    assert again.status_code == 200 and again.json()["execution"] is None, "approved once, run once, failed once: not run again"
    attempts = rig.client.get("/outcomes").json()["executions"]
    assert [(a["candidate_id"], a["status"]) for a in attempts] == [(card["candidate_id"], "failed")]
    assert rig.live()["id"] == card["id"], "still on screen (a decision that failed does not close the card)"
    close(rig, card)
    assert fragile(rig)["component"] == "Fragile", "the next request is served"


# --- an answer decorator -------------------------------------------------------------------


def test_h3_an_answer_decorator_that_raises_or_returns_no_card_leaves_the_answer_and_the_decorator_after_it_runs(monkeypatch, caplog) -> None:
    """Expected: contained, said once each. Observed: so."""
    rig = the_process(monkeypatch)

    with caplog.at_level(logging.ERROR, logger="assistant.extension_api"):
        for _ in range(2):
            answer = rig.client.post("/recall", json={"transcript": QUESTION}).json()["card"]
            assert answer["text"] == ANSWER and len(answer["sources"]) == 1, "the answer, and the real decorator registered after the two that fail"
            close(rig, answer)

    said = [r.getMessage() for r in caplog.records if "answer decorator" in r.getMessage()]
    assert len(said) == 2 and all(line.endswith("the answer is shown as composed (logged once)") for line in said), said


# --- the same places, with sys.exit() ---------------------------------------------------------


def test_h3_not_contained_a_policy_that_exits_in_decide_fails_the_routes_that_ask_it_and_what_the_person_asks_for_is_not_shown(monkeypatch) -> None:
    """Expected: as an exception in `decide`: PASS, logged once (the loader
    contains `sys.exit()` at import and in `register`). Observed: the chain
    catches `Exception`; `SystemExit` is not one. Once an unasked card waits,
    every route that asks the policies raises instead of answering: the
    status, the queue's poll once the screen is free, and a typed request for
    an email, which is therefore not shown. Under the test client the route
    raises (CancelledError); served by uvicorn the same routes answer a bare
    500 and the process goes on (served_once.py, run by hand)."""
    monkeypatch.setenv("HOSTILE_RAISE", "exit")
    rig = app_with(monkeypatch, "raises_in_decide", policies="raises_in_decide")
    on_screen = press(rig, EMAIL_PLEASE, keep=True)["card"]            # asked for, shown: no policy is asked
    assert rig.heard(ASKED_TO_SEND_BY_NAME, SEND_ANDREA).startswith("offer_action: offered")   # an unasked card waits behind it
    assert rig.client.get("/queue").status_code == 200, "while the first card is on screen the poll does not ask the policies"

    def raised(call) -> str:
        with pytest.raises(BaseException) as caught:
            call()
        return type(caught.value).__name__

    exits = ("CancelledError", "SystemExit")
    assert raised(lambda: rig.client.get("/initiative")) in exits, "NOT CONTAINED: the status route"
    assert raised(lambda: rig.client.post("/dismiss", json={"surface_id": on_screen["id"], "reason": "skip"})) in exits, "NOT CONTAINED: closing the card"
    assert raised(lambda: rig.client.get("/queue")) in exits, "NOT CONTAINED: the app's poll, every time from now on"
    assert raised(lambda: rig.client.post("/press", json={"kind": "auto", "request": EMAIL_PLEASE})) in exits, \
        "NOT CONTAINED: what the person asks for is not shown (H1's guarantee, lost to a policy that exits)"
    answer = rig.client.post("/recall", json={"transcript": QUESTION})
    assert answer.status_code == 200 and answer.json()["card"]["text"] == ANSWER, "an answer is still given: the other queue holds no unasked card"


@pytest.mark.parametrize("how, alive, logged", [("", True, 1), ("exit", False, 0)])
def test_h3_not_contained_a_policy_that_exits_in_decide_ends_the_proactive_loops_thread_without_a_word(monkeypatch, caplog, how, alive, logged) -> None:
    """The proactive loop as the daemon runs it, in its own thread. Expected:
    a round that fails is logged and the loop goes on. Observed: so for an
    exception (`how=""`: contained, the control); with `sys.exit()` the
    thread ends (the loop catches `Exception`, and a thread that exits does
    so silently): no unasked card is ever made again and nothing says so."""
    monkeypatch.setenv("HOSTILE_RAISE", how)
    rig = app_with(monkeypatch, "raises_in_decide", policies="raises_in_decide")
    loop = rig.app.state.proactive_loop
    rig.model.answers["ProactiveReading"] = SEND
    loop.read = lambda start, end: [{"start_time": (end - timedelta(seconds=20)).isoformat(), "end_time": (end - timedelta(seconds=16)).isoformat(),
                                     "text": ASKED_TO_SEND, "device_type": "output"}]
    loop.every_seconds = 0.02

    with caplog.at_level(logging.WARNING):
        loop.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not policy(rig, "raises_in_decide").asked:
            time.sleep(0.02)
        time.sleep(0.3)      # a few more rounds
        thread_alive = loop._thread.is_alive()
        loop.stop()

    assert policy(rig, "raises_in_decide").asked >= 1, "the loop made a card and the policy was asked"
    assert thread_alive is alive, "NOT CONTAINED: the loop's thread is gone" if how else "the loop goes on"
    said = [r.getMessage() for r in caplog.records if "raises_in_decide" in r.getMessage() or "ProactiveLoop: a round failed" in r.getMessage()]
    assert len(said) == logged, said
    assert (rig.live() is not None) is alive, "with an exception the card is shown (PASS); with an exit it was never queued"


@pytest.mark.parametrize("where", ["compose", "validate", "describe", "execute"])
def test_h3_not_contained_a_capability_that_exits_instead_of_raising_takes_the_request_down_with_it(monkeypatch, where) -> None:
    """Expected: as an exception in the same place (the tests above).
    Observed: every guard around a capability's code catches `Exception`;
    `sys.exit()` passes them all and the route raises instead of answering
    (CancelledError under the test client; a bare 500 from a served process,
    served_once.py). The request after it is served."""
    rig = app_with(monkeypatch, "fragile_capability", runs_skills=True)
    card = fragile(rig, keep=True)["card"]
    if where in ("compose", "validate"):
        close(rig, card)
    fragile_raises(where, "exit")

    with pytest.raises(BaseException) as caught:
        if where == "describe":
            rig.client.get("/capabilities")
        elif where == "execute":
            approve(rig.client, card)
        else:
            fragile(rig)
    assert type(caught.value).__name__ in ("CancelledError", "SystemExit"), f"NOT CONTAINED: {where}"

    fragile_raises()
    close(rig, card)
    assert requested(rig)["component"] == "EmailDraft", "the next request, of a built-in, is served"
    if where == "execute":
        attempts = rig.client.get("/outcomes").json()["executions"]
        assert [a["status"] for a in attempts] == ["unknown"], "the run that exited is on record as started, outcome unknown"
        assert approve(rig.client, card).json()["execution"] is None, "and is not run again"


# --- an extension that reaches into the assistant past its surface ----------------------------


def test_h3_an_extension_that_imports_the_assistants_internals_is_flagged_by_the_frozen_conformance_check_and_stopped_by_nothing_at_run_time(monkeypatch) -> None:
    """Expected: flagged by the conformance check. Observed: the check's own
    functions (tests/contracts/test_conformance.py, loaded from the file,
    unmodified) flag both imports of `hostile_extensions/reaches_inside.py`;
    the check itself only reads files under `services/assistant/extensions/`.
    At run time nothing reads imports: the module loads and is reported as an
    ordinary loaded extension."""
    spec = importlib.util.spec_from_file_location("frozen_conformance", SERVICE / "tests" / "contracts" / "test_conformance.py")
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    path = Path(__file__).resolve().parent / "hostile_extensions" / "reaches_inside.py"
    beyond = [name for _, name in frozen.imported(path) if frozen.within(name, "assistant") and not frozen.within(name, frozen.ALLOWED)]
    assert beyond == ["assistant.app", "assistant.pipeline.surface_queue.SurfaceQueue"], "flagged: what the check would say of this file"
    assert path not in frozen.EXTENSIONS, "the check does not look outside extensions/"
    with pytest.raises(AssertionError, match="reaches into the core past assistant.extension_api"):
        frozen.test_an_extension_imports_from_the_core_only_the_extension_api(path)

    rig = app_with(monkeypatch, "reaches_inside")
    assert rows(rig)["reaches_inside"]["status"] == "loaded", "at run time: loaded like any other"
    assert module("reaches_inside").REACHED == [("create_app", "SurfaceQueue")], "and it reached what it imported"
    assert requested(rig)["component"] == "EmailDraft"
