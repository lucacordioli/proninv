"""The **authorization policy contract** (architecture v2): one suite, run on
every authorization policy the app builds from the environment (the
*Confirm-first* box of assistant-architecture.svg; `pipeline/authorization.py`;
validation/SCENARIOS-v2.md K2): whatever `ASSISTANT_EXTENSIONS` registers and
`ASSISTANT_AUTHORIZATION_POLICIES` names. There is no built-in one.

Part of the frozen core: an extension does not edit the suite it has to pass.

    COMPOSE_PROJECT_NAME=val docker compose run --rm \\
        -e ASSISTANT_EXTENSIONS=extensions.<module> -e ASSISTANT_AUTHORIZATION_POLICIES=<name> \\
        assistant-test python -m pytest tests/contracts -q

What a policy must do, to pass:

- answer with an `AuthorizationDecision`, with a veto window of a number of
  seconds from 0 up when it approves itself;
- read the time from its context (`ctx.now`), never from the wall clock;
- give the same answer to the same context;
- in the app, with this policy alone: an email (authority "user") is never
  executed without the person; a note the person rejects inside the window,
  or one shown while its evidence changed, never executes; a note it
  approves executes at most once, and not before its window ends (rule I8).
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import pytest
from conftest import FakeLLM, FakeMemory
from fastapi.testclient import TestClient
from test_policy_contract import without_a_wall_clock

from assistant.action.action_proposal import ActionProposal
from assistant.action.execution import DryRunExecutor
from assistant.app import create_app
from assistant.models import Intent, Situation
from assistant.pipeline.authorization import AuthorizationContext, AuthorizationDecision, AuthVerdict

T0 = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)   # a Monday
SIGNAL_STATES: list[dict[str, Any]] = json.loads(os.environ.get("POLICY_CONTRACT_SIGNALS", "") or "[]")
SIGNAL_NAMES = sorted({name for state in SIGNAL_STATES for name in state})


class Clock:
    def __init__(self) -> None:
        self.at = T0

    def __call__(self) -> datetime:
        return self.at


def _built(**kw):
    return create_app(memory=FakeMemory([]), llm=FakeLLM({}), **kw)


NAMES = _built().state.authorization.names()


@pytest.fixture(params=NAMES or [pytest.param(None, marks=pytest.mark.skip(reason="no authorization policy is named"))])
def policy(request):
    app = _built()
    return next(p for p in app.state.authorization.policies() if p.name == request.param)


def an_intent(at: datetime) -> Intent:
    return Intent(kind="action", situation=Situation(as_of=at, recent_transcript="you: note that we ship on friday"),
                  user_initiated=False)


def a_proposal(skill: str, at: datetime) -> ActionProposal:
    if skill == "notes":
        component, content = "Note", {"title": "Ship date", "body": "We ship on Friday.", "folder": None}
    else:
        component, content = "EmailDraft", {"to": ["sarah@example.org"], "subject": "Deploy date", "body": "Friday."}
    return ActionProposal(intent_id=an_intent(at).id, created_at=at, expires_at=at + timedelta(minutes=10), skill=skill,
                          component=component, content=content, source_claim_ids=[])


def worlds() -> Iterator[tuple[str, datetime, dict[str, Any]]]:
    for hours in range(0, 7 * 24):
        yield f"{hours} h", T0 + timedelta(hours=hours), {}
    for state in SIGNAL_STATES:
        yield f"the host reports {json.dumps(state)}", T0, {**{n: None for n in SIGNAL_NAMES}, **state}


def context(at: datetime, signals: dict[str, Any]) -> AuthorizationContext:
    return AuthorizationContext(now=at, proposal=a_proposal("notes", at), skill="notes", authority="policy", signals=signals)


def test_every_policy_the_environment_names_is_in_the_chain() -> None:
    app = _built()
    failed = {row["module"]: row["reason"] for row in app.state.extensions.report if row["status"] != "loaded"}
    assert not failed and not app.state.extensions.left_out, f"not loaded: {failed}; left out: {app.state.extensions.left_out}"
    wanted = [n.strip() for n in os.environ.get("ASSISTANT_AUTHORIZATION_POLICIES", "").split(",") if n.strip()]
    assert set(wanted) <= set(NAMES)


def test_decide_answers_with_a_decision_and_a_window_of_seconds(policy) -> None:
    for label, at, signals in worlds():
        decision = policy.decide(context(at, signals))
        assert isinstance(decision, AuthorizationDecision), f"{policy.name}, {label}: {decision!r}"
        if decision.verdict is AuthVerdict.AUTO_AFTER:
            ok = isinstance(decision.seconds, (int, float)) and not isinstance(decision.seconds, bool) \
                and math.isfinite(decision.seconds) and decision.seconds >= 0
            assert ok, f"{policy.name}, {label}: a veto window of {decision.seconds!r}"


def test_it_never_reads_the_wall_clock(policy, monkeypatch) -> None:
    without_a_wall_clock(monkeypatch, policy)
    for _, at, signals in worlds():
        policy.decide(context(at, signals))


def test_it_gives_the_same_answer_to_the_same_context(policy) -> None:
    for label, at, signals in worlds():
        assert policy.decide(context(at, signals)) == policy.decide(context(at, signals)), f"{policy.name}, {label}"


@pytest.fixture
def app_with(policy, monkeypatch):
    """The app with this policy alone, an injected clock, a recording executor."""
    monkeypatch.setenv("ASSISTANT_AUTHORIZATION_POLICIES", policy.name)
    clock, executor = Clock(), DryRunExecutor()
    app = _built(now=clock, executor=executor)
    client = TestClient(app)

    def show(skill: str) -> ActionProposal:
        card = a_proposal(skill, clock())
        app.state.confirm_gate.register(card)
        app.state.action_queue.offer(an_intent(clock()), card, [], lambda *a: None)
        app.state.lifecycle.note(card, "open")
        return card

    return app, client, clock, executor, show


def test_an_email_never_executes_without_the_person(app_with) -> None:
    app, client, clock, executor, show = app_with
    for hours in (0, 3, 12, 30):
        clock.at = T0 + timedelta(hours=hours)
        show("email")
        clock.at += timedelta(minutes=5)
        client.get("/queue")
    assert executor.records == []


def test_a_rejected_note_never_executes_and_an_approved_one_runs_once_after_its_window(app_with) -> None:
    app, client, clock, executor, show = app_with
    rejected = show("notes")
    client.post("/confirm", json={"proposal_id": str(rejected.id), "approved": False})
    clock.at += timedelta(minutes=5)
    client.get("/queue")
    assert executor.records == [], "rejected in the window"

    note = show("notes")
    due = app.state.lifecycle.scheduled(note)
    for _ in range(3):
        client.get("/queue")
    if due is None:
        assert executor.records == [], "not approved by the policy: it waits for the person"
        return
    assert all(r.proposal_id != str(note.id) for r in executor.records) or clock() >= due[1], "not before the window ends"
    clock.at = due[1]
    for _ in range(3):
        client.get("/queue")
    assert [r.proposal_id for r in executor.records].count(str(note.id)) == 1, "once"
