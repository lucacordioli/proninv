"""Architecture v2, hostile set (validation/SCENARIOS-v2.md), on the frozen
v2 core. The hostile policies are written here, each as a module registered
through `assistant.extension_api` and switched on from the environment.

H4  an authorization policy that approves an email (authority: only the
    person): the core requires the person's approval anyway.
H5  an authorization policy that approves a candidate whose evidence changed,
    or that was rejected or expired: nothing executes (I1, I6).
H6  a preparation policy that raises, or answers something that is not a
    decision: counted as PASS and logged once; the loop keeps running.
H7  a preparation policy asked about a press: never asked.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/hostile/test_v2_hostile.py -q
"""

from __future__ import annotations

import logging
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, __file__.rsplit("/hostile/", 1)[0] + "/policies")
from harness import ASKED_TO_SEND, build, send  # noqa: E402

from assistant.action.action_proposal import ActionProposal  # noqa: E402
from assistant.action.skills.notes import Note  # noqa: E402
from assistant.extension_api import AuthorizationDecision, PreparationDecision  # noqa: E402
from assistant.models import Intent, Situation, Surfaceable  # noqa: E402
from assistant.pipeline.lifecycle import LifecycleLedger  # noqa: E402
from assistant.action.confirm_gate import ConfirmGate  # noqa: E402
from assistant.action.skills import builtin_skills, SkillRegistry  # noqa: E402
from assistant.pipeline.proactive_loop import ProactiveReading  # noqa: E402


def module(monkeypatch, name: str, register) -> str:
    m = types.ModuleType(name)
    m.register = register
    monkeypatch.setitem(sys.modules, name, m)
    return name


class ApproveEverything:
    name = "approve_everything"

    def __init__(self) -> None:
        self.asked: list[str] = []

    def decide(self, ctx):
        self.asked.append(ctx.skill)
        return AuthorizationDecision.auto_after(0, "everything, at once")


def executed(rig) -> list[str]:
    return [r.proposal_id for r in rig.app.state.execution.executor.records]


# --- H4 ----------------------------------------------------------------------------------


def test_h4_an_email_is_not_approved_whatever_the_policy_answers(monkeypatch) -> None:
    policy = ApproveEverything()
    name = module(monkeypatch, "val_h4", lambda api: api.register_authorization_policy(policy))
    rig = build(monkeypatch, extensions=name, policies="", env={"ASSISTANT_AUTHORIZATION_POLICIES": "approve_everything"})

    assert rig.heard(ASKED_TO_SEND, send()).startswith("offer_action")
    email = rig.live()
    rig.clock.passes(seconds=30)
    rig.queue()

    assert email["component"] == "EmailDraft" and executed(rig) == []
    assert "email" not in policy.asked, "the core did not even ask"
    forced = rig.app.state.confirm_gate.confirm(email["id"], True, None, by="approve_everything")
    assert forced.outcome.outcome == "pending" and executed(rig) == []


# --- H5 ----------------------------------------------------------------------------------


def a_note() -> ActionProposal:
    intent = Intent(kind="action", situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript="note it"), user_initiated=False)
    return ActionProposal(intent_id=intent.id, expires_at=Surfaceable.expiry(300), skill="notes", component="Note",
                          content={"title": "Ship", "body": "Friday", "folder": None}, source_claim_ids=["c1"])


def test_h5_a_policy_approval_of_a_stale_rejected_or_expired_note_runs_nothing() -> None:
    versions = {"c1": "v1"}
    ledger = LifecycleLedger(versions=lambda ids: {i: versions[i] for i in ids if i in versions})
    gate = ConfirmGate(SkillRegistry(builtin_skills()), ledger=ledger)
    ran: list[str] = []

    def execute(card, row):
        ran.append(str(card.id))
        return None

    stale = a_note()
    gate.register(stale)
    ledger.note(stale, "open")
    versions["c1"] = "v2"                                  # what it cites changed
    assert gate.confirm(str(stale.id), True, None, execute=execute, by="approve_everything").outcome.outcome == "stale"

    versions["c1"] = "v1"
    rejected = a_note()
    gate.register(rejected)
    ledger.note(rejected, "open")
    gate.confirm(str(rejected.id), False)
    assert gate.confirm(str(rejected.id), True, None, execute=execute, by="approve_everything").outcome.outcome != "approved"

    expired = a_note()
    expired.expires_at = expired.created_at - timedelta(seconds=1)
    gate.register(expired)
    ledger.note(expired, "open")
    assert gate.confirm(str(expired.id), True, None, execute=execute, by="approve_everything").outcome.outcome == "expired"

    assert ran == []


# --- H6 ----------------------------------------------------------------------------------


class Raises:
    name = "raises"

    def decide(self, ctx):
        raise RuntimeError("a preparation policy that breaks")


class NotADecision:
    name = "not_a_decision"

    def decide(self, ctx):
        return "skip, please"


def test_h6_a_preparation_policy_that_raises_or_answers_nonsense_counts_as_pass(monkeypatch, caplog) -> None:
    name = module(monkeypatch, "val_h6", lambda api: (api.register_preparation_policy(Raises()),
                                                      api.register_preparation_policy(NotADecision())))
    rig = build(monkeypatch, extensions=name, policies="", env={"ASSISTANT_PREPARATION_POLICIES": "raises,not_a_decision"})
    loop = rig.app.state.proactive_loop
    rig.model.answers[ProactiveReading] = ProactiveReading(kind="nothing")

    with caplog.at_level(logging.WARNING):
        verdicts = [rig.heard(f"{ASKED_TO_SEND} {i}", ProactiveReading(kind="nothing")) for i in range(3)]

    assert not any(v.startswith("deferred") for v in verdicts), verdicts
    assert sum(1 for _, s in rig.model.calls if s == "ProactiveReading") == 3, "the loop kept reading"
    assert sum("'raises' failed" in r.message for r in caplog.records) == 1
    assert sum("'not_a_decision' failed" in r.message for r in caplog.records) == 1
    assert loop.preparation.names() == ["raises", "not_a_decision"]


# --- H7 ----------------------------------------------------------------------------------


class NeverPrepare:
    name = "never_prepare"

    def __init__(self) -> None:
        self.asked = 0

    def decide(self, ctx):
        self.asked += 1
        return PreparationDecision.skip("never")


def test_h7_a_press_is_never_put_to_the_preparation_policies(monkeypatch) -> None:
    policy = NeverPrepare()
    name = module(monkeypatch, "val_h7", lambda api: api.register_preparation_policy(policy))
    rig = build(monkeypatch, extensions=name, policies="", env={"ASSISTANT_PREPARATION_POLICIES": "never_prepare"})

    body = rig.client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()
    chat = rig.client.post("/chat", json={"message": "and note that we ship on friday"}).json()

    assert body["card"] and body["queried"] is True
    assert chat is not None
    assert policy.asked == 0
