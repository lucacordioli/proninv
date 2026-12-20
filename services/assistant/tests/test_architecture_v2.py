"""Architecture v2 (validation/SCENARIOS-v2.md): the changes to the core.

K1  preparation policies: asked by the proactive loop before it reads; a
    deferred stretch of speech is read later, not lost; never asked about a
    press or a typed request.
K2  authorization policies: asked when a proposal is shown; a policy may
    approve it after a veto window, through the same ledger decision as the
    person's; a capability whose authority is the person's is never approved
    by a policy; a rejection or an edit in the window leaves nothing to approve.
K3  initiative chosen while the assistant runs (`POST /initiative/policies`).
K4  Ask (`POST /chat`): the typed request is a user-initiated path, never held.

With no v2 policy switched on nothing behaves differently from v1: that is
the rest of the suite, unchanged. Time is a clock handed in.
"""

from __future__ import annotations

import logging
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest
from conftest import FakeLLM, FakeMemory, registry
from fastapi.testclient import TestClient
from test_initiative_policy import Clock, NeverListens, UntilFree
from test_study_mode import OFFER, SAID, Rig, turn
from test_surface_queue import an_intent, ranked

from assistant.action.action_proposal import ActionProposal
from assistant.action.execution import DryRunExecutor
from assistant.action.skills.base import CapabilityMeta
from assistant.app import create_app
from assistant.extension_api import (AuthorizationContext, AuthorizationDecision, AuthVerdict, ExtensionAPI,
                                     ExtensionError, PreparationContext, PreparationDecision)
from assistant.models import Surfaceable
from assistant.pipeline.authorization import AuthorizationChain
from assistant.pipeline.lifecycle import LifecycleLedger
from assistant.pipeline.preparation import PreparationChain
from assistant.pipeline.proactive_loop import ProactiveReading


# --- K1: preparation policies ------------------------------------------------------


class AtAPause:
    """Defers preparation while the newest words are younger than `quiet`."""

    name = "at_a_pause"

    def __init__(self, quiet: float = 20.0) -> None:
        self.quiet, self.asked = quiet, []

    def decide(self, ctx: PreparationContext) -> PreparationDecision:
        self.asked.append(ctx)
        if ctx.last_heard is not None and (ctx.now - ctx.last_heard).total_seconds() < self.quiet:
            return PreparationDecision.skip("someone spoke a moment ago")
        return PreparationDecision.passes()


class Fixed:
    def __init__(self, name: str, decision) -> None:
        self.name, self.decision, self.asked = name, decision, 0

    def decide(self, ctx):
        self.asked += 1
        if isinstance(self.decision, Exception):
            raise self.decision
        return self.decision


def test_the_first_skip_wins_and_a_failing_policy_counts_as_pass(caplog) -> None:
    ctx = PreparationContext(now=datetime.now(timezone.utc), situation=an_intent().situation)
    broken, odd = Fixed("broken", RuntimeError("boom")), Fixed("odd", "not a decision")
    later = Fixed("later", PreparationDecision.skip("later"))
    after = Fixed("after", PreparationDecision.skip("never asked"))
    chain = PreparationChain([broken, odd, later, after])

    with caplog.at_level(logging.WARNING):
        first = chain.decide(ctx)
        chain.decide(ctx)

    assert first.skips and (first.policy, first.reason) == ("later", "later")
    assert after.asked == 0
    assert sum("'broken' failed" in r.message for r in caplog.records) == 1, "logged once"
    assert PreparationChain().decide(ctx).verdict.value == "pass", "no policy: every round reads"
    with pytest.raises(ValueError, match="already in the chain"):
        chain.add(Fixed("later", PreparationDecision.passes()))


def test_a_deferred_stretch_of_speech_is_read_at_the_pause_and_not_lost() -> None:
    policy = AtAPause(quiet=20.0)
    said = [turn(10, "each group should send me the architecture diagram"), turn(22, "before the supervision meeting on thursday")]
    rig = Rig(OFFER, said[:1], preparation=PreparationChain([policy]))
    fresh_read: list[str] = []
    read = rig.loop.reader.read
    rig.loop.reader.read = lambda window, fresh=None: (fresh_read.append(fresh or ""), read(window, fresh=fresh))[1]

    rig.now = rig.now - timedelta(seconds=10)            # 6 s after the first line
    assert rig.loop.tick().startswith("deferred by at_a_pause"), rig.loop.last
    rig.turns = said
    rig.later(8)                                          # the second line is being said
    assert rig.loop.tick().startswith("deferred by at_a_pause")
    assert rig.llm.calls == [] and rig.offers == [], "no reading while speech keeps arriving"

    rig.later(30)                                         # a pause
    assert rig.loop.tick() == "offer_action: offered", rig.loop.last
    assert len(fresh_read) == 1, "one reading"
    assert "architecture diagram" in fresh_read[0] and "supervision meeting" in fresh_read[0], "both lines, the deferred one too"
    assert [ctx.readings for ctx in policy.asked][-1] == (), "the policy saw no earlier reading"


def test_without_a_preparation_policy_the_loop_reads_as_before() -> None:
    rig = Rig(OFFER, [SAID])
    assert rig.loop.tick() == "offer_action: offered"
    rig2 = Rig(OFFER, [SAID], preparation=PreparationChain())
    assert rig2.loop.tick() == "offer_action: offered"


@pytest.fixture
def extension(monkeypatch):
    """An extension module made in the test; `register(api)` runs `how`."""
    for name in ("ASSISTANT_INITIATIVE_POLICIES", "ASSISTANT_PREPARATION_POLICIES", "ASSISTANT_AUTHORIZATION_POLICIES"):
        monkeypatch.delenv(name, raising=False)

    def install(how, name: str = "val_ext_v2") -> str:
        module = types.ModuleType(name)
        module.register = how
        monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setenv("ASSISTANT_EXTENSIONS", name)
        return name

    return install


def bare_app(**kw):
    kw.setdefault("executor", DryRunExecutor())
    return create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), **kw)


def test_the_environment_switches_preparation_policies_on_by_name(extension, monkeypatch) -> None:
    extension(lambda api: api.register_preparation_policy(AtAPause()))
    assert bare_app().state.preparation.names() == [], "registered is not switched on"

    monkeypatch.setenv("ASSISTANT_PREPARATION_POLICIES", "at_a_pause")
    app = bare_app(proactive=True)
    assert app.state.preparation.names() == ["at_a_pause"]
    assert app.state.proactive_loop.preparation is app.state.preparation

    monkeypatch.setenv("ASSISTANT_PREPARATION_POLICIES", "at_a_pause,budget")
    with pytest.raises(ExtensionError, match="ASSISTANT_PREPARATION_POLICIES names 'budget', which no extension registered"):
        bare_app()


def test_a_press_is_prepared_at_once_whatever_the_preparation_policies_say(extension, monkeypatch) -> None:
    never = Fixed("never", PreparationDecision.skip("never prepare"))
    extension(lambda api: api.register_preparation_policy(never))
    monkeypatch.setenv("ASSISTANT_PREPARATION_POLICIES", "never")
    from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
    from assistant.action.blank_reminder_gate import UpliftVerdict
    from assistant.action.skills import EmailDraft
    from conftest import make_claim
    from test_study_mode import EMAIL, LECTURE
    llm = FakeLLM({ProactiveReading: OFFER, ActionQueryDraft: ActionQueryDraft(query="supervision meeting"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="the professor's address"), EmailDraft: EMAIL})
    app = create_app(memory=FakeMemory([make_claim(text=LECTURE)]), llm=llm, registry=registry(), executor=DryRunExecutor(),
                     similarity_floor=0.0, press_window=NeverListens(), proactive=True)
    client = TestClient(app)

    body = client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True
    assert never.asked == 0, "a press is never asked about"


# --- K2: authorization policies -------------------------------------------------------


class AfterVeto:
    """Approves what it may after `seconds`, unless the host reports a call."""

    name = "after_veto"

    def __init__(self, seconds: float = 10.0) -> None:
        self.seconds, self.asked = seconds, []

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision:
        self.asked.append(ctx)
        if ctx.signals.get("call_active"):
            return AuthorizationDecision.user("in a call")
        return AuthorizationDecision.auto_after(self.seconds, "a local note")


def a_proposal(skill: str = "notes", ttl: float = 300.0) -> ActionProposal:
    if skill == "notes":
        component, content = "Note", {"title": "Plan", "body": "send the diagram before thursday", "folder": None}
    else:
        component, content = "EmailDraft", {"to": ["marianella@example.org"], "subject": "Diagram", "body": "Attached."}
    return ActionProposal(intent_id=an_intent().id, expires_at=Surfaceable.expiry(ttl), skill=skill, component=component,
                          content=content, source_claim_ids=[])


def test_a_capability_whose_authority_is_the_persons_is_never_asked_about() -> None:
    policy = AfterVeto()
    chain = AuthorizationChain([policy])
    now = datetime.now(timezone.utc)

    email = chain.decide(AuthorizationContext(now=now, proposal=a_proposal("email"), skill="email", authority="user"))
    note = chain.decide(AuthorizationContext(now=now, proposal=a_proposal(), skill="notes", authority="policy"))

    assert email.verdict is AuthVerdict.USER and email.policy == "core"
    assert [ctx.skill for ctx in policy.asked] == ["notes"], "asked about the note only"
    assert note.automatic and (note.seconds, note.policy) == (10.0, "after_veto")
    assert AuthorizationChain().decide(AuthorizationContext(now=now, proposal=a_proposal(), skill="notes", authority="policy")).verdict is AuthVerdict.USER


def test_a_veto_window_that_is_not_a_number_of_seconds_counts_as_pass() -> None:
    now = datetime.now(timezone.utc)
    ctx = AuthorizationContext(now=now, proposal=a_proposal(), skill="notes", authority="policy")
    for bad in (-1, float("nan"), float("inf"), "10", True):
        decided = AuthorizationChain([Fixed("bad", AuthorizationDecision(AuthVerdict.AUTO_AFTER, bad))]).decide(ctx)
        assert decided.verdict is AuthVerdict.USER, bad


def test_only_notes_lets_a_policy_approve_among_the_built_in_capabilities() -> None:
    authorities = {name: getattr(registry().get(name), "meta", CapabilityMeta()).authority for name in registry().names()}
    assert authorities == {**{name: "user" for name in authorities}, "notes": "policy"}
    with pytest.raises(TypeError, match="authority is 'user' or 'policy'"):
        CapabilityMeta(authority="anyone")


def test_the_ledger_hands_out_a_due_approval_once_and_drops_it_when_the_revision_moved() -> None:
    clock = Clock()
    ledger = LifecycleLedger(now=clock)
    card = ledger.prepare(a_proposal(), decidable=True)
    ledger.note(card, "open")

    assert ledger.schedule(card, "after_veto", clock() + timedelta(seconds=10))
    assert not ledger.schedule(card, "after_veto", clock() + timedelta(seconds=99)), "shown again: the window is not restarted"
    assert ledger.due() == []
    clock.passes(seconds=10)
    assert ledger.due() == [(str(card.id), str(card.candidate_id), card.revision, "after_veto")]
    assert ledger.due() == [], "handed out once"

    other = ledger.prepare(a_proposal(), decidable=True)
    ledger.note(other, "open")
    ledger.schedule(other, "after_veto", clock() + timedelta(seconds=10))
    ledger.revise(other, a_proposal())
    clock.passes(seconds=10)
    assert ledger.due() == [], "edited in the window: the old revision is not approved"


@pytest.fixture
def authorized(extension, monkeypatch):
    """The app with `after_veto` switched on, an injected clock and a
    recording executor. Yields (client, app, clock, executor, policy, show):
    `show(skill)` puts a proposal of that skill on screen as the action path
    does (registered with the confirm gate, offered to the queue)."""
    policy = AfterVeto(seconds=10.0)
    extension(lambda api: api.register_authorization_policy(policy))
    monkeypatch.setenv("ASSISTANT_AUTHORIZATION_POLICIES", "after_veto")
    clock, executor = Clock(), DryRunExecutor()
    app = bare_app(now=clock, executor=executor)
    client = TestClient(app)

    def show(skill: str = "notes") -> ActionProposal:
        card = a_proposal(skill)
        app.state.confirm_gate.register(card)
        app.state.action_queue.offer(an_intent(user_initiated=True), card, ranked("plan"), lambda *a: None)
        assert client.get("/queue").json()["action"]["live"]["id"] == str(card.id)
        return card

    return client, app, clock, executor, policy, show


def test_a_shown_note_is_executed_once_by_the_policy_after_its_window(authorized) -> None:
    client, app, clock, executor, policy, show = authorized
    card = show()
    assert len(policy.asked) == 1 and policy.asked[0].skill == "notes"

    clock.passes(seconds=9)
    client.get("/queue")
    assert executor.records == [], "not before the window ends"
    clock.passes(seconds=1)
    client.get("/queue")
    client.get("/queue")

    assert len(executor.records) == 1 and executor.records[0].proposal_id == str(card.id), "once"
    outcome = next(o for o in client.get("/outcomes").json()["outcomes"] if o["proposal_id"] == str(card.id))
    assert outcome["outcome"] == "approved" and "after_veto" in outcome["detail"]
    late = client.post("/confirm", json={"proposal_id": str(card.id), "approved": True}).json()
    assert late["outcome"]["outcome"] == "approved" and len(executor.records) == 1, "the person's approval after it runs nothing more"


def test_a_rejection_in_the_window_executes_nothing(authorized) -> None:
    client, app, clock, executor, policy, show = authorized
    card = show()

    client.post("/confirm", json={"proposal_id": str(card.id), "approved": False})
    clock.passes(seconds=60)
    client.get("/queue")

    assert executor.records == []


def test_an_email_is_never_approved_by_the_policy(authorized) -> None:
    client, app, clock, executor, policy, show = authorized
    card = show("email")

    clock.passes(seconds=60)
    client.get("/queue")
    assert policy.asked == [], "the policy is not asked about it"
    assert executor.records == []
    forced = app.state.confirm_gate.confirm(str(card.id), True, None, by="after_veto")
    assert forced.outcome.outcome == "pending" and "only the person may approve email" in forced.outcome.detail
    assert executor.records == [] and client.get("/queue").json()["action"]["live"]["id"] == str(card.id), "still waiting for the person"


def test_during_a_call_the_policy_leaves_it_to_the_person(authorized) -> None:
    client, app, clock, executor, policy, show = authorized
    client.post("/initiative/signals", json={"call_active": True})
    show()

    clock.passes(seconds=60)
    client.get("/queue")

    assert executor.records == []


def test_without_an_authorization_policy_nothing_is_approved_by_itself(extension) -> None:
    clock, executor = Clock(), DryRunExecutor()
    app = bare_app(now=clock, executor=executor)
    client = TestClient(app)
    card = a_proposal()
    app.state.confirm_gate.register(card)
    app.state.action_queue.offer(an_intent(), card, ranked("plan"), lambda *a: None)

    clock.passes(minutes=4)
    client.get("/queue")

    assert executor.records == [] and app.state.authorization.names() == []


# --- K3: initiative chosen at run time -----------------------------------------------------


def test_the_person_switches_initiative_policies_while_the_assistant_runs(extension) -> None:
    extension(lambda api: api.register_policy(UntilFree()))
    client = TestClient(bare_app())

    on = client.post("/initiative/policies", json={"active": ["until_free"]})
    assert on.status_code == 200 and on.json()["policies"] == ["study_hold", "pause", "until_free"]
    assert on.json()["registered"] == ["until_free"]
    assert client.post("/initiative/policies", json={"active": []}).json()["policies"] == ["study_hold", "pause"]

    for bad in ({"active": ["office_hours"]}, {"active": ["pause"]}, {"active": "until_free"}, {}):
        assert client.post("/initiative/policies", json=bad).status_code == 422, bad
    assert client.get("/initiative").json()["policies"] == ["study_hold", "pause"], "a refused change changes nothing"


# --- K4: Ask -------------------------------------------------------------------------------


def test_a_typed_request_in_the_chat_is_answered_while_a_policy_holds_everything(extension, monkeypatch) -> None:
    extension(lambda api: api.register_policy(UntilFree()))
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "until_free")
    from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
    from assistant.action.blank_reminder_gate import UpliftVerdict
    from assistant.action.skills import EmailDraft
    from conftest import make_claim
    from test_study_mode import EMAIL, LECTURE
    llm = FakeLLM({ProactiveReading: OFFER, ActionQueryDraft: ActionQueryDraft(query="supervision meeting"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="the professor's address"), EmailDraft: EMAIL})
    app = create_app(memory=FakeMemory([make_claim(text=LECTURE)]), llm=llm, registry=registry(), executor=DryRunExecutor(),
                     similarity_floor=0.0, press_window=NeverListens())
    client = TestClient(app)

    body = client.post("/chat", json={"message": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["queried"] is True
    assert client.get("/queue").json()["action"]["live"]["id"] == body["card"]["id"], "asked for: on screen, not held"


def test_a_proposal_waiting_unseen_is_never_put_to_the_authorization_policies() -> None:
    """Found by rule I8 on b2 (2026-12-07): a new candidate is "open" (not
    over) from the start, so registering a held note once started its window
    before anyone had seen it. `on_open` follows the queue's "open" only."""
    ledger = LifecycleLedger()
    opened: list[str] = []
    ledger.on_open = lambda card: opened.append(str(card.id))
    card = ledger.prepare(a_proposal(), decidable=True)
    ledger.note(card, "held")
    assert opened == [], "registered and held: not in front of the person"
    ledger.note(card, "open")
    ledger.note(card, "open")
    assert opened == [str(card.id)], "once, when it is shown"

    late = a_proposal()
    ledger.note(late, "open")                    # shown first, registered after (the order some paths use)
    ledger.prepare(late, decidable=True)
    assert opened[-1] == str(late.id)
