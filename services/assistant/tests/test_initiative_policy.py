"""The initiative policies (pipeline/initiative.py, 2026-11-15): WHEN a card
nobody asked for may be shown, as one interface the queue consults.

What is checked: the chain (order, first decision, a failing policy); the
core rule no policy can undo (what the person asked for is never held); that
the two built-in policies are today's Pause gate; and that a policy written
HERE, registered through the extension surface, holds a card past its
lifetime, lets it out when a signal flips or a key is pressed -- the same
card, with no model call and no memory search -- with no file of the package
knowing about it.

Time is a clock handed in (`SurfaceQueue(now=...)`, `create_app(now=...)`):
no test waits for a card to expire.
"""

from __future__ import annotations

import logging
import sys
import types
from datetime import datetime, timedelta, timezone

import pytest
from conftest import FakeLLM, FakeMemory, make_claim, registry
from fastapi.testclient import TestClient
from test_study_mode import EMAIL, LECTURE, OFFER, SAID
from test_surface_queue import a_card, an_intent, ranked

from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.execution import DryRunExecutor
from assistant.action.skills import EmailDraft
from assistant.app import create_app
from assistant.extension_api import Decision, ExtensionAPI, ExtensionError, InitiativeContext, InitiativePolicy
from assistant.pipeline import PauseGate, SurfaceQueue
from assistant.pipeline.initiative import PausePolicy, PolicyChain, Signals, StudyHoldPolicy, Verdict, default_chain
from assistant.pipeline.proactive_loop import ProactiveReading
from assistant.pipeline.surface_queue import share_slot


class Clock:
    """The injected clock: it moves only when a test moves it."""

    def __init__(self) -> None:
        self.at = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.at

    def passes(self, **how_long) -> None:
        self.at += timedelta(**how_long)


class UntilFree:
    """The throwaway policy: every unasked card waits until the host reports
    `free`; it must not expire meanwhile, and a key may bring it up."""

    name = "until_free"

    def __init__(self) -> None:
        self.asked: list[InitiativeContext] = []

    def decide(self, ctx: InitiativeContext) -> Decision:
        self.asked.append(ctx)
        if ctx.signals.get("free"):
            return Decision.passes()
        return Decision.hold("the person is busy", keep_alive=True, key_releasable=True)


class Says:
    """A policy with one fixed answer, which remembers that it was asked."""

    def __init__(self, name: str, decision: Decision) -> None:
        self.name, self.decision, self.asked = name, decision, 0

    def decide(self, ctx: InitiativeContext) -> Decision:
        self.asked += 1
        return self.decision


class Raises:
    name = "broken"

    def decide(self, ctx: InitiativeContext) -> Decision:
        raise RuntimeError("no calendar to read")


def never_composes(_intent, _candidates):
    raise AssertionError("a held card is shown as made: nothing is composed again")


def a_context(**signals) -> InitiativeContext:
    now = datetime.now(timezone.utc)
    return InitiativeContext(now=now, candidate=a_card(), intent=an_intent(user_initiated=False), waiting_since=now, signals=signals)


def unasked(queue: SurfaceQueue, card=None):
    card = card or a_card()
    return card, queue.offer(an_intent(user_initiated=False), card, ranked("a"), never_composes)


# --- the chain ---------------------------------------------------------------------


def test_the_first_decision_that_is_not_pass_wins_and_all_pass_means_release() -> None:
    first, second, third = (Says("a", Decision.passes()), Says("b", Decision.hold("b says wait", key_releasable=True)),
                            Says("c", Decision.release("c says go")))
    decision = PolicyChain([first, second, third]).decide(a_context())

    assert decision.holds and decision.reason == "b says wait" and decision.policy == "b" and decision.key_releasable
    assert (first.asked, second.asked, third.asked) == (1, 1, 0), "nobody after the one that decided is asked"

    go = PolicyChain([Says("c", Decision.release("c says go")), Says("b", Decision.hold("b says wait"))]).decide(a_context())
    assert go.verdict is Verdict.RELEASE and go.policy == "c", "a release ends the asking too"

    nobody = PolicyChain([Says("a", Decision.passes()), Says("d", Decision.passes())]).decide(a_context())
    assert nobody.verdict is Verdict.RELEASE and not nobody.holds
    assert PolicyChain().decide(a_context()).verdict is Verdict.RELEASE


def test_a_policy_is_appended_or_put_in_front_of_a_named_one() -> None:
    chain = PolicyChain([Says("a", Decision.passes()), Says("b", Decision.passes())])
    chain.add(Says("c", Decision.passes()))
    chain.add(Says("d", Decision.passes()), before="b")

    assert chain.names() == ["a", "d", "b", "c"]
    with pytest.raises(ValueError, match="'a' is already in the chain"):
        chain.add(Says("a", Decision.passes()))
    with pytest.raises(ValueError, match="before 'z', which is not in the chain"):
        chain.add(Says("e", Decision.passes()), before="z")
    with pytest.raises(ValueError, match="has a name and decide"):
        chain.add(object())
    assert isinstance(UntilFree(), InitiativePolicy) and not isinstance(object(), InitiativePolicy)


def test_a_policy_that_raises_counts_as_pass_and_is_logged_once(caplog) -> None:
    after = Says("after", Decision.hold("still asked"))
    chain = PolicyChain([Raises(), Says("none", None), after])

    with caplog.at_level(logging.WARNING, logger="assistant.pipeline.initiative"):
        decisions = [chain.decide(a_context()) for _ in range(3)]

    assert all(d.holds and d.policy == "after" for d in decisions) and after.asked == 3
    assert [r.getMessage().split(" failed")[0] for r in caplog.records] == ["initiative policy 'broken'", "initiative policy 'none'"]

    queue = SurfaceQueue(policies=PolicyChain([Raises()]))
    card, live = unasked(queue)
    assert live is card, "the queue goes on as if the broken policy were not there"


# --- the core rule -----------------------------------------------------------------


def test_what_the_person_asked_for_is_shown_under_a_policy_that_always_holds() -> None:
    always = Says("always", Decision.hold("never", keep_alive=True))
    recall, action = SurfaceQueue(policies=PolicyChain([always])), SurfaceQueue(policies=PolicyChain([always]), advance_on_dismiss=False)
    share_slot(recall, action)

    waiting, live = unasked(recall)
    assert live is None and recall.waiting_count() == 1 and always.asked > 0
    asked_so_far = always.asked

    answer = a_card("the answer")
    assert recall.offer(an_intent(user_initiated=True), answer, ranked("a"), never_composes) is answer
    assert always.asked == asked_so_far, "the policy is not even asked about it"
    recall.dismiss(str(answer.id), reason="skip")
    assert recall.current() is None and recall.waiting_count() == 1, "the unasked one is still held"


# --- the built-in policies are today's Pause gate ---------------------------------


def test_the_default_chain_answers_as_the_pause_gate_does() -> None:
    at = [0.0]
    gate = PauseGate(quiet_seconds=4.0, clock=lambda: at[0])
    chain = default_chain(gate)
    assert chain.names() == ["study_hold", "pause"] and chain.signals.pause_gate is gate
    assert isinstance(SurfaceQueue(pause_gate=gate).policies, PolicyChain), "no chain given: built from the gate"

    def shown(user_initiated: bool) -> bool:
        card = a_card()
        return SurfaceQueue(pause_gate=gate).offer(an_intent(user_initiated=user_initiated), card, ranked("a"), never_composes) is card

    def same_as_the_gate(state: str) -> list[bool]:
        answers = [shown(True), shown(False)]
        assert answers == [gate.is_open(an_intent(user_initiated=True)), gate.is_open(an_intent(user_initiated=False))], state
        return answers

    assert same_as_the_gate("nothing heard yet") == [True, True]
    gate.observe(an_intent(transcript="someone speaks").situation)
    at[0] = 1.0
    assert same_as_the_gate("someone is talking") == [True, False]
    assert chain.decide(a_context()).policy == "pause"
    at[0] = 5.0
    assert same_as_the_gate("quiet for long enough") == [True, True]
    gate.hold(True)
    assert same_as_the_gate("the call is playing") == [True, False]
    assert chain.decide(a_context()).policy == "study_hold" and not chain.decide(a_context()).keep_alive
    gate.observe(an_intent(transcript="the call goes on").situation)
    gate.hold(False)
    assert same_as_the_gate("the call ended: at once, no quiet seconds") == [True, True]
    assert StudyHoldPolicy(gate).decide(a_context()).verdict is Verdict.PASS and PausePolicy(gate).decide(a_context()).verdict is Verdict.PASS


def test_under_the_default_chain_a_waiting_card_expires_and_no_card_is_key_releasable() -> None:
    clock = Clock()
    gate = PauseGate()
    gate.hold(True)
    queue = SurfaceQueue(pause_gate=gate, now=clock)
    card, live = unasked(queue)
    assert live is None and len(queue.held()) == 1 and queue.held(key_releasable=True) == []

    clock.passes(seconds=91)   # the card lives 90 s
    assert queue.waiting_count() == 0 and queue.records[-1].disposition == "expired"
    assert queue.records[-1].reason == "the moment passed while it waited"


# --- the signals -------------------------------------------------------------------


def test_the_signals_are_read_only_and_the_gates_clock_is_read_only_when_asked() -> None:
    gate = PauseGate(clock=iter([0.0, 7.0]).__next__)   # one read to observe, one more and no further
    signals = Signals(gate)
    situation = an_intent(transcript="about the deploy").situation.model_copy(update={"app_name": "Zoom", "window_name": "Weekly sync"})
    signals.observe(situation)
    signals.observe(an_intent(transcript="about the deploy").situation)   # app and window unknown: the last known stay

    view = signals.view()
    assert (view["app_name"], view["window_name"], view["transcript"], view["study_hold"]) == ("Zoom", "Weekly sync", "about the deploy", False)
    assert view["quiet_seconds"] == 7.0, "read from the gate now, not kept"
    assert set(view) == {"quiet_seconds", "study_hold", "app_name", "window_name", "transcript"} and len(view) == 5
    with pytest.raises(TypeError):
        view["study_hold"] = True

    signals.report({"do_not_disturb": True, "meeting_active": False})
    assert view["do_not_disturb"] is True and view.get("meeting_active") is False and view.get("unknown") is None
    with pytest.raises(ValueError, match="the core keeps quiet_seconds, study_hold"):
        signals.report({"study_hold": True, "quiet_seconds": 0, "focus": True})
    assert "focus" not in view and view["study_hold"] is False, "a refused report changes nothing"


# --- a policy from outside, on the queue -------------------------------------------


def test_a_held_card_outlives_its_lifetime_and_comes_out_as_made_when_the_signal_flips() -> None:
    clock, policy = Clock(), UntilFree()
    chain = default_chain(PauseGate(quiet_seconds=0.0))
    chain.add(policy)
    queue = SurfaceQueue(policies=chain, now=clock)
    card = a_card("the deploy moved to friday", ttl=90.0)
    lifetime = card.expires_at - card.created_at

    _, live = unasked(queue, card)
    assert live is None and queue.waiting_count() == 1
    ctx = policy.asked[0]
    assert ctx.now == clock.at and ctx.waiting_since == clock.at and ctx.candidate is card and not ctx.intent.user_initiated
    assert [(order >= 0, card_id, hold.policy, hold.reason) for order, card_id, hold in queue.held(key_releasable=True)] == \
        [(True, str(card.id), "until_free", "the person is busy")]

    clock.passes(hours=10)   # a night: far past its 90 s
    assert queue.current() is None and queue.waiting_count() == 1, "held, not expired"
    assert policy.asked[-1].waiting_since == clock.at - timedelta(hours=10)

    chain.signals.report({"free": True})
    shown = queue.current()

    assert shown is card and shown.text == "the deploy moved to friday", "the same card, id and content"
    assert shown.expires_at == clock.at + lifetime, "its lifetime starts when the hold ends"
    assert [r.disposition for r in queue.records] == ["queued", "live"] and queue.held() == []
    clock.passes(seconds=91)
    assert queue.current() is None and queue.records[-1].disposition == "expired", "and then it lives as any card"


def test_a_hold_without_keep_alive_lets_the_card_expire_as_before() -> None:
    clock = Clock()
    queue = SurfaceQueue(policies=PolicyChain([Says("plain", Decision.hold("wait", key_releasable=True))]), now=clock)
    unasked(queue)

    clock.passes(seconds=91)
    assert queue.waiting_count() == 0 and queue.records[-1].disposition == "expired"


def test_when_the_keeping_hold_ends_under_another_hold_the_lifetime_starts_again_once() -> None:
    clock, policy = Clock(), UntilFree()
    chain = PolicyChain([policy, Says("talk", Decision.hold("someone is talking"))])
    queue = SurfaceQueue(policies=chain, now=clock)
    card, _ = unasked(queue)
    lifetime = card.expires_at - card.created_at

    clock.passes(hours=3)
    chain.signals.report({"free": True})
    assert queue.waiting_count() == 1 and card.expires_at == clock.at + lifetime, "the keeping hold just ended"
    clock.passes(seconds=91)
    assert queue.waiting_count() == 0 and queue.records[-1].disposition == "expired", "the other hold does not keep it"


def test_release_shows_a_held_card_early_with_a_fresh_lifetime() -> None:
    clock, policy = Clock(), UntilFree()
    queue = SurfaceQueue(policies=PolicyChain([policy]), now=clock)
    card, _ = unasked(queue)
    lifetime = card.expires_at - card.created_at
    clock.passes(seconds=30)   # still inside its lifetime, and still held

    (_, card_id, _), = queue.held(key_releasable=True)
    assert queue.release(lambda c: str(c.id) == card_id) is card

    assert queue.current() is card and card.expires_at == clock.at + lifetime
    assert queue.held() == [] and [r.disposition for r in queue.records] == ["queued", "live"]


def test_a_card_one_path_holds_does_not_keep_the_other_paths_card_back() -> None:
    class RecallWaits:
        name = "recall_waits"

        def decide(self, ctx: InitiativeContext) -> Decision:
            return Decision.hold("answers wait") if ctx.intent.kind == "recall" else Decision.passes()

    chain = PolicyChain([RecallWaits()])
    recall, action = SurfaceQueue(policies=chain), SurfaceQueue(policies=chain, advance_on_dismiss=False)
    share_slot(recall, action)
    unasked(recall)   # offered first, and held
    draft = a_card("a draft")
    intent = an_intent(user_initiated=False).model_copy(update={"kind": "action"})

    assert action.offer(intent, draft, ranked("a"), never_composes) is draft, "offered later, but the earlier one may not be shown"
    assert recall.current() is None and recall.waiting_count() == 1


# --- registration ------------------------------------------------------------------


@pytest.fixture
def extension(monkeypatch):
    """An extension module made in the test: `register(api)` registers the
    policies handed in. Named in ASSISTANT_EXTENSIONS; gone afterwards."""
    monkeypatch.delenv("ASSISTANT_INITIATIVE_POLICIES", raising=False)

    def install(*policies, before=None, name: str = "val_ext_policy") -> str:
        module = types.ModuleType(name)
        module.register = lambda api: [api.register_policy(policy, before=before) for policy in policies]
        monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setenv("ASSISTANT_EXTENSIONS", name)
        return name

    return install


def bare_app(**kw):
    return create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(), **kw)


def test_register_policy_refuses_a_taken_name_and_a_thing_that_is_no_policy() -> None:
    api = ExtensionAPI(registry())
    api.register_policy(UntilFree(), before="pause")

    assert list(api.policies) == ["until_free"] and api.policies["until_free"][1] == "pause"
    with pytest.raises(ValueError, match="'until_free' is already registered"):
        api.register_policy(UntilFree())
    with pytest.raises(ValueError, match="has a name and decide"):
        api.register_policy(object())


def test_the_environment_selects_the_registered_policies_and_their_order(extension, monkeypatch) -> None:
    extension(UntilFree(), Says("meeting", Decision.passes()))

    assert bare_app().state.initiative.names() == ["study_hold", "pause"], "registered is not switched on"

    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", " meeting , until_free ,")
    app = bare_app()
    assert app.state.initiative.names() == ["study_hold", "pause", "meeting", "until_free"]
    assert app.state.recall_queue.policies is app.state.initiative and app.state.action_queue.policies is app.state.initiative

    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "until_free<pause,meeting<study_hold")
    assert bare_app().state.initiative.names() == ["meeting", "study_hold", "until_free", "pause"]


def test_a_policy_registered_with_a_position_takes_it(extension, monkeypatch) -> None:
    extension(UntilFree(), before="pause")
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "until_free")

    assert bare_app().state.initiative.names() == ["study_hold", "until_free", "pause"]


def test_a_name_nothing_registered_stops_the_start_with_an_error_that_names_it(extension, monkeypatch) -> None:
    extension(UntilFree())

    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "until_free,office_hours")
    with pytest.raises(ExtensionError, match=r"names 'office_hours', which no extension registered \(registered: until_free; built in: study_hold, pause"):
        bare_app()
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "until_free<office_hours")
    with pytest.raises(ExtensionError, match="asks to go before 'office_hours', which is not in the chain"):
        bare_app()
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "pause")
    with pytest.raises(ExtensionError, match="names 'pause', which no extension registered"):
        bare_app()


# --- the app: a policy from outside, end to end ------------------------------------


class NeverListens:
    """A press window that must not be asked: a held card needs no words."""

    def collect(self, *args, **kwargs):
        raise AssertionError("the press listened")

    collect_correction = collect


@pytest.fixture
def held(extension, monkeypatch):
    """The app with the throwaway policy switched on from outside, an
    injected clock, and one email nobody pressed for, made by the proactive
    loop and held. Yields (client, llm, memory, clock, the held card)."""
    extension(UntilFree())
    monkeypatch.setenv("ASSISTANT_INITIATIVE_POLICIES", "until_free")
    llm = FakeLLM({ProactiveReading: OFFER, ActionQueryDraft: ActionQueryDraft(query="supervision meeting"),
                   UpliftVerdict: UpliftVerdict(uplift=True, what="the professor's address"), EmailDraft: EMAIL})
    memory = FakeMemory([make_claim(text=LECTURE)])
    clock = Clock()
    app = create_app(memory=memory, llm=llm, registry=registry(), executor=DryRunExecutor(), similarity_floor=0.0,
                     press_window=NeverListens(), proactive=True, now=clock)
    app.state.pause_gate.quiet_seconds = 0.0   # the policy is what is tested, not the pause in the talk
    loop = app.state.proactive_loop
    loop.read = lambda s, e: [dict(SAID, start_time=(e - timedelta(seconds=20)).isoformat(), end_time=(e - timedelta(seconds=16)).isoformat())]
    assert loop.tick().startswith("offer_action: offered"), loop.last
    client = TestClient(app)
    queue = client.get("/queue").json()
    assert queue["action"]["live"] is None and queue["action"]["waiting"] == 1, "made, and held"
    assert ("T2", "EmailDraft") in llm.calls, "the card was written when its moment came"
    (_, card_id, _), = app.state.action_queue.held()
    card = next(e.surfaceable for e in app.state.action_queue._waiting if str(e.surfaceable.id) == card_id)
    return client, llm, memory, clock, card


def test_a_card_held_overnight_is_shown_when_the_signal_flips_with_no_new_call(held) -> None:
    client, llm, memory, clock, card = held
    made = card.model_dump(mode="json")
    lifetime = card.expires_at - card.created_at
    calls, queries = list(llm.calls), len(memory.queries)

    clock.passes(hours=10)
    state = client.get("/initiative").json()
    assert state["policies"] == ["study_hold", "pause", "until_free"] and (state["held"], state["key_releasable"]) == (1, 1)
    queue = client.get("/queue").json()
    assert queue["action"]["live"] is None and queue["action"]["waiting"] == 1, "its five minutes passed hours ago: held, not expired"
    assert not [r for r in queue["records"] if r["disposition"] == "expired"]

    flipped = client.post("/initiative/signals", json={"free": True})
    assert flipped.status_code == 200 and flipped.json()["signals"]["free"] is True and flipped.json()["held"] == 0
    live = client.get("/queue").json()["action"]["live"]

    assert live is not None and live["id"] == made["id"], "the same card"
    assert live["content"] == made["content"] and live["component"] == "EmailDraft" and live["source_claim_ids"] == made["source_claim_ids"]
    assert llm.calls == calls and len(memory.queries) == queries, "shown as made: no model call, no memory search"
    assert card.expires_at == clock.at + lifetime, "a fresh lifetime"
    out = client.post("/confirm", json={"proposal_id": live["id"], "approved": True}).json()
    assert out["outcome"]["outcome"] == "approved", "a draft held overnight can still be approved"


def test_the_key_brings_the_held_card_up_early_without_listening_or_asking_anything(held) -> None:
    client, llm, memory, clock, card = held
    lifetime = card.expires_at - card.created_at
    calls, queries = list(llm.calls), len(memory.queries)
    clock.passes(hours=10)

    body = client.post("/press", json={"kind": "auto"}).json()

    assert body["card"] and body["card"]["id"] == str(card.id) and body["card"]["content"]["subject"] == "Architecture diagram"
    assert body["trace"] == {"read": "held", "routed_to": "action", "policy": "until_free", "reason": "the person is busy"}
    assert body["queried"] is False and llm.calls == calls and len(memory.queries) == queries
    assert client.get("/queue").json()["action"]["live"]["id"] == str(card.id), "on screen, the policy still holding"
    assert card.expires_at == clock.at + lifetime
    assert client.get("/initiative").json()["held"] == 0


def test_queue_release_brings_the_held_card_up_and_answers_nothing_when_none_is_held(held) -> None:
    client, llm, memory, clock, card = held
    calls, queries = list(llm.calls), len(memory.queries)

    body = client.post("/queue/release").json()

    assert body["card"]["id"] == str(card.id) and (body["routed_to"], body["policy"], body["reason"]) == ("action", "until_free", "the person is busy")
    assert llm.calls == calls and len(memory.queries) == queries
    assert client.get("/queue").json()["action"]["live"]["id"] == str(card.id)
    assert client.post("/queue/release").json() == {"card": None}, "nothing more is held"


def test_a_typed_request_is_answered_at_once_and_the_held_card_stays_held(held) -> None:
    client, llm, _, _, card = held

    body = client.post("/press", json={"kind": "auto", "request": "email marianella the architecture diagram"}).json()

    assert body["card"] and body["card"]["id"] != str(card.id) and body["queried"] is True, "asked for: never held"
    assert body["trace"].get("read") != "held"
    assert client.get("/queue").json()["action"]["waiting"] == 1 and client.get("/initiative").json()["held"] == 1


def test_with_the_built_in_policies_nothing_is_key_releasable_and_a_release_answers_nothing(extension) -> None:
    app = bare_app(press_window=NeverListens())
    client = TestClient(app)
    gate = app.state.pause_gate
    gate.hold(True)
    card, live = unasked(app.state.recall_queue)

    assert live is None
    assert client.post("/queue/release").json() == {"card": None}
    state = client.get("/initiative").json()
    assert state["policies"] == ["study_hold", "pause"] and (state["held"], state["key_releasable"]) == (1, 0)
    gate.hold(False)
    assert client.get("/queue").json()["recall"]["live"]["id"] == str(card.id), "today's way out: the hold ends"


# --- the signals, over HTTP --------------------------------------------------------


def test_the_host_reports_signals_and_the_core_keeps_its_own(extension) -> None:
    app = bare_app()
    client = TestClient(app)

    state = client.get("/initiative").json()
    assert state["signals"] == {"quiet_seconds": None, "study_hold": False, "app_name": None, "window_name": None, "transcript": ""}

    reported = client.post("/initiative/signals", json={"do_not_disturb": True, "meeting_active": False})
    assert reported.status_code == 200
    assert reported.json()["signals"]["do_not_disturb"] is True and reported.json()["signals"]["meeting_active"] is False
    assert app.state.initiative.signals["do_not_disturb"] is True

    refused = client.post("/initiative/signals", json={"study_hold": True})
    assert refused.status_code == 422 and "the core keeps study_hold" in refused.json()["detail"]
    assert client.post("/initiative/signals", json=["not", "an", "object"]).status_code == 422

    client.post("/recall", json={"transcript": "talking about the deploy", "app_name": "Zoom", "window_name": "Weekly sync"})
    client.post("/study/hold", json={"hold": True, "source": "call"})
    signals = client.get("/initiative").json()["signals"]
    assert (signals["app_name"], signals["window_name"], signals["study_hold"]) == ("Zoom", "Weekly sync", True)
    assert "talking about the deploy" in signals["transcript"] and signals["quiet_seconds"] is not None
    client.post("/study/hold", json={"hold": False, "source": "call"})
    assert client.get("/initiative").json()["signals"]["study_hold"] is False
