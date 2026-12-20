"""The **initiative policy contract**: one suite, run on every policy in the
chain the app builds (the *Queue + pause gate* box of
assistant-architecture.svg; `pipeline/initiative.py`, architecture.md section
8, "one at a time"): the built-in `study_hold` and `pause`, and whatever
`ASSISTANT_EXTENSIONS` registers and `ASSISTANT_INITIATIVE_POLICIES` names.

The pattern of `services/memory/tests/test_store_contract.py`: every policy
passes the same assertions unmodified. Part of the frozen core: an extension
does not edit the suite it has to pass.

    COMPOSE_PROJECT_NAME=val docker compose run --rm \\
        -e ASSISTANT_EXTENSIONS=extensions.<module> -e ASSISTANT_INITIATIVE_POLICIES=<name> \\
        assistant-test python -m pytest tests/contracts -q

What a policy must do, to pass:

- answer with a `Decision`, for a card nobody asked for and for one the
  person asked for (it is not consulted about the second, and may be asked);
- read the time from its context (`ctx.now`), never from the wall clock;
- give the same answer to the same context;
- leave what the person asked for on screen, whatever it answers;
- when it holds a card with `keep_alive`: the card outlives its lifetime
  while held and, once released, is the same candidate (id, revision,
  content, evidence), shown with no model call and no memory search.

**The states a policy is asked in** (`worlds`): every hour of one week, the
study's call playing, someone talking, and the signal states the author
names. A policy that reads a host signal says which values to try in

    POLICY_CONTRACT_SIGNALS='[{"do_not_disturb": true}, {"do_not_disturb": false}]'

(a JSON list of objects, passed with `-e` like the two settings above; a
script switch of this suite, not a setting of the service). Each state sets
the signals it names and clears every other signal named in the list. The
`keep_alive` tests need a state in which the policy holds and one in which it
lets go (or a hold a key may release); a policy that never holds with
`keep_alive` in the states tried is skipped there, with the reason.

**What "never reads the wall clock" can see**: the names `time`, `datetime`
and `date` (the modules, the classes, the clock functions imported by name)
in the module that defines the policy answer with an error while it decides.
A clock read in another module the policy calls is not seen.
"""

from __future__ import annotations

import datetime as datetime_module
import json
import os
import sys
import time as time_module
import types
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterator, Mapping, Optional

import litellm
import pytest
from conftest import FakeLLM, FakeMemory

from assistant.action.action_proposal import ActionProposal
from assistant.app import create_app
from assistant.models import Intent, Situation
from assistant.pipeline.initiative import Decision, InitiativeContext, PolicyChain, Verdict
from assistant.pipeline.lifecycle import LifecycleLedger
from assistant.pipeline.surface_queue import SurfaceQueue
from assistant.recall.recall_card import RecallCard

T0 = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)   # a Monday
LIFETIME = timedelta(seconds=2)
SIGNAL_STATES: list[dict[str, Any]] = json.loads(os.environ.get("POLICY_CONTRACT_SIGNALS", "") or "[]")
SIGNAL_NAMES = sorted({name for state in SIGNAL_STATES for name in state})


class Clock:
    """The injected clock: it moves only when the suite moves it."""

    def __init__(self) -> None:
        self.at = T0

    def __call__(self) -> datetime:
        return self.at


def _built(**kw):
    """The app as the daemon builds it from the environment."""
    return create_app(memory=FakeMemory([]), llm=FakeLLM({}), **kw)


# The policies under contract: read once, when the suite is collected.
NAMES = _built().state.initiative.names()


@dataclass
class Rig:
    policy: Any
    app: Any
    clock: Clock

    @property
    def signals(self):
        return self.app.state.initiative.signals


@pytest.fixture(params=NAMES)
def rig(request) -> Rig:
    clock = Clock()
    app = _built(now=clock)
    # The built-in gate's own clock, injected like the queue's.
    app.state.pause_gate._clock = lambda: clock.at.timestamp()
    return Rig(next(p for p in app.state.initiative.policies() if p.name == request.param), app, clock)


# --- the states a policy is asked in ---------------------------------------------------


@dataclass(frozen=True)
class World:
    label: str
    at: datetime = T0
    call: bool = False        # the study's call is playing (the built-in hold)
    talking: bool = False     # someone has just spoken (the built-in pause)
    signals: Mapping[str, Any] = field(default_factory=dict)   # what the host reports


def worlds(start: datetime = T0) -> Iterator[World]:
    yield World("as built", start)
    yield World("the study's call is playing", start, call=True)
    yield World("someone is talking", start, talking=True)
    for state in SIGNAL_STATES:
        yield World(f"the host reports {json.dumps(state)}", start, signals=state)
    for hours in range(1, 7 * 24):
        yield World(f"{hours} h later", start + timedelta(hours=hours))


def enter(rig: Rig, world: World) -> None:
    rig.clock.at = world.at
    gate = rig.app.state.pause_gate
    gate.hold(world.call)
    gate._last_change_at = world.at.timestamp() if world.talking else None
    rig.signals.set("study_hold", world.call)
    rig.signals.report({**{name: None for name in SIGNAL_NAMES}, **world.signals})


def an_intent(user_initiated: bool, at: datetime = T0) -> Intent:
    return Intent(kind="action", situation=Situation(as_of=at, app_name="Zoom", window_name="Weekly sync",
                                                     recent_transcript="them: so when are we shipping, Leonardo?"),
                  user_initiated=user_initiated)


def a_draft(intent: Intent, at: datetime) -> ActionProposal:
    return ActionProposal(intent_id=intent.id, created_at=at, expires_at=at + LIFETIME, skill="email", component="EmailDraft",
                          content={"to": ["sarah@example.org"], "subject": "Deploy date", "body": "Friday."}, source_claim_ids=["c1"])


def an_answer(intent: Intent, at: datetime) -> RecallCard:
    return RecallCard(intent_id=intent.id, created_at=at, expires_at=at + LIFETIME, form="value", text="the deploy moved to friday")


def asked(rig: Rig, world: World, make=a_draft, user_initiated: bool = False, waiting_since: Optional[datetime] = None):
    """The policy's own answer about one candidate in one state."""
    enter(rig, world)
    intent = an_intent(user_initiated, world.at)
    return rig.policy.decide(InitiativeContext(now=world.at, candidate=make(intent, world.at), intent=intent,
                                               waiting_since=waiting_since or world.at, signals=rig.signals.view()))


def never_composes(_intent, _candidates):
    raise AssertionError("a held card is shown as it was made: nothing is composed again")


def a_queue(rig: Rig) -> SurfaceQueue:
    """A queue that asks this policy and no other, on the app's signals and clock."""
    return SurfaceQueue(pause_gate=rig.app.state.pause_gate, policies=PolicyChain([rig.policy], signals=rig.signals),
                        now=rig.clock, ledger=LifecycleLedger(now=rig.clock))


# --- the policies asked for are the ones under contract ---------------------------------


def test_every_policy_the_environment_names_is_in_the_chain() -> None:
    """A failing extension is left out of the app, so the suite would pass
    without ever running on its policy: here it fails instead."""
    app = _built()
    failed = {row["module"]: row["reason"] for row in app.state.extensions.report if row["status"] != "loaded"}
    assert not failed and not app.state.extensions.left_out, f"not loaded: {failed}; left out: {app.state.extensions.left_out}"
    wanted = [item.partition("<")[0].strip() for item in os.environ.get("ASSISTANT_INITIATIVE_POLICIES", "").split(",") if item.strip()]
    assert set(wanted) <= set(NAMES)


# --- a Decision, for what nobody asked for and for what the person asked for -------------


def test_decide_answers_with_a_decision(rig) -> None:
    for world in worlds():
        for make in (a_draft, an_answer):
            for user_initiated in (False, True):
                decision = asked(rig, world, make, user_initiated)
                where = f"{rig.policy.name}, {world.label}, {make.__name__}, {'asked for' if user_initiated else 'unasked'}"
                assert isinstance(decision, Decision), f"{where}: {decision!r} is not a Decision"
                assert isinstance(decision.verdict, Verdict) and isinstance(decision.reason, str), where
                assert isinstance(decision.keep_alive, bool) and isinstance(decision.key_releasable, bool), where
                assert not decision.holds or decision.reason.strip(), f"{where}: a hold says why"


# --- the time is the context's -----------------------------------------------------------

CLOCK_READS = ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns", "localtime", "gmtime")


def _reads(what: str):
    def read(*args, **kwargs):
        raise AssertionError(f"the policy read the wall clock ({what}); the time is ctx.now")
    return read


class _Same(type):
    """`isinstance(x, datetime)` in the policy's module stays true of a real datetime."""

    def __instancecheck__(cls, obj) -> bool:
        return isinstance(obj, cls.__mro__[1])


class _DateTime(datetime, metaclass=_Same):
    now = utcnow = today = classmethod(lambda cls, *a, **k: _reads("datetime.now")())


class _Date(date, metaclass=_Same):
    today = classmethod(lambda cls, *a, **k: _reads("date.today")())


def _like(module, **changed):
    return types.SimpleNamespace(**{**{name: getattr(module, name) for name in dir(module)}, **changed})


def without_a_wall_clock(monkeypatch, policy) -> None:
    """Every way to the wall clock by name, in the module that defines the policy, raises."""
    module = sys.modules[type(policy).__module__]
    for name, value in list(vars(module).items()):
        if value is time_module:
            monkeypatch.setattr(module, name, _like(time_module, **{f: _reads(f"time.{f}") for f in CLOCK_READS}))
        elif value is datetime_module:
            monkeypatch.setattr(module, name, _like(datetime_module, datetime=_DateTime, date=_Date))
        elif value is datetime:
            monkeypatch.setattr(module, name, _DateTime)
        elif value is date:
            monkeypatch.setattr(module, name, _Date)
        elif any(value is getattr(time_module, f) for f in CLOCK_READS):
            monkeypatch.setattr(module, name, _reads(name))


def test_it_never_reads_the_wall_clock(rig, monkeypatch) -> None:
    without_a_wall_clock(monkeypatch, rig.policy)
    for world in worlds():
        for user_initiated in (False, True):
            assert isinstance(asked(rig, world, a_draft, user_initiated), Decision)


def test_it_gives_the_same_answer_to_the_same_context(rig) -> None:
    for world in worlds():
        for make in (a_draft, an_answer):
            first, second = asked(rig, world, make), asked(rig, world, make)
            assert first == second, f"{rig.policy.name}, {world.label}: {first} then {second}"


# --- what the person asked for is shown --------------------------------------------------


def test_a_requested_candidate_is_shown_whatever_it_answers(rig) -> None:
    for world in worlds():
        said = asked(rig, world, a_draft, user_initiated=True)
        queue, intent = a_queue(rig), an_intent(user_initiated=True, at=world.at)
        card = a_draft(intent, world.at)

        shown = queue.offer(intent, card, [], never_composes)

        assert shown is card and queue.current() is card, f"{rig.policy.name}, {world.label}: it answered {said} and the card is not on screen"
        assert queue.held() == [] and queue.waiting_count() == 0


# --- a hold with keep_alive ---------------------------------------------------------------


def _held(rig: Rig):
    """A state in which the policy holds an unasked card with keep_alive, now
    and still when the card's lifetime is over; the queue, the card held
    there, the hold, and the card as it was made (before any policy saw it).
    Skips when there is no such state."""
    over = LIFETIME + timedelta(seconds=1)
    for world in worlds():
        now, later = asked(rig, world), asked(rig, replace(world, at=world.at + over), waiting_since=world.at)
        if now.holds and now.keep_alive and later.holds and later.keep_alive:
            break
    else:
        pytest.skip(f"{rig.policy.name} holds no card with keep_alive in the states tried (each hour of a week, the study's call, "
                    f"someone talking, POLICY_CONTRACT_SIGNALS={json.dumps(SIGNAL_STATES)}): nothing to keep alive")
    enter(rig, world)
    queue, intent = a_queue(rig), an_intent(user_initiated=False, at=world.at)
    card = a_draft(intent, world.at)
    made = _as_made(card)
    queue.ledger.prepare(card, decidable=True)
    assert queue.offer(intent, card, [], never_composes) is None, "held: not on screen"
    return world, queue, card, now, made


def _as_made(card) -> dict[str, Any]:
    """Everything of a card but when it expires (a hold that ends starts its lifetime again)."""
    return card.model_dump(mode="json", exclude={"expires_at"})


def test_a_candidate_it_holds_with_keep_alive_survives_past_its_lifetime(rig) -> None:
    world, queue, card, _, made = _held(rig)

    enter(rig, replace(world, at=card.expires_at + timedelta(seconds=1)))

    assert queue.current() is None and queue.waiting_count() == 1, "past its lifetime, still waiting and not shown"
    assert _as_made(card) == made, "held, not changed"
    assert [r.disposition for r in queue.records] == ["queued"] and queue.ledger.state(card) == "held"
    assert [h[1] for h in queue.held()] == [str(card.id)]


def test_released_it_is_the_same_candidate_and_nothing_is_asked_again(rig, monkeypatch) -> None:
    world, queue, card, hold, made = _held(rig)
    monkeypatch.setattr(litellm, "completion", lambda *a, **k: pytest.fail("a model call"))
    enter(rig, replace(world, at=card.expires_at + timedelta(seconds=1)))
    assert queue.current() is None
    waited = rig.clock.at

    for free in worlds(waited):
        if not asked(rig, free, waiting_since=world.at).holds:
            enter(rig, free)
            shown = queue.current()
            break
    else:
        if not hold.key_releasable:
            pytest.skip(f"{rig.policy.name} lets go in none of the states tried and no key may release its hold")
        enter(rig, replace(world, at=waited))
        shown = queue.release(lambda _card: True)

    assert shown is card, "the card that was held, as it was made"
    assert _as_made(card) == made, "the same id, candidate, revision, content and evidence"
    assert card.expires_at > rig.clock.at, "its lifetime starts again when it is shown"
    assert queue.ledger.state(card) == "open" and queue.ledger.card(candidate_id=str(card.candidate_id)) is card
    assert rig.app.state.memory.queries == [] and rig.app.state.request_reader.llm.calls == [], "no memory search, no model call"
