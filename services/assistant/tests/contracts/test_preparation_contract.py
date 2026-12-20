"""The **preparation policy contract** (architecture v2): one suite, run on
every preparation policy the app builds from the environment (the *Proactive
loop* box of assistant-architecture.svg; `pipeline/preparation.py`;
validation/SCENARIOS-v2.md K1): whatever `ASSISTANT_EXTENSIONS` registers and
`ASSISTANT_PREPARATION_POLICIES` names. There is no built-in one, so with
nothing named the suite has nothing to run on and says so.

Part of the frozen core: an extension does not edit the suite it has to pass.

    COMPOSE_PROJECT_NAME=val docker compose run --rm \\
        -e ASSISTANT_EXTENSIONS=extensions.<module> -e ASSISTANT_PREPARATION_POLICIES=<name> \\
        assistant-test python -m pytest tests/contracts -q

What a policy must do, to pass:

- answer with a `PreparationDecision` in every state it is asked in;
- read the time from its context (`ctx.now`), never from the wall clock;
- give the same answer to the same context;
- in the loop, defer at most: whatever it answers, the loop never reads
  more often than its own rations allow, and the speech of a deferred round
  is read by a later one.

**The states** (`worlds`): every hour of one week; speech just heard, heard a
minute ago, none; no earlier reading, and an hour full of them; and the
signal states named in POLICY_CONTRACT_SIGNALS (as for initiative policies).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Mapping, Optional

import pytest
from conftest import FakeLLM, FakeMemory
from test_policy_contract import without_a_wall_clock

from assistant.app import create_app
from assistant.models import Situation
from assistant.pipeline.preparation import PreparationChain, PreparationContext, PreparationDecision
from assistant.pipeline.proactive_loop import ProactiveLoop, ProactiveReader, ProactiveReading

T0 = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)   # a Monday
SIGNAL_STATES: list[dict[str, Any]] = json.loads(os.environ.get("POLICY_CONTRACT_SIGNALS", "") or "[]")


def _built(**kw):
    return create_app(memory=FakeMemory([]), llm=FakeLLM({}), **kw)


NAMES = _built().state.preparation.names()


@pytest.fixture(params=NAMES or [pytest.param(None, marks=pytest.mark.skip(reason="no preparation policy is named"))])
def policy(request):
    app = _built()
    return next(p for p in app.state.preparation.policies() if p.name == request.param), app


@dataclass(frozen=True)
class World:
    label: str
    at: datetime
    heard_ago: Optional[float]
    readings: tuple[datetime, ...] = ()
    signals: Mapping[str, Any] = field(default_factory=dict)


def worlds() -> Iterator[World]:
    for hours in range(0, 7 * 24):
        at = T0 + timedelta(hours=hours)
        yield World(f"{hours} h, just heard", at, 1.0)
        yield World(f"{hours} h, heard a minute ago", at, 60.0)
    yield World("nothing heard", T0, None)
    yield World("an hour full of readings", T0, 60.0, tuple(T0 - timedelta(minutes=m) for m in range(0, 60, 2)))
    for state in SIGNAL_STATES:
        yield World(f"the host reports {json.dumps(state)}", T0, 60.0, signals=state)


def context(world: World) -> PreparationContext:
    heard = world.at - timedelta(seconds=world.heard_ago) if world.heard_ago is not None else None
    situation = Situation(as_of=world.at, app_name="Zoom", window_name="Weekly sync",
                          recent_transcript="them: so when are we shipping, Leonardo?")
    return PreparationContext(now=world.at, situation=situation, unread_since=heard, last_heard=heard,
                              readings=world.readings, signals=dict(world.signals))


def test_every_policy_the_environment_names_is_in_the_chain() -> None:
    app = _built()
    failed = {row["module"]: row["reason"] for row in app.state.extensions.report if row["status"] != "loaded"}
    assert not failed and not app.state.extensions.left_out, f"not loaded: {failed}; left out: {app.state.extensions.left_out}"
    wanted = [n.strip() for n in os.environ.get("ASSISTANT_PREPARATION_POLICIES", "").split(",") if n.strip()]
    assert set(wanted) <= set(NAMES)


def test_decide_answers_with_a_preparation_decision(policy) -> None:
    p, _ = policy
    for world in worlds():
        decision = p.decide(context(world))
        assert isinstance(decision, PreparationDecision), f"{p.name}, {world.label}: {decision!r}"


def test_it_never_reads_the_wall_clock(policy, monkeypatch) -> None:
    p, _ = policy
    without_a_wall_clock(monkeypatch, p)
    for world in worlds():
        p.decide(context(world))


def test_it_gives_the_same_answer_to_the_same_context(policy) -> None:
    p, _ = policy
    for world in worlds():
        assert p.decide(context(world)) == p.decide(context(world)), f"{p.name}, {world.label}"


def test_in_the_loop_it_only_defers_and_nothing_said_is_lost(policy) -> None:
    """The loop with this policy alone, on two minutes of a scripted room
    with a line every 10 s, then two minutes of silence: it reads no more
    often than without the policy, and every line reaches a reading."""
    p, _ = policy
    lines = [{"start_time": (T0 + timedelta(seconds=s)).isoformat(), "end_time": (T0 + timedelta(seconds=s + 4)).isoformat(),
              "text": f"line {s} about the release date and who sends the diagram", "device_type": "output"}
             for s in range(0, 120, 10)]

    def run(chain):
        now = [T0]
        fresh: list[str] = []
        llm = FakeLLM({ProactiveReading: ProactiveReading(kind="nothing")})
        reader = ProactiveReader(llm)
        read = reader.read
        reader.read = lambda window, fresh_text=None, **kw: (fresh.append(kw.get("fresh") or fresh_text or ""), read(window, **kw))[1]
        loop = ProactiveLoop(read=lambda s, e: [t for t in lines if s <= datetime.fromisoformat(t["start_time"]) <= e],
                             reader=reader, offer=lambda r, s: None, busy=lambda: False, now=lambda: now[0],
                             catch_up_seconds=600.0, preparation=chain)
        for _ in range(0, 240, 15):
            now[0] += timedelta(seconds=15)
            loop.tick()
        return fresh

    without, with_policy = run(None), run(PreparationChain([p]))
    assert len(with_policy) <= len(without), f"{p.name} made the loop read more often ({len(with_policy)} > {len(without)})"
    heard = "\n".join(with_policy)
    missing = [t["text"] for t in lines if t["text"] not in heard]
    assert not missing or not with_policy, f"{p.name}: deferred speech was never read: {missing[:3]}"
