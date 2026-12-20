"""What the two compositions share (X1 = C1 x P1 x A1, X2 = C2 x P2 x A2 of
`validation/SCENARIOS.md`): the backend half of each, written once and run by
both the tests and the export script, and the files that join the backend
half to the app's half.

**The join.** A composition crosses two programs that no test process holds
together (the assistant in its container, the app's page under node), so the
two halves meet in files, each written by the half that produces it and read
by the half that consumes it. Nothing in `joined/` is written by hand:

    joined/x1.released.json   the card, layout and description the assistant answers
                              with when the window opens   (export_released.py)
    joined/x1.confirm.json    the POST /confirm body the app's page makes of the
                              approval in the table view    (apps/proninv/tests/ui/compositions/x1.test.js, X_JOIN_WRITE=1)
    joined/x2.released.json   the answer the assistant releases when the call ends

`join.sh` beside this file writes all three in order and runs both suites.
Run alone, each suite checks the file it would write against the one there,
so a stale file fails instead of passing on old data.

**Why the ids repeat.** The card of the export run and the card of the test
run must be the same card, or the body the page made would name a candidate
the test's app never held. Ids are uuid4, which reads `os.urandom`; here it
is replaced, for the length of a scenario, by a counter hashed with the
scenario's name. Only that: the times on a card are still the wall clock's
(`created_at`, `expires_at`), which is why `same_card` leaves those two out.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
from harness import Clock, Memory, Model, NeverListens, Rig

from assistant.action.execution import DryRunExecutor, SkillExecutor
from assistant.app import create_app, default_registry

JOINED = Path(__file__).resolve().parent / "joined"
# Stamped by the wall clock when a card is made and when its hold ends.
WALL_CLOCK = ("created_at", "expires_at")
OWN_SETTINGS = ("ASSISTANT_UNASKED_HOURS", "ASSISTANT_TIMEZONE", "ASSISTANT_ADDRESSED_NAMES", "ASSISTANT_DEFER_MAX_WAIT_SECONDS",
                "ASSISTANT_DEFER_QUIET_SECONDS", "ASSISTANT_USER_NAME", "ASSISTANT_STUDY_CONDITION", "ASSISTANT_STUDY_LOG",
                "ASSISTANT_STUDY_WIZARD", "ASSISTANT_PROACTIVE", "ASSISTANT_CARD_RENDER", "ASSISTANT_MAX_WAITING")


def repeatable_ids(monkeypatch, scenario: str) -> None:
    """uuid4 gives the same ids, in the same order, every run of `scenario`."""
    count = iter(range(10**9))

    def urandom(size: int) -> bytes:
        return hashlib.sha256(f"{scenario}:{next(count)}".encode()).digest()[:size]

    monkeypatch.setattr(os, "urandom", urandom)


class ByName(Model):
    """The harness's scripted model, answering by the NAME of the response
    schema as well: with a capability loaded, the reader's schema is a class
    made from the registered names (`offer_models`), not the one a test can
    import. An answer given as a dict, or as an instance of another class of
    that name, is validated into the schema asked for."""

    def structured(self, tier, system: str, user: str, schema, cache_if=None):
        self.calls.append((tier.name, schema.__name__))
        key = schema if schema in self.answers else next(
            (k for k in self.answers if (k if isinstance(k, str) else getattr(k, "__name__", "")) == schema.__name__), None)
        answer = self.answers.get(key) if key is not None else None
        if isinstance(answer, list):
            i = self._served.get(key, 0)
            self._served[key] = i + 1
            answer = answer[min(i, len(answer) - 1)] if answer else None
        if answer is None or isinstance(answer, schema):
            return answer
        return schema.model_validate(answer if isinstance(answer, dict) else answer.model_dump())


class Claims(Memory):
    """The harness's counting memory, over the claims a scenario names."""

    def __init__(self, claims: list[dict[str, Any]]) -> None:
        super().__init__()
        self.claims = claims

    def search(self, query) -> list[dict[str, Any]]:
        self.queries.append(query)
        return [dict(c) for c in self.claims]


@dataclass
class Joined(Rig):
    executor: Any = None


def build(monkeypatch, *, extensions: str, policies: str, answers: dict, env: Optional[dict[str, str]] = None,
          claims: Optional[list[dict[str, Any]]] = None, quiet_seconds: float = 0.0, clock: Optional[Clock] = None,
          runs_skills: bool = False) -> Joined:
    """`harness.build` with a model that answers by schema name, the claims a
    scenario names, and the executor kept (what ran, and how often). The
    extensions and policies are switched on from the environment, as a
    deployment switches them on. `runs_skills`: an approved draft is run by
    its skill's own `execute` (`SkillExecutor`) instead of being recorded."""
    for name in OWN_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    settings = {"ASSISTANT_EXTENSIONS": extensions, "ASSISTANT_INITIATIVE_POLICIES": policies,
                "ASSISTANT_PAUSE_QUIET_SECONDS": str(quiet_seconds),
                "ASSISTANT_PROACTIVE_MIN_GAP_SECONDS": "0", "ASSISTANT_PROACTIVE_COOLDOWN_SECONDS": "0",
                "ASSISTANT_RAW_ENABLED": "off", **(env or {})}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    model = ByName(dict(answers))
    memory = Claims(claims) if claims is not None else Memory()
    clock, registry = clock or Clock(), default_registry()
    executor = SkillExecutor(registry) if runs_skills else DryRunExecutor()
    app = create_app(memory=memory, llm=model, executor=executor, similarity_floor=0.0, press_window=NeverListens(),
                     proactive=True, now=clock, registry=registry)
    app.state.pause_gate._clock = lambda: clock.at.timestamp()
    return Joined(app, TestClient(app), model, memory, clock, executor=executor)


def same_card(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two cards, equal in everything but the two wall-clock stamps."""
    strip = lambda card: {k: v for k, v in card.items() if k not in WALL_CLOCK}   # noqa: E731
    return strip(a) == strip(b)


def read_joined(name: str) -> dict[str, Any]:
    path = JOINED / name
    assert path.exists(), f"{path} is not there: run validation/compositions/join.sh (it writes the joined files in order)"
    return json.loads(path.read_text(encoding="utf-8"))


def write_joined(name: str, value: dict[str, Any]) -> Path:
    JOINED.mkdir(exist_ok=True)
    path = JOINED / name
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# --- X1 = C1 x P1 x A1 ------------------------------------------------------------------

X1_EXTENSIONS = "extensions.checklist,extensions.time_window"
X1_POLICIES = "time_window"
X1_HEARD = "we need to make a checklist for the release: update the changelog, tag the build, notify the team"
X1_REQUEST = "make a checklist for the release: update the changelog, tag the build, notify the team"
X1_READING = {"kind": "offer_action", "skill": "checklist", "for_whom": "me", "request": X1_REQUEST}
RELEASE = {"title": "Release", "items": [{"text": "Update the changelog", "done": False}, {"text": "Tag the build", "done": False},
                                         {"text": "Notify the team", "done": False}]}
X1_ANSWERS = {"QueryDraft": {"query": "the release steps"}, "UpliftVerdict": {"uplift": True, "what": "the release date"}, "Checklist": RELEASE}


@dataclass
class X1:
    rig: Joined
    made: dict[str, Any]          # the card as it was made, outside the hours (the queue's own object, dumped)
    held: dict[str, Any]          # what the routes said while it was held
    released: dict[str, Any]      # GET /queue's action.live when the hours opened
    layout: Any
    asked_before: tuple           # model calls and memory searches before the hours opened
    asked_after: tuple            # ... and after the release
    configuration: dict[str, Any]


def x1_backend(monkeypatch, extensions: str = X1_EXTENSIONS, policies: str = X1_POLICIES, quiet_seconds: float = 0.0,
               talking_when_it_opens: bool = False) -> X1:
    """A checklist nobody asked for, prepared outside the daily hours, held,
    and released when the hours open: through the proactive loop (which has no
    route; the test ticks it, as in the policies' harness) and then the HTTP
    routes only. Asserts nothing: the tests do."""
    repeatable_ids(monkeypatch, "x1")
    clock = Clock()
    opens = (clock.at + timedelta(hours=13)).replace(second=0, microsecond=0)
    hours = f"{opens:%H:%M}-{opens + timedelta(hours=9):%H:%M}"
    env = {"ASSISTANT_UNASKED_HOURS": hours, "ASSISTANT_TIMEZONE": "UTC"}
    rig = build(monkeypatch, extensions=extensions, policies=policies, answers=X1_ANSWERS, env=env, clock=clock, quiet_seconds=quiet_seconds)
    verdict = rig.heard(X1_HEARD, X1_READING)
    waiting = rig.waiting_cards()
    made = waiting[0].model_dump(mode="json") if waiting else {}
    queue = rig.queue()
    held = {"verdict": verdict, "live": queue["action"]["live"] or queue["recall"]["live"], "waiting": rig.waiting(), "holders": rig.holders(),
            "initiative": rig.initiative(), "extensions": rig.client.get("/extensions").json(),
            "asked_for": [entry.intent.user_initiated for entry in rig.app.state.action_queue._waiting]}
    rig.clock.passes(hours=10)            # its lifetime (five minutes) is long over
    held["live_after_ten_hours"], held["expired_after_ten_hours"] = rig.live(), rig.expired()
    asked_before = rig.asked_so_far()
    rig.clock.at = opens
    if talking_when_it_opens:
        rig.someone_speaks()
    queue = rig.queue()
    return X1(rig, made, held, queue["action"]["live"], queue["action"]["layout"], asked_before, rig.asked_so_far(),
              {"env": {"ASSISTANT_EXTENSIONS": extensions, "ASSISTANT_INITIATIVE_POLICIES": policies, "ASSISTANT_UNASKED_HOURS": "HH:MM-HH:MM (here nine hours that open thirteen hours after the card is made)",
                       "ASSISTANT_TIMEZONE": "UTC"},
               "policy_order": held["initiative"]["policies"]})


# --- X2 = C2 x P2 x A2 ------------------------------------------------------------------

X2_EXTENSIONS = "extensions.source_linked_answer,extensions.after_meeting"
X2_POLICIES = "after_meeting"
X2_HEARD = "which day did we move the deploy window to"
X2_READING = {"kind": "offer_recall", "for_whom": "me", "request": "which day the deploy window was moved to"}
OWNER = {"id": "6f1c0a52-2f0b-4d5e-9a61-0c1d2e3f4a5b", "episode_id": "0b7f3c1e-8a2d-4c6f-b1e0-9d8c7b6a5f4e", "text": "sarah owns the deploy checklist",
         "subject": "the deploy owner", "speaker": "Sarah", "type": "commitment", "status": "active", "timestamp": "2026-11-12T09:28:00+00:00"}
MOVED = {"id": "a3d9e7c4-5b1f-4e2a-8c6d-7f0e1d2c3b4a", "episode_id": "0b7f3c1e-8a2d-4c6f-b1e0-9d8c7b6a5f4e", "text": "the deploy window was moved to friday",
         "subject": "the deploy window", "speaker": "PM", "type": "decision", "status": "active", "timestamp": "2026-11-12T09:30:00+00:00"}
X2_ANSWERS = {"QueryDraft": {"query": "the deploy window"}, "NoveltyVerdict": {"redundant": False},
              "ComposedAnswer": {"found": True, "answer": "It moved to Friday.", "source": "the deploy window", "form": "value"}}


@dataclass
class X2:
    rig: Joined
    made: dict[str, Any]
    held: dict[str, Any]
    released: Optional[dict[str, Any]]
    layout: Any
    asked_before: tuple
    asked_after: tuple
    configuration: dict[str, Any]


def x2_backend(monkeypatch, extensions: str = X2_EXTENSIONS, policies: str = X2_POLICIES, quiet_seconds: float = 0.0) -> X2:
    """An answer nobody asked for, prepared while a call is on (the host
    signal `call_active`, reported by POST /initiative/signals), held, and
    released when the call ends. Asserts nothing: the tests do."""
    repeatable_ids(monkeypatch, "x2")
    rig = build(monkeypatch, extensions=extensions, policies=policies, answers=X2_ANSWERS, claims=[OWNER, MOVED], quiet_seconds=quiet_seconds)
    rig.client.post("/initiative/signals", json={"call_active": True})
    verdict = rig.heard(X2_HEARD, X2_READING)
    waiting = rig.waiting_cards()
    made = waiting[0].model_dump(mode="json") if waiting else {}
    queue = rig.queue()
    held = {"verdict": verdict, "live": queue["action"]["live"] or queue["recall"]["live"], "waiting": rig.waiting(), "holders": rig.holders(),
            "initiative": rig.initiative(), "extensions": rig.client.get("/extensions").json(),
            "asked_for": [entry.intent.user_initiated for entry in rig.app.state.recall_queue._waiting],
            "key": rig.client.post("/queue/release").json()}
    rig.clock.passes(minutes=40)          # its lifetime (ninety seconds) is long over, the call still on
    held["live_after_forty_minutes"], held["expired_after_forty_minutes"] = rig.live(), rig.expired()
    asked_before = rig.asked_so_far()
    rig.client.post("/initiative/signals", json={"call_active": False})
    queue = rig.queue()
    return X2(rig, made, held, queue["recall"]["live"], queue["recall"]["layout"], asked_before, rig.asked_so_far(),
              {"env": {"ASSISTANT_EXTENSIONS": extensions, "ASSISTANT_INITIATIVE_POLICIES": policies},
               "host_signal": "call_active (POST /initiative/signals)", "policy_order": held["initiative"]["policies"]})
