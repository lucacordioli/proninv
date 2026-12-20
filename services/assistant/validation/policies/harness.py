"""What the tests of the five initiative policies share (scenarios P1 to P5
of `validation/SCENARIOS.md`; the policies are modules under
`services/assistant/extensions/`).

The app as the daemon builds it from the environment, with the policy under
test switched on the way a deployment switches it on (ASSISTANT_EXTENSIONS,
ASSISTANT_INITIATIVE_POLICIES, the policy's own variables), a clock the test
moves, a scripted model and a memory that count what they are asked. Cards
nobody asked for are made by the proactive loop from words a test says were
heard (the loop has no route: its thread is not started in a test, so the test
ticks it); everything after that goes through the HTTP routes.

The clock starts at the real time and only a test moves it: `create_app(now=)`
is the clock the queues and the policies read, but a card is stamped (made at,
expires at) by the wall clock, so an injected clock that started elsewhere
would find every card already expired, or never.

Here and not under `extensions/tests/`: `tests/contracts/test_conformance.py`
holds every .py file under `extensions/` to `assistant.extension_api`, and a
test through the routes has to import the app.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/policies -q
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from uuid import uuid4

from fastapi.testclient import TestClient

from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.execution import DryRunExecutor
from assistant.action.skills import EmailDraft
from assistant.app import create_app
from assistant.models import Situation
from assistant.pipeline.llm_tiers import Tier
from assistant.pipeline.proactive_loop import ProactiveReading
from assistant.recall.form_selector import ComposedAnswer
from assistant.recall.novelty_gate import NoveltyVerdict
from assistant.recall.query_builder import QueryDraft as RecallQueryDraft

# What was heard, and the cards the scripted model makes of it.
ASKED_TO_SEND = "each group should send me the architecture diagram before the supervision meeting"
ASKED_TO_SEND_BY_NAME = "Leonardo, please send Andrea Moretti the incident summary by Tuesday"
ASKED_TO_RECALL = "which day did we move the deploy window to"
ASKED_TO_RECALL_BY_NAME = "Leonardo, which day did we move the deploy window to?"
LECTURE = ("Each project group sends its architecture diagram to the professor, Marianella Marini, at "
           "marianella.marini@campus.example. Andrea Moretti (andrea.moretti@acme.example) wrote the incident report. "
           "The deploy window was moved to Friday.")
EMAIL = EmailDraft(to=["marianella.marini@campus.example"], subject="Architecture diagram",
                   body="Dear Professor Marini,\n\nOur architecture diagram is attached.\n\nFatih")
EMAIL_ANDREA = EmailDraft(to=["andrea.moretti@acme.example"], subject="Incident summary",
                          body="Hi Andrea,\n\nI will send the incident summary by Tuesday.\n\nFatih")
ANSWER = ComposedAnswer(found=True, answer="The deploy window was moved to Friday.", source="the deploy window", form="value")


def send(request: str = "send the architecture diagram before the supervision meeting") -> ProactiveReading:
    return ProactiveReading(kind="offer_action", skill="email", for_whom="me", request=request)


def recall(request: str = "which day the deploy window was moved to") -> ProactiveReading:
    return ProactiveReading(kind="offer_recall", for_whom="me", request=request)


class Clock:
    """The injected clock: it moves only when a test moves it."""

    def __init__(self) -> None:
        self.at = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.at

    def passes(self, **how_long: float) -> None:
        self.at += timedelta(**how_long)


class Model:
    """The scripted model: one answer per response schema, or a list served
    one per call (the last again after that). `calls` is every call made."""

    def __init__(self, answers: dict) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str]] = []
        self._served: dict[Any, int] = {}
        self.t1 = Tier(name="T1", model="fake/t1", temperature=0.0, timeout=1.0, num_retries=0)
        self.t2 = Tier(name="T2", model="fake/t2", temperature=0.0, timeout=1.0, num_retries=0)

    def structured(self, tier: Tier, system: str, user: str, schema, cache_if=None):
        self.calls.append((tier.name, schema.__name__))
        answer = self.answers.get(schema)
        if isinstance(answer, list):
            i = self._served.get(schema, 0)
            self._served[schema] = i + 1
            return answer[min(i, len(answer) - 1)] if answer else None
        return answer

    def complete(self, tier: Tier, system: str, user: str) -> Optional[str]:
        self.calls.append((tier.name, "complete"))
        return None


class Memory:
    """One claim, and every search it was asked."""

    def __init__(self) -> None:
        self.queries: list[Any] = []
        self.claim = {"id": str(uuid4()), "episode_id": str(uuid4()), "text": LECTURE, "subject": "the course", "speaker": "PM",
                      "type": "decision", "status": "active", "timestamp": datetime.now(timezone.utc).isoformat()}

    def search(self, query) -> list[dict[str, Any]]:
        self.queries.append(query)
        return [dict(self.claim)]


class NeverListens:
    """A press window that must not be asked: a held card needs no words."""

    def collect(self, *args, **kwargs):
        raise AssertionError("the press listened")

    collect_correction = collect


@dataclass
class Rig:
    app: Any
    client: TestClient
    model: Model
    memory: Memory
    clock: Clock
    spoken: int = 0

    def heard(self, text: str, reading: ProactiveReading, device: str = "output") -> str:
        """One round of the proactive loop on words just heard (on the
        speakers; `device="input"` for the person's own microphone), read by
        the scripted model as `reading`. Returns the loop's verdict."""
        loop = self.app.state.proactive_loop
        self.model.answers[ProactiveReading] = reading
        loop.read = lambda start, end: [{"start_time": (end - timedelta(seconds=20)).isoformat(), "end_time": (end - timedelta(seconds=16)).isoformat(),
                                         "text": text, "device_type": device}]
        return loop.tick()

    def someone_speaks(self) -> None:
        """A situation update with new words, as the capture side sends one
        while people talk: the core's quiet timer starts again, now."""
        self.spoken += 1
        self.app.state.initiative.signals.observe(Situation(as_of=self.clock.at, recent_transcript=f"heard: and another thing, the {self.spoken}th"))

    def queue(self) -> dict[str, Any]:
        return self.client.get("/queue").json()

    def live(self) -> Optional[dict[str, Any]]:
        """The card on screen, of either path, as the app's poll reads it."""
        queue = self.queue()
        return queue["action"]["live"] or queue["recall"]["live"]

    def waiting(self) -> int:
        queue = self.queue()
        return queue["action"]["waiting"] + queue["recall"]["waiting"]

    def expired(self) -> list[str]:
        return [r["surface_id"] for r in self.queue()["records"] if r["disposition"] == "expired"]

    def initiative(self) -> dict[str, Any]:
        return self.client.get("/initiative").json()

    def holders(self) -> list[str]:
        """The policy that holds each waiting card now, oldest card first."""
        held = self.app.state.action_queue.held() + self.app.state.recall_queue.held()
        return [hold.policy for _, _, hold in sorted(held, key=lambda h: h[0])]

    def asked_so_far(self) -> tuple[list[tuple[str, str]], int]:
        """Every model call and the number of memory searches up to now."""
        return list(self.model.calls), len(self.memory.queries)

    def waiting_cards(self) -> list[Any]:
        """The cards waiting unseen, oldest first (the objects the queue holds)."""
        entries = self.app.state.action_queue._waiting + self.app.state.recall_queue._waiting
        return [e.surfaceable for e in sorted(entries, key=lambda e: e.offered)]


def build(monkeypatch, *, extensions: str, policies: str, env: Optional[dict[str, str]] = None, quiet_seconds: float = 0.0,
          clock: Optional[Clock] = None) -> Rig:
    """The app with these extensions and policies switched on from the
    environment. The built-in pause is off (`quiet_seconds=0`) unless a test
    is about it; its gate reads the same clock."""
    for name in ("ASSISTANT_UNASKED_HOURS", "ASSISTANT_TIMEZONE", "ASSISTANT_ADDRESSED_NAMES", "ASSISTANT_DEFER_MAX_WAIT_SECONDS",
                 "ASSISTANT_DEFER_QUIET_SECONDS", "ASSISTANT_USER_NAME", "ASSISTANT_STUDY_CONDITION"):
        monkeypatch.delenv(name, raising=False)
    settings = {"ASSISTANT_EXTENSIONS": extensions, "ASSISTANT_INITIATIVE_POLICIES": policies,
                "ASSISTANT_PAUSE_QUIET_SECONDS": str(quiet_seconds),
                # the loop's own rations are not what is tested: one round may follow another
                "ASSISTANT_PROACTIVE_MIN_GAP_SECONDS": "0", "ASSISTANT_PROACTIVE_COOLDOWN_SECONDS": "0",
                # no screenpipe client: nothing here reads the real capture
                "ASSISTANT_RAW_ENABLED": "off", **(env or {})}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    model = Model({ActionQueryDraft: ActionQueryDraft(query="who gets what, and when"), UpliftVerdict: UpliftVerdict(uplift=True, what="the address"),
                   EmailDraft: [EMAIL, EMAIL_ANDREA], RecallQueryDraft: RecallQueryDraft(query="the deploy window"),
                   NoveltyVerdict: NoveltyVerdict(redundant=False), ComposedAnswer: ANSWER})
    memory, clock = Memory(), clock or Clock()
    app = create_app(memory=memory, llm=model, executor=DryRunExecutor(), similarity_floor=0.0, press_window=NeverListens(),
                     proactive=True, now=clock)
    app.state.pause_gate._clock = lambda: clock.at.timestamp()   # the built-in gate's own clock, injected like the queue's
    return Rig(app, TestClient(app), model, memory, clock)
