"""The driver of the CURRENT code (b0): `assistant.app.create_app` as it is
at the base commit, before the candidate lifecycle contract exists.

How each operation reaches the current code (README.md has the same table):

    prepare_requested   POST /press {kind: "auto", request: <typed words>}
    supersede           POST /chat {message: <a new request>} with a card up
    prepare_unsolicited app.state.proactive_loop.offer(reading, situation):
                        the function the app hands the proactive loop to offer
                        a card. No route reaches it, so this one operation
                        goes past HTTP.
    view                GET /queue
    edit, "said"        POST /chat {message: "change the subject to ..."}: the
                        card reviser, which replaces the card with a NEW
                        proposal under a NEW id
    edit, "form"        nothing is sent: the interface keeps the edit and
                        sends it with the approval (emulated)
    approve             POST /confirm {proposal_id, approved: true
                        [, edited_content]}
    reject              POST /confirm {proposal_id, approved: false}, which is
                        what the app's Close and Reject buttons send
    evidence_update     the fake memory rewrites a claim; the current code has
                        no way to be told and never asks
    expire              the clock moves past ASSISTANT_PROPOSAL_TTL_SECONDS
    withdraw            app.state.proactive_loop.withdraw(card id): the function
                        the loop's merge uses. No route reaches it either.
    policy_hold         POST /study/hold {hold: true}
    release, "policy"   POST /study/hold {hold: false}, then the queue is read
    release, "key"      POST /study/seen (the line on screen) and
                        POST /press {kind: "auto"} with nothing typed, in an app
                        built with press_prepares=True
    host_report         unsupported: there is no route to report to, and
                        /outcomes has no separate record of what the host did

The current code has no candidate id and no revision number. The driver
keeps them itself: a proposal id met for the first time is a new candidate,
except the proposal a "said" edit returns, which is the next revision of the
candidate that was edited.

Nothing under `assistant/` is edited. Time is the driver's clock: the
queue's `_now` and the `datetime` name of the modules that read the clock
are replaced for the life of the driver, and put back by `close()`. Two
deployment settings are fixed through the environment while the app is
assembled: the raw store is off (no screenpipe client is built), and the
pause gate's quiet time is 0 s, so that the only initiative policy holding
a card is the one the driver switches (the gate's own clock cannot be
injected through `create_app`). The pool that runs a press's recall search
beside the request reader is replaced by one that runs it at once, so that
its model call and memory search are counted in the press that caused them.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import os
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Optional

from fastapi.testclient import TestClient

from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.skills import EmailDraft
from assistant.action.skills.notes import Note
from assistant.app import create_app
from assistant.models import Situation
from assistant.pipeline.card_reviser import proposal_revision
from assistant.pipeline.llm_tiers import Tier
from assistant.pipeline.press_window import PressWindowResult
from assistant.pipeline.proactive_loop import ProactiveReading
from assistant.pipeline.request_reader import RequestReading
from assistant.recall.query_builder import QueryDraft as RecallQueryDraft

from .driver import (
    EMULATED, UNSUPPORTED, Card, Driver, ExecutionSeen, OutcomeSeen, RecordingExecutor, ScriptedModel,
    Step, VersionedMemory, View, datetime_at, edited_copy,
)

# What a kind is in this system, and the words that ask for it. The typed
# request, the words heard and the line on the task screen are fixed; the
# draft the scripted model writes carries a counter, so two candidates of
# one kind never have the same content.
_KINDS: dict[str, dict[str, Any]] = {
    "email": {
        "skill": "email", "component": "EmailDraft", "schema": EmailDraft,
        "typed": "email sarah confirming the deploy date",
        "heard": "email sarah confirming the deploy date",
        "screen": "Confirm the deploy date to Sarah by email.",
        "draft": lambda n: EmailDraft(to=["sarah"], subject="Deploy date", body=f"Confirming: friday. Draft {n}."),
    },
    "notes": {
        "skill": "notes", "component": "Note", "schema": Note,
        "typed": "make a note that the deploy window moved to friday",
        "heard": "make a note that the deploy window moved to friday",
        "screen": "Update the project plan with the deploy window.",
        "draft": lambda n: Note(title="Deploy window", body=f"The deploy window moved to friday. Draft {n}."),
    },
}
_KIND_OF_COMPONENT = {spec["component"]: kind for kind, spec in _KINDS.items()}

# Modules of the package that read the wall clock through their `datetime` name.
_CLOCKED = ("assistant.models", "assistant.action.action_proposal", "assistant.action.confirm_gate",
            "assistant.app", "assistant.pipeline.transcript_source")

_ENV = {
    "ASSISTANT_RAW_ENABLED": "off",
    "ASSISTANT_PAUSE_QUIET_SECONDS": "0",
    "ASSISTANT_PROPOSAL_TTL_SECONDS": "300",
    "ASSISTANT_CARD_RENDER": "fixed",
    # study mode and the everyday proactive switch are chosen by the driver, never by the shell
    "ASSISTANT_STUDY_LOG": None, "ASSISTANT_STUDY_CONDITION": None, "ASSISTANT_STUDY_WIZARD": None,
    "ASSISTANT_STUDY_VOICE": None, "ASSISTANT_PROACTIVE": None, "ASSISTANT_USER_NAME": None,
}


@contextmanager
def _environment(values: dict[str, Optional[str]]):
    before = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _InlinePool:
    """Runs what is submitted at once, in the caller's thread."""

    def submit(self, fn, *args, **kwargs):
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # handed to whoever asks for the result
            future.set_exception(exc)
        return future


class _NoLiveSituation:
    def current(self):
        return None


class _SilentWindow:
    """The press window with the microphone off: nothing was said before a
    press and nothing is said to a card."""

    @staticmethod
    def _nothing() -> PressWindowResult:
        return PressWindowResult(situation=None, stopped_by="silent", turns=0, speech_seconds=0.0,
                                 waited_ms=0.0, source="nothing said")

    def collect(self, pressed_at=None):
        return self._nothing()

    def collect_correction(self, start, until=None):
        return self._nothing()


class _Model(ScriptedModel):
    def __init__(self) -> None:
        super().__init__()
        self.t1 = Tier(name="T1", model="fake/t1", temperature=0.0, timeout=1.0, num_retries=0)
        self.t2 = Tier(name="T2", model="fake/t2", temperature=0.0, timeout=1.0, num_retries=0)


class B0Driver(Driver):
    name = "b0"
    _report_route: Optional[bool] = None    # whether the app has a route for the host's report (read once)

    def __init__(self, release_by: str = "policy") -> None:
        super().__init__(release_by)
        self._swapped: list[tuple[Any, str, Any]] = []
        self.memory = VersionedMemory(self.clock)
        self.llm = _Model()
        self.executor = RecordingExecutor()
        self._local = threading.local()
        try:
            self._take_the_clock()
            with _environment(_ENV):
                # "policy": the proactive loop as the app's own switch builds
                # it. "key": the press condition, whose cards are kept back
                # until a key-only press asks for one.
                how = {"proactive": True} if release_by == "policy" else {"press_prepares": True}
                self.app = create_app(memory=self.memory, llm=self.llm, live_source=_NoLiveSituation(),
                                      press_window=_SilentWindow(), executor=self.executor, similarity_floor=0.0, **how)
            assert self.app.state.nudge_client is None, "the raw store is off: nothing may reach screenpipe"
            self.client = TestClient(self.app)
        except BaseException:
            self.close()
            raise

    # -- time and threads, without editing the package ------------------------

    def _swap(self, module: Any, name: str, value: Any) -> None:
        self._swapped.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    def _take_the_clock(self) -> None:
        fake = datetime_at(self.clock)
        for name in _CLOCKED:
            module = importlib.import_module(name)
            if getattr(module, "datetime", None) is datetime:
                self._swap(module, "datetime", fake)
        self._swap(importlib.import_module("assistant.pipeline.surface_queue"), "_now", self.clock.now)
        self._swap(importlib.import_module("assistant.app"), "_SPINE_POOL", _InlinePool())

    def close(self) -> None:
        while self._swapped:
            module, name, value = self._swapped.pop()
            setattr(module, name, value)

    # -- observations -------------------------------------------------------------

    def model_calls(self) -> int:
        return len(self.llm.calls)

    def memory_searches(self) -> int:
        return self.memory.searches

    def executions(self) -> list[ExecutionSeen]:
        out = []
        for i, call in enumerate(list(self.executor.calls)):
            known = self._cards.get(call["system_id"])
            out.append(ExecutionSeen(index=i, ref=known.ref if known else None, system_id=call["system_id"],
                                     content=call["content"]))
        return out

    def _http(self) -> TestClient:
        """One client per thread: two interfaces approving together must not
        share a connection object."""
        if threading.current_thread() is threading.main_thread():
            return self.client
        if not hasattr(self._local, "client"):
            self._local.client = TestClient(self.app)
        return self._local.client

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._http().post(path, json=payload)
        response.raise_for_status()
        return response.json()

    def _card(self, raw: dict[str, Any], origin: str = "unknown") -> Card:
        """A proposal as the API returns it, as a card. One the driver has not
        met is a new candidate (nothing here expects that; the rules will say
        what it broke)."""
        known = self._cards.get(str(raw["id"]))
        cited = list(raw.get("source_claim_ids") or [])
        if known is None:
            return self._register(str(raw["id"]), _KIND_OF_COMPONENT.get(str(raw.get("component")), "?"), origin,
                                  dict(raw.get("content") or {}), {c: self.memory.version(c) for c in cited})
        # The current code shows no version of what a card rests on, only the
        # claim ids: the versions are the ones noted when it was prepared.
        return Card(ref=known.ref, kind=known.kind, origin=known.origin, content=dict(raw.get("content") or {}),
                    evidence={c: known.evidence.get(c, "?") for c in cited}, system_id=known.system_id, valid=True)

    def _read_queue(self) -> tuple[Optional[Card], int]:
        body = self._http().get("/queue").json()
        live = body["action"]["live"]
        return (self._card(live) if live else None), int(body["action"]["waiting"]) + int(body["recall"]["waiting"])

    def _read_outcomes(self) -> list[OutcomeSeen]:
        rows = self._http().get("/outcomes").json()["outcomes"]
        out = []
        for row in rows:
            known = self._cards.get(str(row["proposal_id"]))
            # `executed` on the row is never set by the current code and says
            # nothing about the host: there is no separate record.
            out.append(OutcomeSeen(ref=known.ref if known else None, system_id=str(row["proposal_id"]),
                                   decision=str(row["outcome"]), execution=None))
        return out

    # -- preparing ----------------------------------------------------------------

    def _script_draft(self, kind: str) -> None:
        """What the scripted model answers while one draft is made."""
        spec = _KINDS[kind]
        self._drafts += 1
        self.llm.answers.update({
            RecallQueryDraft: RecallQueryDraft(query="the deploy window"),      # the search a press starts ahead
            ActionQueryDraft: ActionQueryDraft(query="the friday deploy window"),
            UpliftVerdict: UpliftVerdict(uplift=True, what="the deploy moved to friday"),
            spec["schema"]: spec["draft"](self._drafts),
        })

    def _made(self, step: Step, raw: Optional[dict[str, Any]], origin: str, waiting_before: int) -> None:
        """The card an operation made, when it made one."""
        if raw is None or str(raw.get("id")) in self._cards:
            _, waiting = self._read_queue()
            step.data["held_back"] = waiting > waiting_before
            step.note = step.note or "no new card came back"
            return
        step.made = self._card(raw, origin)

    def _prepare_requested(self, step: Step, kind: str) -> None:
        spec = _KINDS[kind]
        _, waiting = self.screen()
        self._script_draft(kind)
        self.llm.answers[RequestReading] = RequestReading(kind="do", skill=spec["skill"], request=spec["typed"])
        body = self._post("/press", {"kind": "auto", "request": spec["typed"]})
        if body.get("card") is None:
            step.note = str(body.get("trace", {}).get("reason") or body.get("trace", {}).get("stopped_at") or "")
        self._made(step, body.get("card"), "requested", waiting)

    def _supersede(self, step: Step, kind: str) -> None:
        spec = _KINDS[kind]
        live, waiting = self.screen()
        if live is None:
            raise RuntimeError("supersede needs a card on screen")
        step.ref = live.ref
        self._script_draft(kind)
        self.llm.answers[RequestReading] = RequestReading(kind="do", skill=spec["skill"], request=spec["typed"])
        # Words of the same kind as the card go to the card reviser first; it
        # is scripted to say they are not about this card.
        revision = proposal_revision(_KINDS[live.kind]["schema"])
        self.llm.answers[revision] = revision(related=False)
        body = self._post("/chat", {"message": spec["typed"]})
        step.data["next_kind"] = body.get("trace", {}).get("next_kind")
        self._made(step, body.get("card"), "requested", waiting)

    def _prepare_unsolicited(self, step: Step, kind: str) -> None:
        spec = _KINDS[kind]
        _, waiting = self.screen()
        self._script_draft(kind)
        reading = ProactiveReading(kind="offer_action", skill=spec["skill"], request=spec["heard"])
        situation = Situation(as_of=self.clock.now(), recent_transcript=f"heard: we agreed, {spec['heard']}")
        # Past HTTP, on purpose: this is the app's own `_offer`, the callable
        # the proactive loop is built with; no route leads to it.
        made = self.app.state.proactive_loop.offer(reading, situation)
        step.support = EMULATED
        step.note = "through app.state.proactive_loop.offer (no route offers an unasked card)"
        raw = made.model_dump(mode="json") if hasattr(made, "model_dump") else None
        self._made(step, raw, "unsolicited", waiting)

    # -- editing and deciding -------------------------------------------------------

    def _edit_said(self, step: Step, interface: str, view: View) -> None:
        card = view.card
        spec = _KINDS[card.kind]
        self._edits += 1
        edited, key, value = edited_copy(card.content, self._edits)
        message = f"change the {key} to {value}"
        revision = proposal_revision(spec["schema"])
        filled = spec["schema"].model_validate(edited)
        self.llm.answers.update({
            RequestReading: RequestReading(kind="change", request=message),
            revision: revision(related=True, content=filled, note=f"{key} changed"),
            spec["schema"]: filled,       # what the supervisor's re-ask gets, if it asks
        })
        body = self._post("/chat", {"message": message})
        trace = body.get("trace", {})
        step.data["next_kind"] = trace.get("next_kind")
        raw = body.get("card")
        if trace.get("next_kind") != "revision" or raw is None or str(raw["id"]) in self._cards:
            step.note = f"not applied: {trace.get('reason') or trace.get('next_kind')}"
            return
        # The reviser's card is a new proposal under a new id. It rests on
        # what the old one was retrieved with: no search is made for it.
        cited = list(raw.get("source_claim_ids") or [])
        step.made = self._register(str(raw["id"]), card.kind, card.origin, dict(raw.get("content") or {}),
                                   {c: card.evidence.get(c, "?") for c in cited}, revision_of=card)
        step.note = "the card reviser replaced the card with a new proposal id"
        self.views[interface] = View(card=step.made)    # the answer to the words shows the new card

    def _send_approval(self, card: Card, edited: Optional[dict[str, Any]]) -> str:
        payload: dict[str, Any] = {"proposal_id": card.system_id, "approved": True}
        if edited is not None:
            payload["edited_content"] = edited
        return str(self._post("/confirm", payload)["outcome"]["outcome"])

    def _send_rejection(self, card: Card) -> str:
        return str(self._post("/confirm", {"proposal_id": card.system_id, "approved": False})["outcome"]["outcome"])

    # -- the world around a candidate ------------------------------------------------

    def _evidence_update(self, step: Step, which: int) -> None:
        ids = self.memory.ids()
        claim = ids[which % len(ids)]
        step.data.update(claim=claim, version=self.memory.update(claim))
        step.note = "the memory changed; the current code is not told and does not ask"

    def _withdraw(self, step: Step, card: Card) -> None:
        # Past HTTP: the callable the proactive loop's merge withdraws with.
        step.data["withdrawn"] = bool(self.app.state.proactive_loop.withdraw(card.system_id))
        step.support = EMULATED
        step.note = "through app.state.proactive_loop.withdraw (no route withdraws a card)"

    def _policy_hold(self, step: Step) -> None:
        if self.release_by != "policy":
            step.support, step.note = UNSUPPORTED, "the press condition holds for good; there is nothing to switch"
            return
        self._post("/study/hold", {"hold": True, "source": "policy"})
        self.holding = True

    def _release(self, step: Step, how: str, kind: Optional[str]) -> None:
        if how != self.release_by:
            step.support, step.note = UNSUPPORTED, f"this app releases by {self.release_by}"
            return
        if how == "policy":
            self._post("/study/hold", {"hold": False, "source": "policy"})
            self.holding = False
            live, _ = self._read_queue()
            # What the release brought up: the card on screen now, when the
            # screen was free before. Behind another card it waits its turn.
            step.shown = live if step.data.get("free_before") else None
            return
        spec = _KINDS[kind or "email"]
        # If the queue holds no card of this kind the current code takes the
        # line on screen as a typed request; the model is scripted for that,
        # so the driver sees a new card rather than an error.
        self._script_draft(kind or "email")
        self.llm.answers[RequestReading] = RequestReading(kind="do", skill=spec["skill"], request=spec["screen"])
        self._post("/study/seen", {"app": "Task", "text": spec["screen"]})
        body = self._post("/press", {"kind": "auto"})
        raw = body.get("card")
        step.data["read"] = body.get("trace", {}).get("read")
        if raw is None:
            step.note = str(body.get("trace", {}).get("reason") or "nothing came up")
            return
        if str(raw["id"]) not in self._cards:
            step.made = self._card(raw, "requested")
            step.note = "the press made a new card instead of bringing one up"
        step.shown = self._card(raw)

    def _host_report(self, step: Step, execution: ExecutionSeen, status: str) -> None:
        if B0Driver._report_route is None:
            paths = self._http().get("/openapi.json").json().get("paths", {})
            B0Driver._report_route = "/executed" in paths
        assert not B0Driver._report_route, "this is not the base code: it has POST /executed (use the b1 driver)"
        step.support = UNSUPPORTED
        step.note = ("no route takes the host's report, and /outcomes keeps one record per proposal "
                     "with no separate execution outcome")
