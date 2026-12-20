"""The driver of the WEB INSTANCE: `web_assistant.app.create_app`, for the
lifecycle harness of the first validation
(services/assistant/validation/lifecycle/: driver.py, rules.py,
test_lifecycle_machine.py), which runs on it unchanged.

How each operation of the harness reaches the web instance:

    prepare_requested   POST /ask {words}: typed words whose verb routes to the capability
    supersede           POST /ask with a card up; the model reads a new request
    prepare_unsolicited app.state.proactive.offer(reading): the function POST /observe
                        calls when a page gives a cue (emulated, as in sut_b1.py)
    view                GET /queue
    edit, "said"        POST /ask with a card up; the model reads a change to it
    edit, "form"        kept by the interface and sent with the approval (emulated, as in sut_b1.py)
    approve, reject     POST /confirm {candidate_id, revision, approved[, edited_content]}
    evidence_update     POST /observe: the page region a candidate cites is observed with other text
    expire              the clock moves past WEB_ASSISTANT_TTL_SECONDS
    withdraw            app.state.proactive.withdraw(card id) (emulated, as in sut_b1.py)
    policy_hold         POST /initiative/signals {<signal>: true}: the holding policy holds
    release, "policy"   POST /initiative/signals {<signal>: false}, then the queue is read
    release, "key"      POST /observe of the page the candidate was made for, then POST /press
    host_report         POST /executed {candidate_id, revision, status}

The harness names two kinds of candidate "email" and "notes" (driver.KINDS).
They are labels: here "email" is a filled form and "notes" is a route.

Nothing of the core or of the harness is edited. Time is the driver's clock,
handed to `create_app` (the web instance takes its clocks as arguments, so no
module's `datetime` is replaced). Two settings are fixed while the app is
assembled: the proactive cue is off (an observation must not offer a card
behind the harness's back) and the only initiative policy is the one the
driver switches.

Which policy that is, is `WEB_LIFECYCLE_HOLD`:

    kept_back      (default) a policy of this module (it is its own extension,
                   `register` below): it holds while the signal `kept_back` is
                   on, lets the key release, and does NOT keep a candidate
                   alive past its lifetime. The first validation's machine ran
                   on holds of this kind (sut_b1.py: the study's hold, the
                   press condition), so the two runs compare like with like.
    while_typing   the web instance's own policy, which keeps a held candidate
                   alive. rules.py reads `expire()` as the end of every open
                   candidate (it was written before a policy could extend a
                   lifetime), so this run shows where the two disagree.

Architecture v2 (the harness at v2: rules I1 to I8, `veto_window_passes`):

    veto_window_passes  the clock moves past the authorization policy's veto
                        window; the queue is read when the step is observed,
                        and reading the queue is where this instance decides
                        the approvals that are due (app.py)

`WEB_LIFECYCLE_AUTH=1` switches on an authorization policy of this module
(`AfterVeto`: it approves whatever it is asked about after `WINDOW` seconds).
The core asks it only about a capability whose authority is "policy": here
the route, which is the harness's "notes"; the filled form, its "email",
waits for the person. That is the same division sut_b2.py has, so rule I8
reads this run as it reads b2. Without the setting no policy is on and
`veto_window_passes` says it is unsupported, as on b1.

With `while_typing` as the hold the driver says that the hold keeps
candidates alive (`hold_keeps_alive`), which rule I6 as made precise in v2
(K5) takes into account.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

from fastapi.testclient import TestClient

from validation.lifecycle.driver import (
    EMULATED, NATIVE, UNSUPPORTED, Card, Driver, ExecutionSeen, Observation, OutcomeSeen, RecordingExecutor, Ref, ScriptedModel,
    Step, View, edited_copy,
)
from web_assistant.app import create_app
from web_assistant.capabilities.fill_form import FieldValue, FormFill
from web_assistant.capabilities.navigate import Route, RouteStep
from web_assistant.need_inference import NeedReading
from web_assistant.page_context import FormField, Link, PageObservation, Region

HOLD = os.environ.get("WEB_LIFECYCLE_HOLD", "").strip() or "kept_back"
SIGNAL = {"kept_back": "kept_back", "while_typing": "typing"}[HOLD]


AUTH = os.environ.get("WEB_LIFECYCLE_AUTH", "").strip() not in ("", "0", "off", "false")
WINDOW = 30.0      # shorter than a card's lifetime, as in sut_b2.py


class AfterVeto:
    """Approves whatever the core asks it about, after the window (the driver's authorization policy)."""

    name = "val_after_veto"

    def decide(self, ctx):
        from assistant.extension_api import AuthorizationDecision
        return AuthorizationDecision.auto_after(WINDOW, "the lifecycle driver's policy")


class KeptBack:
    """Holds every unasked candidate while the signal is on; the key may bring one up; no keep-alive."""

    name = "kept_back"

    def decide(self, ctx):
        from assistant.extension_api import Decision
        return Decision.hold("kept back", key_releasable=True) if ctx.signals.get("kept_back") is True else Decision.passes()


def register(api) -> None:
    api.register_policy(KeptBack())
    api.register_authorization_policy(AfterVeto())


PROFILE = {"name": "Ada Rossi", "email": "ada.rossi@example.org", "passport": "YA1234567"}

_KINDS: dict[str, dict[str, Any]] = {
    "email": {
        "capability": "fill_form", "component": "FormFill", "schema": FormFill, "typed": "fill in the form", "page": "/book/lisbon",
        "draft": lambda n: FormFill(title=f"Booking: Lisbon. Draft {n}", page="/book/lisbon",
                                    fields=[FieldValue(name=k, value=v) for k, v in PROFILE.items()]),
    },
    "notes": {
        "capability": "navigate", "component": "Route", "schema": Route, "typed": "take me to the Lisbon booking form", "page": "/",
        "draft": lambda n: Route(title=f"Booking form: Lisbon. Draft {n}", steps=[
            RouteStep(label="Lisbon", url="/trip/lisbon"), RouteStep(label="Book this trip", url="/book/lisbon")]),
    },
}
_KIND_OF_COMPONENT = {spec["component"]: kind for kind, spec in _KINDS.items()}
# What `evidence_update(which)` rewrites: the region a filled form rests on, and the one a route rests on.
_EVIDENCE = ("/book/lisbon#form", "/trip/lisbon#actions")


def _pages(takes: dict[str, int]) -> dict[str, PageObservation]:
    """The fixture site as observed; `takes[id]` rewrites that region's text (same id, other text)."""
    said = lambda evidence_id, text: text + (f" -- corrected, take {takes[evidence_id]}" if takes.get(evidence_id) else "")
    return {
        "/": PageObservation(url="http://site/", title="Trips", regions=[
            Region(id="trips", text="Lisbon 3 nights from 420 EUR.", links=[Link(label="Lisbon", url="/trip/lisbon")])]),
        "/trip/lisbon": PageObservation(url="http://site/trip/lisbon", title="Lisbon", regions=[
            Region(id="price", text="Lisbon, 3 nights, 420 EUR per person."),
            Region(id="actions", text=said("/trip/lisbon#actions", "Book this trip"), links=[Link(label="Book this trip", url="/book/lisbon")])]),
        "/book/lisbon": PageObservation(url="http://site/book/lisbon", title="Booking: Lisbon",
                                        regions=[Region(id="form", text=said("/book/lisbon#form", "Booking form: name, email, passport"))],
                                        fields=[FormField(name=k, label=k.capitalize(), required=True) for k in PROFILE]),
    }


class WebDriver(Driver):
    name = "web"
    hold_keeps_alive = HOLD == "while_typing"          # K5: the hold restarts a waiting candidate's lifetime
    veto_window: Optional[float] = WINDOW if AUTH else None

    def __init__(self, release_by: str = "policy") -> None:
        super().__init__(release_by)
        self._handles: dict[str, str] = {}
        self._takes: dict[str, int] = {}
        self._local = threading.local()
        self.llm = ScriptedModel()
        self.executor = RecordingExecutor()
        before = {k: os.environ.get(k) for k in ("WEB_ASSISTANT_POLICIES", "WEB_ASSISTANT_TTL_SECONDS", "WEB_ASSISTANT_EXTENSIONS",
                                                 "WEB_ASSISTANT_AUTHORIZATION_POLICIES", "WEB_ASSISTANT_PREPARATION_POLICIES")}
        from web_assistant.app import EXTENSIONS
        os.environ.update({"WEB_ASSISTANT_POLICIES": HOLD, "WEB_ASSISTANT_TTL_SECONDS": str(int(self.ttl_seconds)),
                           "WEB_ASSISTANT_EXTENSIONS": f"{EXTENSIONS},{__name__}",
                           "WEB_ASSISTANT_AUTHORIZATION_POLICIES": AfterVeto.name if AUTH else "",
                           "WEB_ASSISTANT_PREPARATION_POLICIES": ""})
        try:
            self.app = create_app(llm=self.llm, profile=dict(PROFILE), executor=self.executor, now=self.clock.now,
                                  monotonic=self.clock.monotonic, proactive=False)
        finally:
            for k, v in before.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.client = TestClient(self.app)
        assert self.app.state.authorization.names() == ([AfterVeto.name] if AUTH else [])
        for path in ("/trip/lisbon", "/", "/book/lisbon"):
            self._see(path)
        if release_by == "key":
            self._post("/initiative/signals", {SIGNAL: True})     # kept back for good: only the key brings one up

    def close(self) -> None:
        pass    # nothing was patched

    def observe(self, outcomes: bool = True) -> Observation:
        seen = super().observe(outcomes)
        seen.veto_window = self.veto_window
        return seen

    def veto_window_passes(self) -> Step:
        if not AUTH:
            return super().veto_window_passes()

        def body(step: Step) -> None:
            self.clock.advance(WINDOW + 1.0)
            step.data["seconds"] = WINDOW + 1.0
            step.support = NATIVE

        return self._step("veto_window_passes", {}, body)

    # -- counts and observations ------------------------------------------------------

    def model_calls(self) -> int:
        return len(self.llm.calls)

    def memory_searches(self) -> int:
        return self.app.state.context.searches

    def _http(self) -> TestClient:
        if threading.current_thread() is threading.main_thread():
            return self.client
        if not hasattr(self._local, "client"):
            self._local.client = TestClient(self.app)
        return self._local.client

    def _post(self, path: str, payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        response = self._http().post(path, json=payload if payload is not None else {})
        response.raise_for_status()
        return response.json()

    def _see(self, path: str) -> None:
        self._post("/observe", {"observation": _pages(self._takes)[path].model_dump(mode="json")})

    def _candidate(self, handle: str) -> str:
        return next(system for system, name in self._handles.items() if name == handle)

    def _card(self, raw: dict[str, Any], origin: str = "unknown") -> Card:
        system, revision = str(raw["candidate_id"]), int(raw["revision"])
        handle = self._handles.setdefault(system, f"c{len(self._handles) + 1}")
        earlier = self.card_of(handle)
        card = Card(ref=Ref(handle, revision), kind=earlier.kind if earlier else _KIND_OF_COMPONENT.get(str(raw.get("component")), "?"),
                    origin=earlier.origin if earlier else origin, content=dict(raw.get("content") or {}),
                    evidence={str(k): str(v) for k, v in (raw.get("evidence") or {}).items()},
                    system_id=str(raw["id"]), valid=raw.get("validity", "valid") == "valid")
        self._cards.setdefault(card.system_id, card)
        return card

    def executions(self) -> list[ExecutionSeen]:
        out = []
        for i, call in enumerate(list(self.executor.calls)):
            handle = self._handles.get(str(call["candidate_id"]))
            out.append(ExecutionSeen(index=i, ref=Ref(handle, int(call["revision"])) if handle else None,
                                     system_id=call["system_id"], content=call["content"]))
        return out

    def _read_queue(self) -> tuple[Optional[Card], int]:
        body = self._http().get("/queue").json()
        return (self._card(body["live"]) if body["live"] else None), int(body["waiting"])

    def _read_outcomes(self) -> list[OutcomeSeen]:
        body = self._http().get("/outcomes").json()
        ran = {(str(a["candidate_id"]), int(a["revision"])): str(a["status"]) for a in body["executions"]}
        out = []
        for row in body["outcomes"]:
            handle = self._handles.get(str(row["candidate_id"]))
            out.append(OutcomeSeen(ref=Ref(handle, int(row["revision"])) if handle else None, system_id=str(row["proposal_id"]),
                                   decision=str(row["outcome"]), execution=ran.get((str(row["candidate_id"]), int(row["revision"])))))
        return out

    # -- preparing ------------------------------------------------------------------------

    def _script(self, kind: str) -> dict[str, Any]:
        spec = _KINDS[kind]
        self._drafts += 1
        self.llm.answers.update({
            NeedReading: NeedReading(kind="do", capability=spec["capability"], request=spec["typed"]),
            spec["schema"]: spec["draft"](self._drafts),
        })
        return spec

    def _made(self, step: Step, raw: Optional[dict[str, Any]], origin: str, waiting_before: int) -> None:
        if raw is None or str(raw.get("id")) in self._cards:
            _, waiting = self._read_queue()
            step.data["held_back"] = waiting > waiting_before
            step.note = step.note or "no new card came back"
            return
        step.made = self._card(raw, origin)

    def _prepare_requested(self, step: Step, kind: str) -> None:
        _, waiting = self.screen()
        spec = self._script(kind)
        self._see(spec["page"])
        body = self._post("/ask", {"words": spec["typed"]})
        step.note = str(body["trace"].get("reason") or "") if body.get("card") is None else ""
        self._made(step, body.get("card"), "requested", waiting)

    def _supersede(self, step: Step, kind: str) -> None:
        live, waiting = self.screen()
        if live is None:
            raise RuntimeError("supersede needs a card on screen")
        step.ref = live.ref
        spec = self._script(kind)
        body = self._post("/ask", {"words": spec["typed"]})
        step.data["next_kind"] = body["trace"].get("reading")
        self._made(step, body.get("card"), "requested", waiting)

    def _prepare_unsolicited(self, step: Step, kind: str) -> None:
        _, waiting = self.screen()
        spec = self._script(kind)
        self._see(spec["page"])
        made = self.app.state.proactive.offer(NeedReading(kind="do", capability=spec["capability"], request=spec["typed"]))
        step.support = EMULATED
        step.note = "through app.state.proactive.offer (what POST /observe calls on a cue)"
        self._made(step, made.model_dump(mode="json") if made is not None else None, "unsolicited", waiting)

    # -- editing and deciding -----------------------------------------------------------------

    def _edit_said(self, step: Step, interface: str, view: View) -> None:
        card = view.card
        spec = _KINDS[card.kind]
        self._edits += 1
        edited, key, value = edited_copy(card.content, self._edits)
        message = f"change the {key} to {value}"
        self.llm.answers.update({NeedReading: NeedReading(kind="change", request=message),
                                 spec["schema"]: spec["schema"].model_validate(edited)})
        body = self._post("/ask", {"words": message})
        step.data["next_kind"] = body["trace"].get("reading")
        raw = body.get("card")
        if body["trace"].get("reading") != "change" or raw is None or str(raw["id"]) in self._cards:
            step.note = f"not applied: {body['trace'].get('reason') or body['trace'].get('reading')}"
            return
        step.made = self._card(raw)
        step.note = "the same candidate at its next revision"
        self.views[interface] = View(card=step.made)

    def _decide(self, card: Card, approved: bool, edited: Optional[dict[str, Any]] = None) -> str:
        payload: dict[str, Any] = {"candidate_id": self._candidate(card.ref.candidate), "revision": card.ref.revision, "approved": approved}
        if edited is not None:
            payload["edited_content"] = edited
        return str(self._post("/confirm", payload)["outcome"]["outcome"])

    def _send_approval(self, card: Card, edited: Optional[dict[str, Any]]) -> str:
        return self._decide(card, True, edited)

    def _send_rejection(self, card: Card) -> str:
        return self._decide(card, False)

    # -- the world around a candidate ------------------------------------------------------------

    def _evidence_update(self, step: Step, which: int) -> None:
        evidence_id = _EVIDENCE[which % len(_EVIDENCE)]
        self._takes[evidence_id] = self._takes.get(evidence_id, 0) + 1
        before = self.app.state.context.current
        self._see(evidence_id.split("#")[0])
        if before is not None:      # the person is where they were: the other page changed behind them
            self._post("/observe", {"observation": before.model_dump(mode="json")} if before.path != evidence_id.split("#")[0]
                       else {"observation": _pages(self._takes)[before.path].model_dump(mode="json")})
        step.data.update(claim=evidence_id, version=self.app.state.context.versions([evidence_id])[evidence_id])
        step.note = "the page region was observed with other text; the ledger asks for versions when a card is read or approved"

    def _withdraw(self, step: Step, card: Card) -> None:
        step.data["withdrawn"] = bool(self.app.state.proactive.withdraw(card.system_id))
        step.support = EMULATED
        step.note = "through app.state.proactive.withdraw (no route withdraws a card)"

    def _policy_hold(self, step: Step) -> None:
        if self.release_by != "policy":
            step.support, step.note = UNSUPPORTED, "cards are kept back for good; there is nothing to switch"
            return
        self._post("/initiative/signals", {SIGNAL: True})
        self.holding = True

    def _release(self, step: Step, how: str, kind: Optional[str]) -> None:
        if how != self.release_by:
            step.support, step.note = UNSUPPORTED, f"this app releases by {self.release_by}"
            return
        if how == "policy":
            self._post("/initiative/signals", {SIGNAL: False})
            self.holding = False
            live, _ = self._read_queue()
            step.shown = live if step.data.get("free_before") else None
            return
        spec = self._script(kind or "email")     # if nothing of this kind waits, the press reads the page instead
        self._see(spec["page"])
        body = self._post("/press")
        raw = body.get("card")
        step.data["read"] = body["trace"].get("reading")
        if raw is None:
            step.note = str(body["trace"].get("reason") or "nothing came up")
            return
        if str(raw["id"]) not in self._cards:
            step.made = self._card(raw, "requested")
            step.note = "the press made a new card instead of bringing one up"
        step.shown = self._card(raw)

    def _host_report(self, step: Step, execution: ExecutionSeen, status: str) -> None:
        if status == "none":
            step.note = "the report never arrives: nothing is posted"
            return
        answer = self._http().post("/executed", json={"proposal_id": execution.system_id, "status": status,
                                                      "detail": f"reported by the validation harness: {status}"})
        step.data["answer"] = answer.status_code
        if answer.status_code != 200:
            step.note = f"the report was not taken: {answer.json().get('detail')}"
