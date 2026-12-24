"""The web instance's **assembly**, and responsibilities 4 and 5 of the
architectural model, *availability and presentation* and *authorization and
execution* (the architectural model figure of the paper;
docs/architecture/services/web-assistant.md), which it does not implement: it
builds them from the frozen core of ProNInv, unchanged.

    from the core (services/assistant/assistant/)        what it is here
    pipeline/surface_queue.py   SurfaceQueue             one card at a time, expiry, hold and release
    pipeline/initiative.py      PolicyChain, Signals     the initiative policies are asked here
    pipeline/lifecycle.py       LifecycleLedger          candidate, revision, evidence, one execution
    action/confirm_gate.py      ConfirmGate              the decision, with an edit checked by the schema
    action/execution.py         Execution                runs only a recorded approval
    action/skills/base.py       SkillRegistry            the capabilities and how each is shown
    extension_api.py            ExtensionAPI             capabilities and policies registered by name

What is the instance's own is the domain: `page_context.py` (responsibility
1), `need_inference.py` (2), `assistance_construction.py` (3), the
capabilities and policies it registers, and the host in the page (`host/`).
It imports nothing of ProNInv's own assembly (`assistant.app`).

The three initiative configurations are three routes to one construction:
`POST /ask` (typed words), `POST /press` (a key, no words) and `POST /observe`
(a page as it loads or changes, after which the assistant may offer unasked).

The ledger asks `PageContext.versions` where ProNInv's asks the Memory API: a
page region that changed makes the candidates that cite it stale. An action of
several steps asks again before each step (`POST /execution/step`).

Architecture v2 (services/assistant/validation/SCENARIOS-v2.md; this
instance's own web_validation/SCENARIOS-v2.md) adds two kinds of policy and a
choice at run time, all three from the core, unchanged:

    pipeline/preparation.py     PreparationChain         asked before an unasked draft is prepared
    pipeline/authorization.py   AuthorizationChain       asked when a draft is shown: the person, or
                                                         the policy after a veto window
    pipeline/initiative.py      PolicyChain.reset        `POST /initiative/policies`

ProNInv asks the preparation chain from its proactive loop and decides the
due approvals from a timer thread, both in its own assembly. This instance has
neither: it asks the preparation chain where a page's cue would start a
preparation, and again whenever something that could end a deferral arrives (a
signal, a reading of the queue); and it decides the due approvals when the
queue is read, which the page does several times a second. A policy-approved
draft is handed to the page with that reading, once.

Settings are read here, where the thing is assembled (AGENTS.md):
`WEB_ASSISTANT_EXTENSIONS`, `WEB_ASSISTANT_POLICIES`,
`WEB_ASSISTANT_PREPARATION_POLICIES`, `WEB_ASSISTANT_AUTHORIZATION_POLICIES`,
`WEB_ASSISTANT_TTL_SECONDS`, `WEB_ASSISTANT_PROACTIVE`, `WEB_ASSISTANT_CARD_UI`.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from assistant.action.action_proposal import ActionProposal
from assistant.action.confirm_gate import ConfirmGate
from assistant.action.execution import Execution, ExecutionRecord
from assistant.action.skills.base import SkillRegistry, meta_of
from assistant.extension_api import ExtensionAPI, load_extensions
from assistant.models import Intent, Situation, Surfaceable
from assistant.pipeline.authorization import AuthorizationChain, AuthorizationContext
from assistant.pipeline.initiative import PolicyChain, Signals
from assistant.pipeline.lifecycle import LifecycleLedger
from assistant.pipeline.pause_gate import PauseGate
from assistant.pipeline.preparation import PreparationChain, PreparationContext
from assistant.pipeline.surface_queue import SurfaceQueue
from assistant.recall.recall_card import RecallCard

from .assistance_construction import AssistanceConstruction
from .need_inference import NeedInference, NeedReading
from .page_context import PageContext, PageObservation

logger = logging.getLogger(__name__)

EXTENSIONS = ("web_assistant.capabilities.fill_form,web_assistant.capabilities.navigate,"
              "web_assistant.policies.while_typing,web_assistant.policies.page_settled,"
              # v2: registered, and asked only when their setting names them
              "web_assistant.policies.prepare_in_form,web_assistant.policies.route_after_veto,"
              "web_assistant.policies.attended_while_typing")
POLICIES = "while_typing,page_settled"
HOST = Path(__file__).parent / "host"


class ObserveRequest(BaseModel):
    observation: PageObservation
    signals: dict[str, Any] = {}


class AskRequest(BaseModel):
    words: str


class ConfirmRequest(BaseModel):
    proposal_id: str = ""
    candidate_id: Optional[str] = None
    revision: Optional[int] = None
    approved: bool = True
    edited_content: Optional[dict[str, Any]] = None


class ExecutedRequest(BaseModel):
    proposal_id: str = ""
    candidate_id: Optional[str] = None
    revision: Optional[int] = None
    status: str = "done"
    detail: str = ""


class StepRequest(BaseModel):
    candidate_id: str
    revision: int
    step: int


class HostHandOff:
    """Stands where ProNInv's executor stands: an approved draft is handed to
    the page, which does it and reports (`POST /executed`). Nothing runs here."""

    def __init__(self) -> None:
        self.records: list[ExecutionRecord] = []

    def __call__(self, proposal: ActionProposal, content: BaseModel) -> ExecutionRecord:
        record = ExecutionRecord(proposal_id=str(proposal.id), skill=proposal.skill, content=content.model_dump(mode="json"),
                                 executed=False, detail="handed to the page")
        self.records.append(record)
        return record


class Proactive:
    """Offering unasked, and taking back: what `POST /observe` does when the
    page gives a cue, as two functions (the validation harness calls them where
    ProNInv's calls its proactive loop's)."""

    def __init__(self, offer: Callable[[NeedReading], Optional[Surfaceable]], withdraw: Callable[[str], bool]) -> None:
        self.offer, self.withdraw = offer, withdraw


def create_app(llm: Any = None, profile: Optional[dict[str, str]] = None, executor: Any = None,
               now: Optional[Callable[[], datetime]] = None, monotonic: Callable[[], float] = time.monotonic,
               proactive: Optional[bool] = None) -> FastAPI:
    now = now or (lambda: datetime.now(timezone.utc))
    ttl = float(os.environ.get("WEB_ASSISTANT_TTL_SECONDS", "300") or 300)
    # The desktop app's card, loaded in the page as it is; beside this package in the repository unless set.
    here = Path(__file__).resolve().parents
    card_ui = Path(os.environ.get("WEB_ASSISTANT_CARD_UI", "") or (here[3] / "apps/proninv/ui" if len(here) > 3 else "/nonexistent"))
    if proactive is None:
        proactive = os.environ.get("WEB_ASSISTANT_PROACTIVE", "on").strip().lower() not in ("off", "0", "false", "")

    # -- the domain: responsibilities 1 to 3 -----------------------------------
    context = PageContext(profile)
    registry = SkillRegistry([])
    extensions = ExtensionAPI(registry)
    load_extensions(os.environ.get("WEB_ASSISTANT_EXTENSIONS", EXTENSIONS), extensions, contain=True)
    need = NeedInference(context, registry, llm, now=now)
    construct = AssistanceConstruction(context, registry, llm, ttl_seconds=ttl, now=now)

    # -- the core: responsibilities 4 and 5, unchanged ---------------------------
    pause_gate = PauseGate(quiet_seconds=0.0, clock=monotonic)
    signals = Signals(pause_gate)
    chain = PolicyChain([], signals=signals)
    extensions.select_policies(os.environ.get("WEB_ASSISTANT_POLICIES", POLICIES), chain)
    # v2: neither kind is asked unless its setting names a policy, as in the core.
    preparation = PreparationChain(signals=signals)
    extensions.select("preparation", os.environ.get("WEB_ASSISTANT_PREPARATION_POLICIES", ""), preparation)
    authorization = AuthorizationChain(signals=signals)
    extensions.select("authorization", os.environ.get("WEB_ASSISTANT_AUTHORIZATION_POLICIES", ""), authorization)
    ledger = LifecycleLedger(versions=context.versions, now=now)
    queue = SurfaceQueue(pause_gate=pause_gate, advance_on_dismiss=False, clear_on_empty_offer=True, clock=monotonic,
                         policies=chain, now=now, ledger=ledger)
    gate = ConfirmGate(registry, ledger)
    execution = Execution(registry, executor or HostHandOff())

    app = FastAPI(title="web-assistant")
    # The host script runs in the pages of another origin (the site).
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    offered: dict[tuple[str, str, str], str] = {}     # (path, capability, form state) -> the candidate offered for it
    page_of: dict[str, str] = {}                      # a card's id -> the page its need arose on
    deferred: dict[tuple[str, str, str], datetime] = {}   # a cue whose preparation a policy deferred -> since when
    prepared_at: list[datetime] = []                  # when each unasked preparation was made, oldest first
    changed_at: list[datetime] = []                   # when the page last changed (one entry)
    handed: list[dict[str, Any]] = []                 # policy-approved drafts the page has not been handed yet

    def card_json(card: Optional[Surfaceable]) -> Optional[dict[str, Any]]:
        return ledger.present(card).model_dump(mode="json") if card is not None else None

    def offer(intent: Optional[Intent], shown: Optional[ActionProposal] = None) -> tuple[Optional[Surfaceable], str]:
        """From a need to the queue: retrieve, construct, register, offer."""
        if intent is None:
            return None, "no need was read"
        ranked = construct.retrieve(intent)
        card = construct(intent, ranked, shown)
        if card is None:
            queue.offer(intent, None, ranked, construct)
            return None, "nothing could be constructed from the evidence"
        page_of[str(card.id)] = str(intent.payload.get("path", ""))
        if shown is not None:
            page_of[str(card.id)] = page_of.get(str(shown.id), page_of[str(card.id)])
            queue.revise(str(shown.id), card)
            gate.register(card)             # the same candidate at its next revision
            return card, "the draft was changed"
        if isinstance(card, ActionProposal):
            gate.register(card)
        queue.offer(intent, card, ranked, construct)
        return card, ""

    def offer_unasked(reading: NeedReading) -> Optional[Surfaceable]:
        intent = need._intent(reading, user_initiated=False, reason="noticed")
        return offer(intent)[0]

    def live_draft() -> Optional[ActionProposal]:
        card = queue.current()
        return card if isinstance(card, ActionProposal) else None

    # -- preparing unasked: the preparation policies decide when (v2) ----------------

    def prepare_unasked() -> tuple[Optional[Surfaceable], str]:
        """The page gives a cue (need_inference.cue, no model): a draft is
        prepared for it, once for a form as it is, unless a preparation
        policy defers it. Returns the card made, and the deferral's reason.

        Asked for the page in front only, so a deferral ends with the page:
        what is prepared later is prepared from the page as it is then. What
        the core's context calls `last_heard` is here when the page last
        changed, and `readings` the unasked preparations made so far."""
        page = context.current
        cue = need.cue() if proactive and page is not None else None
        for key in [k for k in deferred if page is None or k[0] != page.path]:
            del deferred[key]
        if cue is None:
            return None, ""
        key = (page.path, cue.capability, repr([(f.name, f.required) for f in page.fields]))
        known = offered.get(key)
        if known is not None and ledger.state(_Named(known)) in ("held", "open", "approved"):
            return None, ""
        if preparation.names():
            decision = preparation.decide(PreparationContext(
                now=now(), situation=Situation(as_of=now(), app_name="browser", window_name=page.title, recent_transcript=page.text()),
                unread_since=deferred.get(key), last_heard=changed_at[0] if changed_at else None,
                readings=tuple(prepared_at), signals=signals.view()))
            if decision.skips:
                deferred.setdefault(key, now())
                return None, f"{decision.policy}: {decision.reason}"
        deferred.pop(key, None)
        prepared_at.append(now())
        made, _ = offer(need.noticed())
        if made is not None:
            offered[key] = str(made.candidate_id)
        return made, ""

    # -- authorizing: the person, or a policy after a veto window (v2) ---------------

    def authorize_shown(card: Surfaceable) -> None:
        """A draft is in front of the person: the authorization policies say
        whether one of them approves it after a veto window. The core's chain
        does not ask them about a capability only the person may authorize."""
        skill = getattr(card, "skill", "")
        authority = meta_of(registry.get(skill)).authority if skill in registry.names() else "user"
        decision = authorization.decide(AuthorizationContext(now=now(), proposal=card, skill=skill, authority=authority,
                                                             signals=signals.view()))
        if decision.automatic and ledger.schedule(card, decision.policy, now() + timedelta(seconds=decision.seconds)):
            logger.info("authorization: %s approves %s after %.0f s unless the person decides", decision.policy,
                        str(card.id)[:8], decision.seconds)

    if authorization.names():
        ledger.on_open = authorize_shown

    def authorize_due() -> list[dict[str, Any]]:
        """The policy approvals whose veto window has ended, decided through
        the same gate and ledger as the person's. What the page is to do for
        each is kept until the page reads the queue (`handed`), and handed
        out once: the page, not the assistant, executes here."""
        done: list[dict[str, Any]] = []
        if not authorization.names():
            return done
        for proposal_id, candidate_id, revision, policy in ledger.due():
            try:
                decided = gate.confirm(proposal_id, True, None, candidate_id=candidate_id, revision=revision,
                                       execute=execution, by=policy)
            except Exception as exc:
                logger.exception("authorization: the policy-approved %s failed when it ran", proposal_id)
                done.append({"proposal_id": proposal_id, "outcome": "failed", "detail": str(exc), "policy": policy})
                continue
            if decided.proposal is not None and decided.changed:
                queue.dismiss(str(decided.proposal.id), reason=decided.outcome.outcome)
                if decided.execution is not None:
                    handed.append(hand_over(decided))
            done.append({**decided.outcome.model_dump(mode="json"), "policy": policy})
        return done

    def hand_over(decided: Any) -> dict[str, Any]:
        """What the page is to do: the approved revision's content, never what an interface holds."""
        return {**decided.execution.model_dump(mode="json"), "component": getattr(decided.proposal, "component", ""),
                "candidate_id": str(decided.proposal.candidate_id), "revision": decided.outcome.revision}

    # -- observing: responsibility 1, and the proactive configuration --------------

    @app.post("/observe")
    def observe(request: ObserveRequest) -> dict[str, Any]:
        page = request.observation
        changed = context.observe(page)
        # What the core calls the transcript is here what is read on the page:
        # its quiet timer then measures how long the page has not changed.
        signals.observe(Situation(as_of=now(), app_name="browser", window_name=page.title, recent_transcript=page.text()))
        if request.signals:
            signals.report(request.signals)
        if changed or not changed_at:
            changed_at[:] = [now()]
        made, why = prepare_unasked()
        return {"changed": changed, "offered": str(made.id) if made is not None else None, "deferred": why}

    @app.post("/initiative/signals")
    def report_signals(values: dict[str, Any]) -> dict[str, Any]:
        try:
            signals.report(values)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        made = prepare_unasked()[0] if deferred else None      # a signal may end a deferral
        return {"signals": sorted(values), "offered": str(made.id) if made is not None else None}

    @app.post("/initiative/policies")
    def initiative_policies(body: dict[str, Any]) -> dict[str, Any]:
        """Which initiative policies are asked, chosen while the assistant
        runs (v2, K3): `{"active": ["name", ...]}` replaces the chain with
        these registered ones, in that order, through the core's
        `PolicyChain.reset`. A name nothing registered is refused (422) and
        nothing changes. What the person asks for is still never held."""
        names = body.get("active")
        if not isinstance(names, list) or not all(isinstance(n, str) and n.strip() for n in names):
            raise HTTPException(status_code=422, detail='{"active": [names of registered initiative policies]}')
        unknown = [n for n in names if n not in extensions.policies]
        if unknown:
            raise HTTPException(status_code=422, detail=f"not a registered initiative policy: {', '.join(unknown)} "
                                                        f"(registered: {', '.join(extensions.policies) or 'none'})")
        try:
            chain.reset([extensions.policies[n][0] for n in names])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"policies": chain.names(), "registered": sorted(extensions.policies)}

    # -- asking and pressing: the two user-initiated configurations -----------------

    @app.post("/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        shown = live_draft()
        intent = need.asked(request.words, shown=str(shown.content) if shown is not None else None)
        reading = intent.payload["reading"] if intent is not None else "none"
        card, reason = offer(intent, shown if reading == "change" else None)
        return {"card": card_json(card), "trace": {"reading": reading, "reason": reason}}

    @app.post("/press")
    def press() -> dict[str, Any]:
        """The key. A card made earlier for this page and kept back by a policy
        that lets the key release it comes up as it was made; with none, the
        page says what the press is for."""
        here = context.current.path if context.current is not None else ""
        held = {card_id for _, card_id, _ in queue.held(key_releasable=True) if page_of.get(card_id) == here}
        released = queue.release(lambda c: str(c.id) in held) if held else None
        if released is not None:
            return {"card": card_json(released), "trace": {"reading": "released", "reason": "a card kept back came up"}}
        intent = need.pressed()
        card, reason = offer(intent)
        return {"card": card_json(card), "trace": {"reading": intent.payload["reading"] if intent else "none", "reason": reason}}

    # -- presentation: what every interface reads -------------------------------------

    @app.get("/queue")
    def read_queue() -> dict[str, Any]:
        authorize_due()                 # a veto window that ended is decided before the queue is read
        if deferred:
            prepare_unasked()           # time passing may end a deferral
        live = queue.current()
        window = ledger.scheduled(live) if live is not None else None
        veto = ({"policy": window[0], "seconds": max(0.0, (window[1] - now()).total_seconds())}
                if window is not None and window[2] == live.revision else None)
        return {"live": card_json(live), "waiting": queue.waiting_count(),
                "held": [{"id": card_id, "policy": d.policy, "reason": d.reason} for _, card_id, d in queue.held()],
                # v2: the policy that will approve the card on screen, and in how long; and a
                # policy-approved draft for the page to do, handed out once.
                "veto": veto, "run": handed.pop(0) if handed else None}

    @app.post("/dismiss")
    def dismiss(body: dict[str, str]) -> dict[str, Any]:
        queue.dismiss(str(body.get("id", "")), reason="closed")
        return {"live": card_json(queue.current())}

    @app.get("/capabilities")
    def capabilities() -> dict[str, Any]:
        kind = lambda model: model.model_fields["kind"].default
        return {"capabilities": registry.describe(), "cards": {kind(RecallCard): {"decides": False}, kind(ActionProposal): {"decides": True}}}

    @app.get("/extensions")
    def extensions_state() -> dict[str, Any]:
        return {"extensions": extensions.report, "left_out": extensions.left_out, "policies": chain.names(),
                "preparation": preparation.names(), "authorization": authorization.names()}

    # -- authorization and execution: the ledger decides --------------------------------

    @app.post("/confirm")
    def confirm(request: ConfirmRequest) -> Any:
        try:
            decided = gate.confirm(request.proposal_id, request.approved, request.edited_content,
                                   candidate_id=request.candidate_id, revision=request.revision, execute=execution)
        except Exception as exc:
            logger.exception("confirm: the approved %s failed when it ran", request.proposal_id or request.candidate_id)
            why = f"the capability failed: {exc}"
            return JSONResponse({"detail": why, "outcome": {"proposal_id": request.proposal_id, "outcome": "failed", "detail": why}}, status_code=500)
        if decided.proposal is not None and decided.changed:
            queue.dismiss(str(decided.proposal.id), reason=decided.outcome.outcome)
        run = None
        if decided.execution is not None and decided.proposal is not None and decided.changed:
            # What the page is to do: the approved revision's content, never what
            # an interface holds. Handed to the one call that made the approval:
            # the ledger answers the same approval again with its first answer
            # (a second interface, a double click), and a host that acted on
            # every answer would submit the form once per interface (found in
            # the browser, 2026-12-07: one execution recorded, two submissions).
            run = hand_over(decided)
        return {"outcome": decided.outcome.model_dump(mode="json"), "execution": run}

    @app.post("/execution/step")
    def execution_step(request: StepRequest) -> dict[str, Any]:
        """Before each step of an approved action of several steps: does what
        it rests on still stand? The ledger compared the evidence when the
        approval was given; a route is still being followed after that. When
        it no longer stands the run ends here, recorded as failed."""
        attempt = next((a for a in ledger.executions if a.candidate_id == request.candidate_id and a.revision == request.revision), None)
        if attempt is None:
            raise HTTPException(status_code=404, detail="no execution was started under that id")
        if attempt.status != "unknown":
            return {"go": False, "why": f"the run already ended: {attempt.status}"}
        validity = ledger.validity(ledger.card(candidate_id=request.candidate_id, revision=request.revision))
        if validity != "valid":
            why = f"stopped before step {request.step + 1}: what it rests on changed in the page"
            ledger.executed(candidate_id=request.candidate_id, revision=request.revision, status="failed", detail=why)
            return {"go": False, "why": why}
        return {"go": True, "why": ""}

    @app.post("/executed")
    def executed(request: ExecutedRequest) -> dict[str, Any]:
        attempt = ledger.executed(request.proposal_id, request.status, request.detail,
                                  candidate_id=request.candidate_id, revision=request.revision)
        if attempt is None:
            raise HTTPException(status_code=404, detail="no execution was started under that id")
        return {"execution": attempt.model_dump(mode="json")}

    @app.get("/outcomes")
    def outcomes() -> dict[str, list[dict[str, Any]]]:
        return {"outcomes": [o.model_dump(mode="json") for o in gate.outcomes],
                "executions": [a.model_dump(mode="json") for a in ledger.executions]}

    # -- the host: the script a page loads --------------------------------------------

    @app.get("/host/bundle.js")
    def host_bundle() -> PlainTextResponse:
        """Everything a page loads, in order: the bridge, the desktop app's
        card as it is (`WEB_ASSISTANT_CARD_UI`, the folder apps/proninv/ui),
        this instance's views, the host script."""
        card = card_ui / "card.js"
        if not card.is_file():
            raise HTTPException(status_code=503, detail=f"the card is not at {card} (WEB_ASSISTANT_CARD_UI)")
        parts = [HOST / "bridge.js", card, *sorted((HOST / "views").glob("*.js")), HOST / "content.js"]
        return PlainTextResponse("\n".join(f"// ---- {p.name} ----\n{p.read_text(encoding='utf-8')}" for p in parts),
                                 media_type="application/javascript")

    @app.get("/host/card.css")
    def host_css() -> PlainTextResponse:
        """The card's own styles as they are, the colour variables of the
        desktop app's theme (its `:root` block only: the rest of that file
        styles the app's own pages), then the two interfaces."""
        tokens = (card_ui / "tokens.css").read_text(encoding="utf-8") if (card_ui / "tokens.css").is_file() else ""
        root = re.search(r":root\s*\{.*?\}", tokens, re.S)
        card = (card_ui / "card.css").read_text(encoding="utf-8") if (card_ui / "card.css").is_file() else ""
        return PlainTextResponse("\n".join([root.group(0) if root else "", card, (HOST / "host.css").read_text(encoding="utf-8")]),
                                 media_type="text/css")

    @app.get("/host/{name:path}")
    def host_file(name: str) -> PlainTextResponse:
        path = (HOST / name).resolve()
        if HOST.resolve() not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="no such host file")
        kind = "text/css" if path.suffix == ".css" else "application/javascript"
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type=kind)

    app.state.context, app.state.registry, app.state.queue, app.state.ledger = context, registry, queue, ledger
    app.state.signals, app.state.chain, app.state.need, app.state.construct = signals, chain, need, construct
    app.state.proactive = Proactive(offer_unasked, lambda card_id: queue.withdraw(card_id))
    app.state.preparation, app.state.authorization, app.state.authorize_due = preparation, authorization, authorize_due
    return app


class _Named:
    """A stand-in the ledger's `state` can be asked with: only the candidate id."""

    def __init__(self, candidate_id: str) -> None:
        self.candidate_id = candidate_id
