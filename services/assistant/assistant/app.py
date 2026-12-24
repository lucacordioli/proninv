"""The assistant service: the recall path and the action path.

One FastAPI app for both heads, because they are one pipeline (see
`pipeline/orchestrator.py`). The routes are thin -- they choose a
transcript source, assemble the stages, and call `run()`.

`POST /recall` is the button from the first design review; `POST /action` is
that meeting's "start with an explicit user request". Both take an
optional transcript in the body: given one they replay that text, given
none they ask memory-api for the latest situation update. Same interface
either way, which is what keeps this work from being blocked on
screenpipe running natively.

`POST /press` is the button as the second design review refined it: the moment
is *what follows the press* -- the speech after it, collected by the
press window (pipeline/press_window.py) from memory-api's `GET /turns`
-- one press, one answer; press again, the next answer for the same
moment (no second query), three at most; `POST /dismiss` with reason
"skip" is the TikTok gesture that ends the press. `/recall` and `/action` remain the
raw one-shot calls underneath (the demo script uses them).

`POST /confirm` is the action path's mandatory gate. Nothing executes
without passing through it, and every outcome is recorded. What a card is
from the moment it is prepared to the moment it is executed or dropped is
kept in one place, the lifecycle ledger (pipeline/lifecycle.py): every card
carries its `candidate_id` and `revision`, `/confirm` takes them, and
`POST /executed` is the host's report of what it did.

Every response carries the `trace`, not just the result. A run that
surfaces nothing is the common case and has to be legible -- which stage
stopped, and why -- or a working path and a broken one look identical.
"""

from __future__ import annotations

import contextvars
import dataclasses
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from .action.slot_filling import complete, ground_addresses, lookup_words, user_timezone
from .action import (
    ActionProposal,
    ActionQueryBuilder,
    ActionTrigger,
    BlankReminderGate,
    CommitmentDetector,
    ConfirmGate,
    Execution,
    IntentFilter,
    RequestTrigger,
    SpokenRequestTrigger,
    SkillRouter,
    SlotFilling,
)
from .action.commitment_detector import action_cues
from .action.skills import SkillRegistry, builtin_skills
from .action.skills.base import as_text, is_nested, meta_of
from .extension_api import ExtensionAPI, load_extensions
from .models import MemoryQuery, Situation, Surfaceable
from .pipeline import CandidateRanking, HybridMemory, LLMTiers, MemoryClient, PauseGate, RawMemoryClient, SurfaceQueue, run
from .pipeline.authorization import AuthorizationChain, AuthorizationContext
from .pipeline.initiative import default_chain
from .pipeline.preparation import PreparationChain
from .pipeline.lifecycle import Guards, LifecycleLedger
from .pipeline.surface_queue import share_slot
from .pipeline.llm_tiers import press_rules
from .pipeline.card_layout import LayoutComposer, Render
from .pipeline.card_reviser import CardReviser, Revision, edits_the_card, has_number, with_spellings
from .pipeline.press_window import PressWindow, PressWindowResult, TurnsClient
from .pipeline.proactive_loop import ProactiveLoop, ProactiveReader, ProactiveReading
from .pipeline.study_log import StudyLog, card_text_of, content_keys
from .pipeline.wizard import Wizard
from .pipeline.request_reader import Reading, RequestReader
from .pipeline.voice_map import VoiceMap
from .pipeline.retranscribe_nudge import RetranscribeNudge
from .pipeline.transcript_source import LiveTranscriptSource, ReplayTranscriptSource
from .recall import ButtonRecallTrigger, FormSelector, NoveltyGate, QueryBuilder
from .recall.recall_trigger import CueRecallTrigger
from .recall.recall_card import RecallCard
from .recall.span_summary import Span, SpanSummary, summary_span
from .models import Intent
from .pipeline.card_layout import CardLayout, LayoutBlock, LayoutResult

logger = logging.getLogger(__name__)


# Compose writes `VAR=` for an unset `${VAR:-}`, and float("") raises --
# so an empty value means "unset", not "crash on startup".
def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, "") or default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, "") or default)


class RecallRequest(BaseModel):
    transcript: Optional[str] = None
    app_name: Optional[str] = None
    window_name: Optional[str] = None


class ActionRequest(BaseModel):
    """`request` is what the user asked for, in their own words."""

    request: str
    transcript: Optional[str] = None
    app_name: Optional[str] = None
    window_name: Optional[str] = None


class PressRequest(BaseModel):
    """The button. Given a `transcript` it is replayed as what followed
    the press (tests, demos, the page's paste box); given none the press
    window collects the speech after the press from memory-api and,
    failing that, falls back to the situation before it. `request` is
    only read for `kind="action"`.
    """

    # "auto" is the key (2026-09-23): the press hears the last minute and
    # decides for itself whether it was asked to remember or to do. The two
    # explicit kinds stay for the window, the tests and the demo scripts.
    kind: Literal["auto", "recall", "action"] = "recall"
    transcript: Optional[str] = None
    request: Optional[str] = None
    # The user's rules for this press, on top of the deployment's standing
    # ones (pipeline/llm_tiers.py `with_rules`).
    rules: Optional[str] = None
    app_name: Optional[str] = None
    window_name: Optional[str] = None
    # The UI-generation arm (09-10): "fixed" renders the pipeline's card as
    # is; "json" adds one T2 call that shapes it into a layout the page
    # renders generically. None = the deployment default.
    render: Optional[Render] = None


class DismissRequest(BaseModel):
    """"Not useful." On the recall path this surfaces the next ranked
    candidate; on the action path it simply ends the proposal. Reason
    "skip" ends the press instead: the card goes and nothing follows.
    """

    surface_id: str
    reason: str = ""


class ConfirmRequest(BaseModel):
    """A decision on what the person reviewed: `candidate_id` and `revision`
    as the card carried them, or (an older client) the card's own id alone,
    which names the revision that card is."""

    proposal_id: str = ""
    approved: bool
    edited_content: Optional[dict[str, Any]] = None
    candidate_id: Optional[str] = None
    revision: Optional[int] = None


class ExecutedRequest(BaseModel):
    """The host's report of what it did with an approved proposal."""

    proposal_id: str = ""
    candidate_id: Optional[str] = None
    revision: Optional[int] = None
    status: Literal["done", "failed"]
    detail: str = ""


class RecallResponse(BaseModel):
    card: Optional[dict[str, Any]] = None
    trace: dict[str, Any]
    candidates: list[dict[str, Any]] = []
    waiting: int = 0


class ActionResponse(BaseModel):
    proposal: Optional[dict[str, Any]] = None
    trace: dict[str, Any]
    candidates: list[dict[str, Any]] = []
    waiting: int = 0


class ChatRequest(BaseModel):
    """One typed message to the chat (study mode, 2026-10-05): the baseline
    tool of the study, with the same memory, the same skills and the same
    cards as a press. `rules` and `render` mean what they do on a press."""

    message: str
    rules: Optional[str] = None
    render: Optional[Render] = None


class RateRequest(BaseModel):
    """The three one-tap ratings of one card (study mode, 2026-10-11):
    needed, correct, and could-you-have-done-it-without. Logged, nothing
    else; the app asks for them before a card can be closed or confirmed."""

    card_id: str
    needed: bool
    correct: bool
    could_without: bool


SYSTEM_AUDIO_DEVICE = "System Audio (output)"   # screenpipe's name for the system-audio tap


class CaptureRequest(BaseModel):
    on: bool   # false: pause the capture now; true: let it run again


class HoldRequest(BaseModel):
    hold: bool
    source: str = "quiet"   # who holds: the app's quiet rule ("quiet"), the runner playing the call ("call"), a hand ("manual")


class SeenRequest(BaseModel):
    app: str = "Chat"   # the window it appeared in, as the screen would name it
    text: str           # the line as shown, sender first ("Daniela Ferri: Leonardo, ...")


class WizardPush(BaseModel):
    """A deck entry the wizard shows (pipeline/wizard.py)."""

    card: dict[str, Any]


class WizardTask(BaseModel):
    task: str
    action: Literal["start", "end"]


class PressResponse(BaseModel):
    """`answer` is how many answers this press has shown (0 = nothing on
    screen); `queried` says whether memory was asked -- a second press
    is served from the first press's ranking and costs nothing.
    `trace.next_kind` on a second press is `next candidate` (nothing said
    to the card), `revision` (words about the card: the same card written
    again with them applied) or `correction` (other words: a new
    question)."""

    card: Optional[dict[str, Any]] = None
    trace: dict[str, Any]
    candidates: list[dict[str, Any]] = []
    answer: int = 0
    max_answers: int = 3
    waiting: int = 0
    queried: bool = False
    # Present only in the json arm: the card shaped into a layout
    # (pipeline/card_layout.py). The card itself is always there too.
    layout: Optional[dict[str, Any]] = None


class DismissResponse(BaseModel):
    next: Optional[dict[str, Any]] = None
    waiting: int = 0


class ConfirmResponse(BaseModel):
    outcome: dict[str, Any]
    execution: Optional[dict[str, Any]] = None


def default_registry() -> SkillRegistry:
    """Three skills, no backends wired. The router needs something real
    to choose between -- with one skill its T1 call proves nothing.
    """
    return SkillRegistry(builtin_skills())


def _merge_correction(base: Optional[str], correction: str) -> str:
    """The minute the card answered, then what was said to the card, last
    -- so the last utterance is the correction (2026-09-27)."""
    base = (base or "").strip()
    correction = (correction or "").strip()
    if not base:
        return correction
    if not correction:
        return base
    return f"{base}\n{correction}"


_FILLER = re.compile(r"^(yes|yeah|yep|no|nope|ok|okay|um+|uh+|hmm+|so|right|thanks|thank you|i don'?t know|i'?m not sure|sorry)\b[\s.,!?]*$", re.I)


_QUESTION_START = re.compile(r"^\s*(what|how|who|when|where|which|why|is|are|do|does|did|can|could|tell me|remind me what)\b", re.I)


def _only_filler(transcript: str) -> bool:
    """Whether the person said nothing that asks for anything: every line of
    theirs is a filler, or they said nothing and only others were heard.
    Transcripts without who-said-what (replays, old tests) are never
    judged filler."""
    lines = [l.strip() for l in (transcript or "").splitlines() if l.strip()]
    if not any(l.startswith(("you: ", "heard: ")) for l in lines):
        return False
    mine = [l[len("you: "):].strip() for l in lines if l.startswith("you: ")]
    return all(_FILLER.match(m) or not any(ch.isalnum() for ch in m) for m in mine)


# Runs the recall search beside the Request reader (see _auto_press).
_SPINE_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="recall-spine")


def _already_so(card, asked: str, rev: Revision) -> bool:
    """The reviser handed the card back unchanged, and every number the
    person said is already on it: nothing was left to apply."""
    if "unchanged" not in (rev.reason or ""):
        return False
    shown = json.dumps(getattr(card, "content", None) or {}, ensure_ascii=False, default=str) + " " + str(getattr(card, "text", "") or "")
    # "change the subject to bandwidth slides request" to a draft whose subject
    # already is that (2026-09-29 regression): the value asked for is there.
    if m := re.search(r"\b(?:to|as|into)\s+[\"'“]?(.{3,80}?)[\"'”]?[.!]?\s*$", asked or "", re.IGNORECASE):
        if " ".join(m.group(1).lower().split()) in " ".join(shown.lower().split()):
            return True
    numbers = re.findall(r"\d+(?:[.,]\d+)?", asked or "")
    if not numbers:
        return False
    return all(has_number(n, shown) for n in numbers)


def _you_said(text: str, was: str) -> str:
    """The source line of a revised card: what the person said, then where
    the card came from before. Never names a kind. A second revision keeps
    the original source, not the previous "you said"."""
    if was.startswith("you said: ") and " · was: " in was:
        was = was.split(" · was: ", 1)[1]
    return f"you said: {text}" + (f" · was: {was}" if was else "")


def _screen_wants(app_name: str, line: str) -> str:
    """What a key-only press asks for, from the line on the participant's
    screen (2026-10-19): "email" when a task's instruction names an email,
    "note" when it names the plan, "recall" otherwise -- a colleague's
    question in the chat. Pure."""
    if (app_name or "").strip().lower() == "task":
        low = (line or "").lower()
        if re.search(r"\be-?mail|\bmail\b", low):
            return "email"
        if re.search(r"\bplan\b|\bnote\b", low):
            return "note"
    return "recall"


def create_app(
    memory: Optional[Any] = None,
    raw: Optional[Any] = None,
    llm: Optional[LLMTiers] = None,
    live_source: Optional[LiveTranscriptSource] = None,
    press_window: Optional[PressWindow] = None,
    layout_composer: Optional[LayoutComposer] = None,
    registry: Optional[SkillRegistry] = None,
    executor: Optional[Any] = None,
    window_chars: Optional[int] = None,
    similarity_floor: Optional[float] = None,
    card_reviser: Optional[CardReviser] = None,
    study_log: Optional[StudyLog] = None,
    proactive: Optional[bool] = None,
    wizard: Optional[Wizard] = None,
    press_prepares: Optional[bool] = None,
    now: Optional[Callable[[], datetime]] = None,
    lifecycle_guards: Optional[Guards] = None,
) -> FastAPI:
    """Every collaborator is injectable, so tests never need a real
    network or a real model -- the repo rule, same as everywhere else.
    """
    similarity_floor = (
        similarity_floor
        if similarity_floor is not None
        else _env_float("ASSISTANT_SIMILARITY_FLOOR", 0.15)
    )
    # The floor is applied server-side by `/search?floor=` on the store's
    # real score (architecture.md section 6); NoveltyGate re-checks the
    # same number on what comes back, which is a no-op when the server
    # honoured it and a safety net when talking to an older memory-api.
    # A claim store answers /search in milliseconds; the wiki spends a model
    # call reading its index first (10-30 s with gpt-5-nano), so the HTTP
    # timeout is a deployment setting, not a constant.
    # Read once: the press window asks it too, and it is a deployment
    # switch, not something either caller owns.
    raw_enabled = os.environ.get("ASSISTANT_RAW_ENABLED", "on").strip().lower() not in {"off", "0", "false", "no"}
    if memory is None:
        # The hybrid memory (pipeline/hybrid_memory.py): the wiki for what
        # was written, screenpipe's own database for what was just seen
        # and said. ASSISTANT_RAW_ENABLED=off leaves the wiki alone.
        wiki = MemoryClient(
            similarity_floor=similarity_floor,
            timeout=_env_float("ASSISTANT_MEMORY_TIMEOUT_SECONDS", 10.0),
        )
        if raw is None and raw_enabled:
            raw = RawMemoryClient(turns=TurnsClient(timeout=_env_float("ASSISTANT_SITUATION_TIMEOUT_SECONDS", 5.0)))
        memory = HybridMemory(wiki, raw if raw_enabled else None)
    llm = llm or LLMTiers()
    live_source = live_source or LiveTranscriptSource(
        timeout=_env_float("ASSISTANT_SITUATION_TIMEOUT_SECONDS", 5.0)
    )
    # The press window: what is said after the press, from memory-api's
    # GET /turns, closed at a pause, at a speech cap, or at a wall-clock
    # deadline -- then the situation before the press (pipeline/press_window.py).
    nudge_client = RetranscribeNudge() if raw_enabled else None
    press_window = press_window or PressWindow(
        TurnsClient(timeout=_env_float("ASSISTANT_SITUATION_TIMEOUT_SECONDS", 5.0)),
        fallback=live_source.current,
        pause_seconds=_env_float("ASSISTANT_PRESS_PAUSE_SECONDS", 2.5),
        max_seconds=_env_float("ASSISTANT_PRESS_MAX_SECONDS", 8.0),
        deadline_seconds=_env_float("ASSISTANT_PRESS_DEADLINE_SECONDS", 25.0),
        poll_seconds=_env_float("ASSISTANT_PRESS_POLL_SECONDS", 1.0),
        # How far back "what was just said" reaches, and how long to let
        # the capture chain deliver a tail before answering on it.
        lookback_seconds=_env_float("ASSISTANT_PRESS_LOOKBACK_SECONDS", 60.0),
        settle_seconds=_env_float("ASSISTANT_PRESS_SETTLE_SECONDS", 4.0),
        correction_deadline_seconds=_env_float("ASSISTANT_CORRECTION_DEADLINE_SECONDS", 20.0),
        # Capture runs in batch mode, so the last ten minutes are on disk
        # but untranscribed until the sweep reaches them. While the window
        # is still empty the press pays for its own slice of that
        # (pipeline/retranscribe_nudge.py). Off when the raw store is off:
        # there is no screenpipe to ask (2026-09-22).
        nudge=nudge_client.cover_press if nudge_client else None,
        nudge_prefill_seconds=_env_float("ASSISTANT_PRESS_NUDGE_PREFILL_SECONDS", 10.0),
        nudge_lag_seconds=_env_float("ASSISTANT_NUDGE_LAG_SECONDS", 3.0),
        # The window waits for the chunks behind the press to be transcribed,
        # not for a clock, and says which phase it is in (2026-09-27).
        # Exact mode: chunk statuses and the transcript itself come straight
        # from screenpipe; nothing is guessed and nothing is a window.
        chunks=nudge_client.chunks if nudge_client else None,
        transcript=nudge_client.transcript if nudge_client else None,
        flush=nudge_client.flush if nudge_client else None,
        chunk_seconds=_env_float("ASSISTANT_CHUNK_SECONDS", 10.0),
        transcribe_wait_seconds=_env_float("ASSISTANT_TRANSCRIBE_WAIT_SECONDS", 45.0),
        on_phase=lambda phase: setattr(app.state, "press_phase", phase),
    )
    registry = registry or default_registry()
    # Skills from outside the package (assistant/extension_api.py): each module
    # named in ASSISTANT_EXTENSIONS registers into this registry. One that
    # fails is left out and reported (GET /extensions); one that does not
    # exist stops the start.
    extensions = ExtensionAPI(registry)
    load_extensions(os.environ.get("ASSISTANT_EXTENSIONS", ""), extensions, contain=True)
    window_chars = window_chars or _env_int("ASSISTANT_RECALL_WINDOW_CHARS", 1200)
    # The LLM -> JSON arm: off unless a press asks for it or the deployment
    # default says json (pipeline/card_layout.py).
    default_render: Render = "json" if os.environ.get("ASSISTANT_CARD_RENDER", "fixed").lower() == "json" else "fixed"
    layout_composer = layout_composer or LayoutComposer(llm)
    # Regenerate with words about the card (pipeline/card_reviser.py).
    card_reviser = card_reviser or CardReviser(llm, registry=registry)
    # What the person asked for, read from the whole minute (2026-09-28).
    request_reader = RequestReader(llm, reasoning_effort=os.environ.get("ASSISTANT_READER_REASONING_EFFORT", "low").strip() or None,
                                   registry=registry)

    # Every stage knob below is read here, not defaulted in the stage: a
    # study run has to be able to vary card lifetime, top-k and the
    # suppression window per participant without a rebuild. The stage
    # keeps its own default for direct construction in tests.
    ranker = CandidateRanking(
        superseded_penalty=_env_float("ASSISTANT_SUPERSEDED_PENALTY", 0.5)
    )

    # One pause gate for one conversation, shared by both queues. Open by
    # default for anything the user asked for -- which in v1 is
    # everything, since both triggers are explicit.
    pause_gate = PauseGate(quiet_seconds=_env_float("ASSISTANT_PAUSE_QUIET_SECONDS", 4.0))
    # When an unasked card may be shown (pipeline/initiative.py): the study's
    # hold and the pause, on that gate, then the policies an extension
    # registered that ASSISTANT_INITIATIVE_POLICIES names, in its order. A
    # name nothing registered stops the start. `now` is the clock the queues
    # expire on and the policies read (a test hands one in).
    initiative = default_chain(pause_gate)
    extensions.select_policies(os.environ.get("ASSISTANT_INITIATIVE_POLICIES", ""), initiative)
    signals = initiative.signals
    # Architecture v2 (validation/SCENARIOS-v2.md): when unasked assistance may
    # start being prepared (pipeline/preparation.py, asked by the proactive
    # loop) and whether a shown proposal may be approved by a policy after a
    # veto window (pipeline/authorization.py). Neither has a built-in policy:
    # with none named, nothing below behaves differently from v1.
    preparation = PreparationChain(signals=signals)
    extensions.select("preparation", os.environ.get("ASSISTANT_PREPARATION_POLICIES", ""), preparation)
    authorization = AuthorizationChain(signals=signals)
    extensions.select("authorization", os.environ.get("ASSISTANT_AUTHORIZATION_POLICIES", ""), authorization)
    # advance_on_dismiss differs on purpose: a recall card shows one
    # claim, so "next" is a real answer; an action proposal is composed
    # from several at once, so dismissing it is rejection, which the
    # confirm gate already records. See pipeline/surface_queue.py.
    max_answers = _env_int("ASSISTANT_MAX_ANSWERS", 3)
    max_waiting = _env_int("ASSISTANT_MAX_WAITING", 8)
    # Study mode's interaction log (pipeline/study_log.py): off, and every
    # call a no-op, unless ASSISTANT_STUDY_LOG names a file.
    study = study_log or StudyLog.from_env()
    study.content_keys = study.content_keys | content_keys(registry)
    # Phase 1 of the study (pipeline/wizard.py): a person answers instead of
    # the model. Only when asked for; with it off nothing below changes.
    wizard_on = os.environ.get("ASSISTANT_STUDY_WIZARD", "").strip().lower() in ("1", "true", "yes", "on")
    if wizard is None and (wizard_on or study.enabled):
        # The control page in every study session (task markers, hold); the
        # wizard proper -- presses waiting for a push -- only with the switch.
        wizard = Wizard(token=os.environ.get("ASSISTANT_WIZARD_TOKEN", "").strip(),
                        wait_seconds=_env_float("ASSISTANT_WIZARD_WAIT_SECONDS", 90.0),
                        decks_dir=os.environ.get("ASSISTANT_STUDY_DECKS_DIR", "").strip() or None, log=study.event,
                        active=wizard_on,
                        auto=os.environ.get("ASSISTANT_WIZARD_AUTO", "1").strip().lower() not in ("0", "false", "no", "off"),
                        auto_delay_seconds=_env_float("ASSISTANT_WIZARD_AUTO_DELAY", 10.0),
                        condition=study.condition, deck=os.environ.get("ASSISTANT_WIZARD_DECK", "").strip())
        logger.info("study control page: on; wizard of oz: %s (decks: %s)", "on" if wizard_on else "off", wizard.decks_dir or "none")

    def _queue_event(record, intent, surfaceable=None) -> None:
        # The reason's label only: "revised: <the model's note>" carries what
        # was said (2026-10-05 live session), so everything after ":" is cut.
        study.event(f"card_{record.disposition}", card_id=record.surface_id, kind=record.kind, component=record.component or None,
                    user_initiated=bool(intent.user_initiated), rank=record.candidate_rank,
                    reason=record.reason.split(":", 1)[0].strip()[:40])
        if record.disposition == "live" and surfaceable is not None:
            # what the card says, each time it reaches the screen (2026-10-20):
            # the assistant's own output, the one content the log keeps
            study.card_shown(record.surface_id, card_text_of(surfaceable), kind=record.kind, component=record.component or None)

    on_record = _queue_event if study.enabled else None
    # One ledger for what became of every card, shown or not, of either path
    # (pipeline/lifecycle.py). It asks the memory for the versions of what a
    # card cites; its guards are all on unless a test hands others in.
    lifecycle = LifecycleLedger(versions=getattr(memory, "versions", None), guards=lifecycle_guards or Guards(), now=now)
    recall_queue = SurfaceQueue(
        ledger=lifecycle,
        on_record=on_record,
        pause_gate=pause_gate,
        policies=initiative,
        now=now,
        advance_on_dismiss=True,
        # A press that finds nothing must not be answered by the last
        # press's card (2026-09-22: a question about error types came
        # back with the previous scenario's answer about useAsyncData,
        # composed minutes earlier for a different intent). The action
        # queue has always done this; recall is the primary press and
        # wants it more. Only user-initiated offers clear -- a proactive
        # pass that composes nothing leaves a live card alone.
        clear_on_empty_offer=True,
        max_answers=max_answers,
        max_waiting=max_waiting,
    )
    action_queue = SurfaceQueue(
        ledger=lifecycle,
        on_record=on_record,
        pause_gate=pause_gate,
        policies=initiative,
        now=now,
        advance_on_dismiss=False,
        clear_on_empty_offer=True,
        max_answers=max_answers,
        max_waiting=max_waiting,
    )
    # One card on screen, recall or action (2026-10-19): the second
    # waits until the first is closed.
    share_slot(recall_queue, action_queue)

    recall_trigger = ButtonRecallTrigger()
    recall_query_builder = QueryBuilder(
        llm=llm, window_chars=window_chars, k=_env_int("ASSISTANT_RECALL_K", 5)
    )
    novelty_gate = NoveltyGate(
        llm=llm,
        similarity_floor=similarity_floor,
        suppress_seconds=_env_float("ASSISTANT_SUPPRESS_SECONDS", 600.0),
    )
    form_selector = FormSelector(
        ttl_seconds=_env_float("ASSISTANT_CARD_TTL_SECONDS", 90.0),
        llm=llm,
        context=getattr(memory, "overview", lambda: ""),
        refusal_retries=int(_env_float("ASSISTANT_ANSWER_RETRIES", 1)),
    )
    form_selector = extensions.decorated(form_selector)   # answer decorators an extension registered (extension_api.py)

    intent_filter = IntentFilter()
    skill_router = SkillRouter(registry, llm=llm)
    action_query_builder = ActionQueryBuilder(
        registry, llm=llm, window_chars=window_chars, k=_env_int("ASSISTANT_ACTION_K", 8),
        user_name=os.environ.get("ASSISTANT_USER_NAME", ""),
    )
    blank_reminder_gate = BlankReminderGate(
        llm=llm, max_claims=_env_int("ASSISTANT_GATE_MAX_CLAIMS", 5)
    )
    def _addresses_in_memory(words: str) -> list[str]:
        """Memory lines that carry an address for someone the words name
        (slot filling's lookup, 2026-09-29): one search on the pieces of the
        addresses said, keeping the hits whose address shares a name piece."""
        pieces = lookup_words(words)
        spoken = bool(pieces)
        if not pieces:
            # A name, not a spoken address (2026-10-13: a recipient said aloud
            # and misheard, "Hakkinawstuk"): memory is asked for the people
            # it holds addresses for, and slot filling picks the one that
            # sounds like the name (`address_like`), so every address found
            # is returned.
            pieces = [w.lower() for w in re.findall(r"[^\W\d_]{3,}", words)][:4]
            if not pieces:
                return []
        text = ("email address of " if spoken else "the people and their email addresses: ") + " ".join(pieces)
        hits = memory.search(MemoryQuery(text=text, keywords=pieces[:6] if spoken else ["email", *pieces[:5]], k=8 if spoken else 12))
        found: list[str] = []
        for hit in hits or []:
            text = str((hit or {}).get("text") or "")
            for address in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text):
                flat = re.sub(r"[^a-z0-9]", "", address.lower())
                if (not spoken or any(p[:4] in flat for p in pieces if len(p) >= 4)) and address not in found:
                    found.append(address)
        if found:
            logger.info("address lookup: memory holds %s for %s", ", ".join(found), ", ".join(pieces))
        return found

    slot_filling = SlotFilling(
        registry,
        llm=llm,
        gate=blank_reminder_gate,
        ttl_seconds=_env_float("ASSISTANT_PROPOSAL_TTL_SECONDS", 300.0),
        tz=user_timezone(),
        reasoning_effort=os.environ.get("ASSISTANT_SLOT_REASONING_EFFORT", "low").strip() or None,
        lookup=_addresses_in_memory,
        user_name=os.environ.get("ASSISTANT_USER_NAME", ""),
    )
    confirm_gate = ConfirmGate(registry, ledger=lifecycle)
    execution = Execution(registry, executor=executor)
    clock = now or (lambda: datetime.now(timezone.utc))

    def _authorize_shown(card: Surfaceable) -> None:
        """A proposal is in front of the person: the authorization policies
        say whether one of them approves it after a veto window
        (pipeline/authorization.py). Not asked when none is switched on."""
        if not authorization.names():
            return
        skill = getattr(card, "skill", "")
        authority = meta_of(registry.get(skill)).authority if skill in registry.names() else "user"
        decision = authorization.decide(AuthorizationContext(now=clock(), proposal=card, skill=skill, authority=authority,
                                                             signals=signals.view()))
        if decision.automatic and lifecycle.schedule(card, decision.policy, clock() + timedelta(seconds=decision.seconds)):
            logger.info("authorization: %s approves %s after %.0f s unless the person decides (%s)",
                        decision.policy, str(card.id)[:8], decision.seconds, decision.reason)

    lifecycle.on_open = _authorize_shown

    def _authorize_due() -> list[dict[str, Any]]:
        """The policy approvals whose veto window has ended, decided through
        the same gate and ledger as the person's (`POST /confirm`). Returns
        what each became. Called by the timer thread, by `GET /queue` and by
        tests; does nothing when no authorization policy is switched on."""
        done: list[dict[str, Any]] = []
        if not authorization.names():
            return done
        for proposal_id, candidate_id, revision, policy in lifecycle.due():
            try:
                decided = confirm_gate.confirm(proposal_id, True, None, candidate_id=candidate_id, revision=revision,
                                               execute=execution, by=policy)
            except Exception as exc:
                logger.exception("authorization: the policy-approved %s failed when it ran", proposal_id)
                done.append({"proposal_id": proposal_id, "outcome": "failed", "detail": str(exc), "policy": policy})
                continue
            outcome, proposal = decided.outcome, decided.proposal
            study.card("auto_approve", proposal, outcome=outcome.outcome, policy=policy)
            if proposal is not None and decided.changed:
                action_queue.dismiss(str(proposal.id), reason=outcome.outcome)
            done.append({**outcome.model_dump(mode="json"), "policy": policy})
        return done
    # "What did I do yesterday": a span of time, summarised (recall/span_summary.py).
    span_summary = SpanSummary(memory, llm, tz=slot_filling.tz,
                               ttl_seconds=_env_float("ASSISTANT_SUMMARY_TTL_SECONDS", 300.0))

    app = FastAPI(title="assistant")
    # The browser UI (services/ui) calls this API from another origin.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.environ.get("ASSISTANT_CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.novelty_gate = novelty_gate
    app.state.pause_gate = pause_gate
    app.state.initiative = initiative
    app.state.recall_queue = recall_queue
    app.state.action_queue = action_queue
    app.state.confirm_gate = confirm_gate
    app.state.lifecycle = lifecycle
    app.state.execution = execution
    app.state.preparation = preparation
    app.state.authorization = authorization
    app.state.authorize_due = _authorize_due
    app.state.registry = registry
    app.state.extensions = extensions
    app.state.memory = memory
    app.state.press_phase = None
    app.state.consumed_until = None
    app.state.request_reader = request_reader
    app.state.study_log = study
    app.state.proactive_loop = None
    app.state.wizard = wizard
    app.state.study_hold = False
    app.state.study_holds: set[str] = set()   # the sources holding now; held while any does
    app.state.study_hold_since = None
    app.state.nudge_client = nudge_client
    # The study's remote participant (pipeline/voice_map.py, 2026-10-14): their
    # voice is system audio outside the held spans (the call), the microphone
    # is the experimenter. The spans are recorded by the hold route.
    app.state.study_held_spans: list = []
    app.state.study_voice = os.environ.get("ASSISTANT_STUDY_VOICE", "").strip().lower() if study.enabled else ""
    # The press condition of Phase 2 (2026-10-19: the press is what
    # the protocol says, one key, nothing spoken). The cards are the
    # proactive condition's, made from the call read whole, but kept back:
    # each press brings up the one that fits what is on the participant's
    # screen. So the two conditions have the same capability and differ only
    # in who decides when a card appears (protocol section 2).
    app.state.press_prepares = press_prepares if press_prepares is not None else (
        study.condition == "press" and app.state.study_voice == "remote"
        and os.environ.get("ASSISTANT_STUDY_CONDITION", "").strip().lower() == "press")
    # The last line the runner put on the participant's screen (/study/seen):
    # the chat message, or a task's instruction.
    app.state.study_screen = None
    # The study's press rules (/press): one press at a time, and the card a
    # press showed in each task, to show again (2026-10-20).
    study_press_lock = threading.Lock()
    app.state.study_shown = {}
    # The call is being transcribed and read whole (from the end of the hold
    # to the end of the reading): a key-only press waits for its cards, up
    # to this long, before taking the screen's line as the request.
    app.state.study_reading_call = False
    # The experimenter's pause (/study/capture, 2026-10-20): what it stopped,
    # since when, and whether a study rule stopped the system audio for good
    # meanwhile (the proactive block after its call), which a resume respects.
    app.state.study_capture = {"paused": False, "since": None, "devices": []}
    app.state.study_capture_stopped_by_rule = False
    press_prepared_wait = _env_float("ASSISTANT_PRESS_PREPARED_WAIT_SECONDS", 120.0)
    if app.state.study_voice == "remote":
        voice_map = VoiceMap(lambda: list(app.state.study_held_spans))
        if nudge_client is not None:
            nudge_client.voice = voice_map
        raw_store = getattr(memory, "raw", None)
        if raw_store is not None and hasattr(raw_store, "voice"):
            raw_store.voice = voice_map
        if nudge_client is not None and os.environ.get("ASSISTANT_STUDY_MIC_GUARD", "on").strip().lower() not in {"off", "0", "false"}:
            # The microphone is the experimenter: never recorded. Screenpipe
            # starts the Mac's default input by itself (the AirPods, 2026-10-14)
            # even with the microphone switched off, so any running microphone
            # is stopped, and checked again every 30 s; a device stopped this
            # way is not restarted by screenpipe. Its rows are dropped anyway.
            def _mic_guard() -> None:
                while True:
                    for name in nudge_client.running_inputs():
                        if nudge_client.stop_device(name):
                            study.event("capture_stopped", device="microphone", ok=True)
                    time.sleep(30)

            threading.Thread(target=_mic_guard, name="study-mic-guard", daemon=True).start()

    @app.exception_handler(Exception)
    async def _failed(request: Request, exc: Exception) -> JSONResponse:
        # A request that failed is answered with what failed (a capability's
        # own code, an extension's): that one request, and the service goes on.
        logger.error("%s %s failed: %r", request.method, request.url.path, exc)
        return JSONResponse({"detail": f"{request.url.path} failed: {type(exc).__name__}: {exc}"}, status_code=500)

    if wizard is not None and wizard.active:
        # The assistant is reachable from the wizard's machine in phase 1
        # (ASSISTANT_HOST=0.0.0.0): anything not from this Mac must carry the
        # wizard's token, on every route, not only the wizard's own.
        @app.middleware("http")
        async def _wizard_guard(request: Request, call_next):
            host = (request.client.host if request.client else "") or ""
            local = host in ("127.0.0.1", "::1", "localhost", "testclient")
            token = request.headers.get("x-wizard-token") or request.query_params.get("token")
            if not local and not wizard.check(token) and request.url.path != "/health":
                return JSONResponse({"detail": "the wizard token is needed"}, status_code=403)
            return await call_next(request)

    @app.post("/recall", response_model=RecallResponse)
    def recall(request: RecallRequest) -> RecallResponse:
        situation = _situation_for(request.transcript, request.app_name, request.window_name)
        if situation is None:
            return RecallResponse(trace=_no_transcript())
        return _recall_from(situation)

    def _recall_search(situation: Situation):
        """The recall spine's query and memory search alone, run beside the
        Request reader (see _auto_press): (query, claims, memory stats), or
        None when the trigger fires on nothing."""
        intent = recall_trigger(situation)
        if intent is None:
            return None
        query = recall_query_builder(intent)
        claims = memory.search(query)
        return query, claims, dict(getattr(memory, "last_stats", {}) or {})

    class _Prefetched:
        """A query builder and a memory that hand back what was fetched ahead;
        the rest of the spine runs as it always does."""

        def __init__(self, fetched) -> None:
            self.query, self.claims, self.last_stats = fetched

        def build(self, intent):
            return self.query

        def search(self, query):
            return self.claims

    def _recall_spine(situation: Situation, fetched=None, trigger=None):
        ahead = _Prefetched(fetched) if fetched is not None else None
        return run(
            situation,
            trigger=trigger or recall_trigger,
            query_builder=ahead.build if ahead else recall_query_builder,
            memory=ahead if ahead else memory,
            ranker=ranker,
            gate=novelty_gate,
            composer=form_selector,
        )

    def _recall_from(situation: Situation, result=None) -> RecallResponse:
        signals.observe(situation)
        if result is None:
            result = _recall_spine(situation)

        live = (
            recall_queue.offer(result.intent, result.surfaceable, result.ranked, form_selector)
            if result.intent is not None
            else recall_queue.current()
        )

        # Only mark what actually reached the user -- see NoveltyGate. The
        # queue is why this is not the same as "what was composed": a card
        # held behind the pause gate has not been seen by anyone.
        _mark_surfaced(live)

        return RecallResponse(
            card=live.model_dump(mode="json") if live else None,
            trace=result.trace.model_dump(mode="json"),
            candidates=[candidate.model_dump(mode="json") for candidate in result.ranked],
            waiting=recall_queue.waiting_count(),
        )

    @app.post("/action", response_model=ActionResponse)
    def action(request: ActionRequest) -> ActionResponse:
        situation = _situation_for(request.transcript, request.app_name, request.window_name)
        if situation is None:
            return ActionResponse(trace=_no_transcript())
        return _action_from(request.request, situation)

    def _router_for(skill: str):
        """The skill the Request reader heard asked for (2026-09-29: the
        model decides on every press); the Skill router only when it named
        none."""
        if not skill or registry.get(skill) is None:
            return skill_router

        def chosen(intent: Optional[Intent]) -> Optional[Intent]:
            if intent is None:
                return None
            intent.payload["skill"] = skill
            logger.info("SkillRouter: %s, as the Request reader heard it", skill)
            return intent
        return chosen

    def _action_from(request_text: str, situation: Situation, skill: str = "", trigger=None,
                     keep: Optional[dict] = None) -> ActionResponse:
        signals.observe(situation)
        result = run(
            situation,
            # The action diagram's INTENT stage is three boxes where
            # recall's is one; ActionTrigger composes them into the
            # spine's single Trigger slot.
            trigger=trigger or ActionTrigger(RequestTrigger(request_text), intent_filter, _router_for(skill)),
            query_builder=action_query_builder,
            memory=memory,
            ranker=ranker,
            gate=blank_reminder_gate,
            composer=slot_filling,
        )

        # Nothing is executable until it is registered with the gate.
        if isinstance(result.surfaceable, ActionProposal):
            confirm_gate.register(result.surfaceable)
        if keep is not None:
            keep["composed"] = result.surfaceable   # the card made, whether shown now or queued

        live = (
            action_queue.offer(result.intent, result.surfaceable, result.ranked, slot_filling)
            if result.intent is not None
            else action_queue.current()
        )

        return ActionResponse(
            proposal=live.model_dump(mode="json") if live else None,
            trace=result.trace.model_dump(mode="json"),
            candidates=[candidate.model_dump(mode="json") for candidate in result.ranked],
            waiting=action_queue.waiting_count(),
        )

    def _press_action(request_text: str, situation: Situation, render: Optional[Render],
                      moment: dict[str, Any], skill: str = "") -> PressResponse:
        result = _action_from(request_text, situation, skill or str(moment.get("skill") or ""))
        layout, layout_trace = _layout_for(render, action_queue.current(), situation.recent_transcript)
        return PressResponse(
            card=result.proposal,
            trace={**result.trace, **moment, **layout_trace},
            candidates=result.candidates,
            answer=action_queue.live_rank(),
            max_answers=max_answers,
            waiting=result.waiting,
            queried=True,
            layout=layout,
        )

    def _press_recall(situation: Situation, render: Optional[Render],
                      moment: dict[str, Any], spine=None) -> PressResponse:
        result = _recall_from(situation, spine)
        layout, layout_trace = _layout_for(render, recall_queue.current(), situation.recent_transcript)
        return PressResponse(
            card=result.card,
            trace={**result.trace, **moment, **layout_trace},
            candidates=result.candidates,
            answer=recall_queue.live_rank(),
            max_answers=max_answers,
            waiting=result.waiting,
            queried=True,
            layout=layout,
        )

    def _person_lines(transcript: str) -> str:
        """Everything the person said in a minute, joined in order, without
        labels: their `you:` lines, or every line when the transcript does
        not say who spoke (a replay, a typed request)."""
        lines = [line.strip() for line in (transcript or "").splitlines() if line.strip()]
        mine = [l[len("you: "):].strip() for l in lines if l.startswith("you: ")]
        if mine:
            return " ".join(mine)
        out = []
        for line in lines:
            if line.startswith("heard: "):
                continue
            # press_window._line writes "speaker 2: text" or "Fatih: text"; the
            # length guard keeps a sentence that merely contains ": ".
            head, sep, tail = line.partition(": ")
            out.append(tail if sep and len(head) <= 40 else line)
        return " ".join(out)

    def _card_line(live) -> str:
        """The card on screen, in one line, for the Request reader on a Regenerate."""
        if getattr(live, "kind", "") == "action_proposal":
            c = live.content or {}
            # which fields say what the draft is, is the skill's own (`CapabilityMeta.line_fields`)
            shown = {k: c.get(k) for k in meta_of(registry.get(live.skill)).line_fields if c.get(k) not in (None, "", [])}
            return f"a draft {live.component} ({live.skill}): " + "; ".join(f"{k}: {as_text(v) if is_nested(v) else v}" for k, v in shown.items())
        return f"an answer: {str(getattr(live, 'text', '') or '')[:240]}"

    def _route(minute: str, situation: Situation, card: Optional[str] = None) -> tuple[str, Any, str, dict[str, Any]]:
        """What the person asked for, decided from the WHOLE minute
        (2026-09-28: "decide with the last 1m"). The same for a first
        press (the minute before it) and for a Regenerate (what was said to the
        card). Returns (path, span or None, the request in the person's
        words, trace); path is "summary", "action", "recall", or "nothing"
        when nothing was asked.

        The Request reader reads every line, labelled by who said it. Until
        this date a keyword test judged ONE line -- the latest that looked
        like a request -- and a sentence split over two 10 s chunks was read
        on its second half ("the nord bank so create it": recall, nothing
        found). When the reader has no verdict (no reply, or a request it
        made up), the same keyword test runs on everything the person said
        in the minute, joined -- never on one line."""
        reading = request_reader(minute, card)
        if reading.kind == "change" and card is None:
            # Nothing is on screen to change: "update the project plan to
            # what was decided" is something to make (2026-10-12, the study's
            # T3), read as a change because of its verb. The router picks
            # the skill from the words.
            logger.info("route: 'change' with no card up, taken as 'do' for %r", reading.request[:80])
            reading = dataclasses.replace(reading, kind="do")
        if reading.kind is not None:
            return _path_of(reading, situation)
        return _route_by_words(_person_lines(minute), situation, reading)

    def _path_of(reading: Reading, situation: Situation) -> tuple[str, Any, str, dict[str, Any]]:
        trace = {"routed_by": f"read the minute: {reading.kind}", "request": reading.request, "reader_ms": reading.elapsed_ms,
                 "read": reading.kind}
        if reading.kind == "summary":
            span = summary_span(reading.request, situation.as_of, slot_filling.tz) or summary_span(
                f"summary of {reading.request}", situation.as_of, slot_filling.tz)
            logger.info("route: summary of %s for %r", span.label, reading.request[:80])
            return "summary", span, reading.request, {**trace, "routed_to": "recall", "summary_of": span.label}
        if reading.kind == "do":
            logger.info("route: action (%s) for %r", reading.skill or "skill unnamed", reading.request[:80])
            return "action", None, reading.request, {**trace, "routed_to": "action", "skill": reading.skill}
        if reading.kind == "nothing":
            logger.info("route: nothing asked in the minute")
            return "nothing", None, "", {**trace, "routed_to": "recall"}
        logger.info("route: recall (%s) for %r", reading.kind, reading.request[:80])
        return "recall", None, reading.request, {**trace, "routed_to": "recall"}

    def _route_by_words(said: str, situation: Situation, reading: Reading) -> tuple[str, Any, str, dict[str, Any]]:
        """The fallback when the reader gave no verdict: the cue words, on
        everything the person said in the minute."""
        detector = SpokenRequestTrigger(said, cues=action_cues(registry))
        intent = intent_filter(detector(situation), spoken=True)
        cue = detector.cue()
        # Something to do wins: "email Marianella a recap of today" is an
        # email, not a summary for the person.
        span = summary_span(said, situation.as_of, slot_filling.tz) if intent is None else None
        trace = {"reader": reading.reason, "request": said}
        if span is not None:
            logger.info("route (words, reader: %s): summary of %s for %r", reading.reason, span.label, said[:80])
            return "summary", span, said, {**trace, "routed_to": "recall", "routed_by": f"a summary of {span.label} (words)", "summary_of": span.label}
        routed_by = (f"heard {cue!r} (words)" if intent is not None
                     else "a question about what was said (words)" if cue else "nothing named to do (words)")
        path = "action" if intent is not None else "recall"
        logger.info("route (words, reader: %s): %s (%s) for %r", reading.reason, path, routed_by, said[:80])
        return path, None, said, {**trace, "routed_to": path, "routed_by": routed_by}

    def _press_summary(span: Span, situation: Situation, render: Optional[Render],
                       moment: dict[str, Any]) -> PressResponse:
        """A span of time, summarised (recall/span_summary.py). The card goes
        on the recall queue like any answer; its layout -- the model's title
        and the points as bullets -- is made here, with no second call."""
        intent = Intent(kind="recall", situation=situation, reason=f"a summary of {span.label}",
                        user_initiated=True, payload={"span": span.label})
        made = span_summary(span, intent.id)
        trace = {**moment, "summary_of": span.label, "since": span.start.isoformat(), "until": span.end.isoformat(),
                 "episodes": made.episodes, "summary_ms": made.elapsed_ms}
        if made.card is None:
            return PressResponse(trace={**trace, "reason": made.reason, "stopped_at": "summary"},
                                 max_answers=max_answers, queried=True)
        arm = render or default_render
        layout = None
        if arm == "json":
            result = LayoutResult(layout=CardLayout(title=made.title[:80], blocks=[LayoutBlock(type="bullets", content=made.points)],
                                                    show_source=False), reason="", elapsed_ms=0.0)
            layout_composer._cache[str(made.card.id)] = result
            layout = result.layout.model_dump(mode="json")
        live = recall_queue.offer(intent, made.card, [], form_selector)
        return PressResponse(
            card=live.model_dump(mode="json") if live else None,
            trace={**trace, "reason": f"a summary of {span.label}", "render": arm},
            answer=recall_queue.live_rank(), max_answers=max_answers,
            waiting=recall_queue.waiting_count(), queried=True, layout=layout,
        )

    def _auto_press(request: PressRequest) -> PressResponse:
        """One key for both paths (2026-09-23).

        The press reaches back a minute and decides what it heard. Recall
        is the default and the action path has to be asked for, because
        the two mistakes are not symmetric: hearing a question as a
        request drafts an email nobody wanted, while hearing a request as
        a question merely shows a card. Two cheap boxes, no model:
        `SpokenRequestTrigger` asks whether anything was named to do, and
        `IntentFilter` takes back the questions that merely mention one.
        """
        # A card on screen makes this press a Next, whichever path put it
        # there -- classifying again would let a second press change paths
        # in the middle of an answer.
        for kind in ("action", "recall"):
            if (action_queue if kind == "action" else recall_queue).current() is not None:
                return _next_press(kind, request)

        if app.state.press_prepares and not (request.request or "").strip():
            return _press_prepared(request)

        typed = (request.request or "").strip()
        if typed and not request.transcript:
            # Typed words are the moment (2026-09-27): the window's "Said" box
            # sent "create a calendar invite to send it to kerem" and the press
            # still listened for 45 s, then answered "nothing said". The action
            # path has treated a typed request as the moment since 19-09; the
            # one key does the same, and does not wait at all when it has them.
            situation = ReplayTranscriptSource(typed, app_name=request.app_name, window_name=request.window_name).current()
            moment = {"transcript_source": "the request itself (typed)"}
        else:
            situation, moment = _moment_for(request)
        if situation is None:
            return PressResponse(trace={"stopped_at": "transcript", **moment}, max_answers=max_answers)

        # The recall spine starts while the Request reader reads (2026-09-29,
        # latency): most presses are questions, and the reader's 4-7 s were
        # spent before the search even began. Its result is used only when the
        # reading is a question -- nothing is offered or shown before -- and
        # thrown away otherwise (a few wasted calls on a draft press).
        speculative = _SPINE_POOL.submit(contextvars.copy_context().run, _recall_search, situation)
        path, what, said, routed = _route(situation.recent_transcript, situation)
        if path == "nothing":
            # No question in the minute (2026-09-29: a conversation "answered"
            # from whatever memory matched its noise). Said plainly instead.
            return PressResponse(trace={**moment, **routed, "stopped_at": "request", "reason": "nothing asked in the minute"},
                                 max_answers=max_answers)
        if path == "summary":
            return _press_summary(what, situation, request.render, {**moment, **routed})
        if path == "action":
            return _press_action(said, situation, request.render, {**moment, **routed})
        try:
            fetched = speculative.result()
        except Exception:  # a failed search ahead is done again, in the open
            logger.warning("press: the search ahead failed -- searching again", exc_info=True)
            fetched = None
        spine = _recall_spine(situation, fetched) if fetched is not None else None
        return _press_recall(situation, request.render, {**moment, **routed, "searched_ahead": fetched is not None}, spine=spine)

    def _press_prepared(request: PressRequest) -> PressResponse:
        """The press condition's key (2026-10-19): bring up the card made
        from the call that fits the participant's screen -- an email for an
        instruction about an email, a plan note for one about the plan, the
        answer for a question -- with nothing spoken and no model call. When
        none was made, the line on the screen is the request, as if typed."""
        app_name, line = app.state.study_screen or ("", "")
        wants = _screen_wants(app_name, line)

        def take():
            if wants == "recall":
                return recall_queue.release(lambda c: True)
            if wants == "email":
                return action_queue.release(lambda c: getattr(c, "component", "") == "EmailDraft")
            return action_queue.release(lambda c: getattr(c, "component", "") not in ("", "EmailDraft"))

        def preparing() -> bool:
            loop = app.state.proactive_loop
            return bool(app.state.study_reading_call or (loop is not None and (loop.working or loop.has_posted)))

        # The card may still be in the making (e2e46: the plan note came one
        # second after the press): wait for the reading under way, showing
        # "thinking", while the loop goes on reading.
        card, waited = take(), time.monotonic()
        if card is None and preparing():
            app.state.press_phase, app.state.press_waits_for_reading = "thinking", True
            try:
                while card is None and preparing() and time.monotonic() - waited < press_prepared_wait:
                    time.sleep(0.5)
                    card = take()
                card = card or take()   # made in the last round
            finally:
                app.state.press_waits_for_reading = False
        trace = {"read": "prepared", "routed_to": "action" if wants != "recall" else "recall", "screen": app_name or None, "wants": wants,
                 "waited_s": round(time.monotonic() - waited, 1)}
        if card is not None:
            _mark_surfaced(lifecycle.present(card))
            queue = recall_queue if wants == "recall" else action_queue
            layout = _shown_layout(card) if request.render == "json" else None
            return PressResponse(card=card.model_dump(mode="json"), trace=trace, answer=queue.live_rank(),
                                 max_answers=max_answers, waiting=queue.waiting_count(), queried=False, layout=layout)
        if line.strip():
            # nothing made for it: the screen's line is the request
            text = line.split(":", 1)[1].strip() if app_name.strip().lower() == "chat" and ":" in line else line.strip()
            response = _auto_press(request.model_copy(update={"request": text, "transcript": None}))
            response.trace = {**response.trace, "read": "screen line", "wants": wants}
            return response
        return PressResponse(trace={**trace, "stopped_at": "screen", "reason": "nothing on the screen to help with"}, max_answers=max_answers)

    def _shown_layout(card) -> Optional[dict[str, Any]]:
        """The layout the person sees for a card, when one was made."""
        hit = layout_composer._cache.get(str(card.id)) if card is not None else None
        return hit.layout.model_dump(mode="json") if hit and hit.layout else None

    def _keep_points(old, revised) -> bool:
        """A revised recall card keeps the shape it was shown in (2026-09-28):
        the old title, and the revised lines as bullets when it was points,
        as one text block otherwise -- made here, with no model call. A
        layout call re-shaped "make it shorter" back into a longer card."""
        shown = _shown_layout(old)
        text = str(getattr(revised, "text", "") or "")
        lines = [l.strip().lstrip("•-*· ").strip() for l in text.splitlines() if l.strip()]
        if not shown or not lines or getattr(revised, "kind", "") != "recall_card":
            return False
        was_points = any(b.get("type") == "bullets" for b in shown.get("blocks", []))
        block = LayoutBlock(type="bullets", content=lines[:10]) if was_points else LayoutBlock(type="text", content=[" ".join(lines)])
        layout_composer._cache[str(revised.id)] = LayoutResult(
            layout=CardLayout(title=str(shown.get("title") or "")[:80], blocks=[block], show_source=False),
            reason="", elapsed_ms=0.0)
        return True

    def _revise(kind: str, live, moment: str, said_text: str, spoken: str, about: Optional[bool] = None,
                claims: Optional[list[str]] = None) -> tuple[Optional[Surfaceable], Revision]:
        """The Card reviser, and the same-kind surfaceable built from what
        it wrote: a recall card keeps its form and claim ids, a proposal
        keeps its skill and is checked the way a fresh draft is.

        The model writes every field (2026-09-29: "we do not fill,
        llm fills it"). It is given the card as it stands, every word said to
        it, the minute it answered and the claims behind it; what it writes
        is checked against those (`SlotFilling.supervise`) and goes back to
        it until it agrees with them. Until this date code applied a time
        said ("make it 12 pm") and a spelled name itself, and the model only
        saw the result."""
        skill = registry.get(live.skill) if kind == "action" else None
        rev = card_reviser(live, moment, said_text, schema=skill.schema if skill is not None else None,
                           shown=_shown_layout(live), request=spoken, about=about, claims=claims)
        if kind == "action" and skill is not None and rev.related is None and about:
            # The reader heard a change to the draft and the reviser gave no
            # verdict: the draft is written again by slot filling's model from
            # the same material, instead of the card being left as it was.
            redone = slot_filling.rewrite(live.content, skill.schema, _revision_context(live, moment, spoken, claims))
            if redone is not None:
                rev = Revision(related=True, filled=redone, note="written again", reason=rev.reason, elapsed_ms=rev.elapsed_ms)
        if rev.related is not True:
            return None, rev
        if kind == "action":
            evidence = "\n".join([json.dumps(live.content, ensure_ascii=False), said_text, moment or "", spoken, *(claims or [])])
            local_now = datetime.now(timezone.utc).astimezone(slot_filling.tz)
            try:
                before = skill.schema.model_validate(live.content)
            except Exception:  # an old draft that no longer validates: checked without it
                before = None
            filled = slot_filling.supervise(
                rev.filled, skill.schema, _revision_context(live, moment, spoken, claims),
                request=spoken, said=_person_lines(said_text), evidence=evidence, now=local_now,
                before=before, spoken=spoken)
            grounded, _ = ground_addresses(filled, evidence, meta_of(skill))
            filled, placeholders = complete(grounded, slot_filling.tz, meta_of(skill))
            return ActionProposal(
                intent_id=live.intent_id, expires_at=Surfaceable.expiry(slot_filling.ttl_seconds),
                skill=live.skill, component=live.component, content=filled.model_dump(mode="json"),
                rationale=live.rationale, memory_uplift=live.memory_uplift,
                source_claim_ids=live.source_claim_ids, placeholders=placeholders,
                source_summary=_you_said(spoken, live.source_summary),
            ), rev
        return RecallCard(
            intent_id=live.intent_id, expires_at=Surfaceable.expiry(form_selector.ttl_seconds),
            form=live.form, text=rev.text, source_summary=_you_said(spoken, live.source_summary),
            source_claim_ids=live.source_claim_ids,
        ), rev

    def _revision_context(live, moment: str, spoken: str, claims: Optional[list[str]]) -> str:
        """What the model is given to write a draft again: the draft on
        screen, every word said to it, the minute it answered, memory."""
        remembered = "\n".join(f"- {c}" for c in (claims or [])) or "(nothing remembered bears on this draft)"
        local_now = datetime.now(timezone.utc).astimezone(slot_filling.tz)
        return (f"The draft on screen ({live.component}):\n{json.dumps(live.content, ensure_ascii=False)}"
                f"\n\nEvery word the person said to it, in order (the instruction -- apply all of it):\n{spoken}"
                f"\n\nRemembered claims (the only source of fact besides the words):\n{remembered}"
                f"\n\nConversation the draft answered:\n{moment or '(nothing)'}"
                f"\n\nNow: {local_now.isoformat(timespec='minutes')} ({local_now.strftime('%A')})")

    def _next_press(kind: str, request: PressRequest, said_text: Optional[str] = None) -> PressResponse:
        """Press again with a card up (2026-09-23).

        What was said in FRONT of the card is the question, if anything
        was: the user is reacting to what they were shown. Silence means
        the old meaning -- the next ranked candidate for the same moment,
        composed from claims already retrieved, costing nothing.

        Words about the card revise it (2026-09-27, the Card reviser: one
        T2 call, no query, no answer spent -- "remove 32 and write 48"
        makes the number 48). Other words are a new question. Neither
        counts against `max_answers`: that cap is there to stop a press
        grinding through three stale candidates.
        """
        queue = action_queue if kind == "action" else recall_queue
        live = queue.current()
        since = queue.live_since()
        app.state.press_phase = "listening"
        if said_text is not None:
            # Typed to the card (study mode's chat, 2026-10-05): the words are
            # given, so nothing is listened for.
            said = PressWindowResult(
                situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript=f"you: {said_text.strip()}"),
                stopped_by="correction", turns=1, speech_seconds=0.0, waited_ms=0.0, source="typed to the card")
        else:
            said = press_window.collect_correction(since) if since is not None else None
        app.state.press_phase = "thinking"
        if said is not None and said.situation is not None:
            # What was said to this card is answered by this press, never by the next.
            app.state.consumed_until = said.situation.as_of
        if said is not None and said.situation is not None and _only_filler(said.situation.recent_transcript):
            # "Yes.", "I don't know.", someone else talking: nothing was asked
            # of the card, so this Regenerate is a plain Regenerate -- the next answer
            # (2026-09-28).
            said = said.model_copy(update={"situation": None, "source": "only filler said to the card"})
        if said is not None and said.stopped_by in ("no audio", "stuck", "unreadable"):
            # The words could not be had (capture not recording, or
            # transcription not finishing): say so and leave the card as it
            # is -- never advance on a guess (2026-09-27).
            return PressResponse(
                card=live.model_dump(mode="json"),
                trace={"reason": said.source, "next_kind": "not answered", "press_window_ms": said.waited_ms,
                       "transcript_source": said.source},
                answer=queue.live_rank(), max_answers=max_answers, waiting=queue.waiting_count(), queried=False,
            )

        routed_again = None
        if said is not None and said.situation is not None:
            # Everything said to the card, read as one (2026-09-28).
            routed_again = _route(said.situation.recent_transcript, said.situation, card=_card_line(live))
            if routed_again[0] == "nothing":
                said = said.model_copy(update={"situation": None, "source": "nothing asked of the card"})
        if said is not None and said.situation is not None:
            path, what, text, routed = routed_again
            read = routed.get("read")
            if read is None and kind == "recall" and path == "action" and edits_the_card(text) and not skill_router._verbs_matching(text):
                # No verdict from the reader, and the words' cue says "do":
                # "add one more bullet and write 32" said to an answer is an
                # edit of it (2026-09-29 regression). With a verdict the model
                # decides (2026-09-29: the LLM's inference on every press).
                path, routed = "recall", {**routed, "routed_to": "recall"}
            # The minute the card answered stays as context and what was said
            # to the card comes last (2026-09-27: "take my speech also
            # with the latest 1m speech and then generate the new answer").
            merged = _merge_correction(queue.live_moment(), said.situation.recent_transcript)
            # The question began at the original press: the person's words
            # from then on are never evidence (2026-09-28).
            first_since = queue.live_moment_since()
            if first_since is not None:
                said = said.model_copy(update={"situation": said.situation.model_copy(update={"since": first_since})})
            # The words decide the path, not the card on screen (2026-09-28):
            # "create a calendar invite" said to a recall card is a calendar
            # draft; "what did I do yesterday" is a summary. Only words that
            # stay on the card's own path are offered to the reviser.
            merged_situation = said.situation.model_copy(update={"recent_transcript": merged})
            # A draft of another kind than the one on screen is a new draft
            # (2026-09-29: "also put the meeting in my calendar", said to an
            # email, was written INTO the email).
            own_words = _person_lines(said.situation.recent_transcript) or text
            # Another kind of draft than the one on screen: the reader names the
            # kind it heard asked for; the words' own verbs only when it gave
            # no verdict.
            if read is not None:
                other_skill = (kind == "action" and path == "action" and bool(routed.get("skill"))
                               and routed.get("skill") != live.skill)
            else:
                other_skill = (kind == "action" and path in ("action", "recall")
                               and len(verbs := skill_router._verbs_matching(own_words)) == 1 and verbs[0] != live.skill)
                if other_skill:
                    routed = {**routed, "skill": verbs[0]}
            if other_skill:
                path = "action"
            switch = path == "summary" or (path == "action" and kind == "recall") or other_skill
            if switch and kind == "recall" and path == "action" and getattr(live, "text", ""):
                # "add that to my calendar" said to an answer: "that" is the answer
                # (2026-09-29: the draft was built from unrelated memory instead).
                text = f"{text} -- that is: {live.text}"
            elif other_skill:
                # "also put the meeting in my calendar" said to an email: the
                # meeting is the one in the email (its time came from memory
                # instead, 2026-09-29 regression).
                # The whole draft goes with it, every field (2026-09-29:
                # "for every press we have to send the model we inferred already").
                text = f"{own_words} -- about the {live.component} on screen: {json.dumps(live.content, ensure_ascii=False)}"
            if switch:
                queue.skip(str(live.id))
                moment = {"transcript_source": f"{said.source}, on top of the minute the card answered",
                          "press_window_ms": said.waited_ms, "next_kind": "new request", "corrected": text, **routed}
                if path == "summary":
                    return _press_summary(what, merged_situation, request.render, moment)
                return _press_action(text, merged_situation, request.render, moment)
            # Revise before asking anew (2026-09-27): "remove 32 and write 48"
            # is about the card on screen, and the spine could only answer it
            # with the same page again.
            if read == "ask":
                # The reader heard a new question (2026-09-28 sessions: "no I
                # meant how many intensity levels" was written INTO the card by
                # the reviser). Asked on its own words; the old minute would
                # mix both subjects.
                queue.skip(str(live.id))
                return _press_recall(said.situation, request.render, {
                    "transcript_source": f"{said.source}, as a new question", "press_window_ms": said.waited_ms,
                    "next_kind": "correction", "corrected": text, "revision": "a new question (read)", **routed})
            # The reviser reads EVERY word the person said to the card, in
            # order, as the instruction -- never the reader's rewrite of it
            # (2026-09-29: "include everything I said in that
            # window"; the rewrite had dropped "K O R U K E N").
            verbatim = with_spellings(_person_lines(said.situation.recent_transcript) or text)
            claims = queue.live_claims() + [f"an address memory holds: {a}" for a in slot_filling.addresses_for(verbatim)] if kind == "action" else queue.live_claims()
            revised, rev = _revise(kind, live, queue.live_moment() or "", said.situation.recent_transcript, verbatim,
                                   about=True if read == "change" else None, claims=claims)
            if revised is None and read == "change":
                # A change to the card on screen that could not be applied: the
                # card stays. A fresh draft here was built from whatever memory
                # matched "change the time to 14.30" -- another meeting, another
                # project (2026-09-28 sessions).
                return PressResponse(
                    card=live.model_dump(mode="json"),
                    trace={"reason": f"the change could not be applied ({rev.reason})", "next_kind": "not applied",
                           "corrected": text, "press_window_ms": said.waited_ms, **routed},
                    answer=queue.live_rank(), max_answers=max_answers, waiting=queue.waiting_count(), queried=False,
                    layout=_shown_layout(live),
                ) if not _already_so(live, text, rev) else PressResponse(
                    card=live.model_dump(mode="json"),
                    trace={"reason": "the card already says what was asked", "next_kind": "already so",
                           "corrected": text, "press_window_ms": said.waited_ms},
                    answer=queue.live_rank(), max_answers=max_answers, waiting=queue.waiting_count(), queried=False,
                    layout=_shown_layout(live),
                )
            if revised is not None:
                # The layout first, the swap second (2026-09-27): the banner
                # polls the queue every second and once it has built a card
                # it keeps it -- a revised card that went live 1.5 s before
                # its layout existed was shown without its title.
                _keep_points(live, revised)
                layout, layout_trace = _layout_for(request.render, revised, merged)
                queue.revise(str(live.id), revised, moment=merged, reason=f"revised: {rev.note or text}")
                if kind == "action":
                    # Every path that puts a proposal on screen registers it.
                    confirm_gate.register(revised)
                else:
                    _mark_surfaced(revised)
                return PressResponse(
                    card=revised.model_dump(mode="json"),
                    trace={"reason": "the same card, with what you said applied", "next_kind": "revision",
                           "corrected": text, "note": rev.note, "revise_ms": rev.elapsed_ms,
                           "transcript_source": f"{said.source}, applied to the card",
                           "press_window_ms": said.waited_ms, **layout_trace},
                    answer=queue.live_rank(),
                    max_answers=max_answers,
                    waiting=queue.waiting_count(),
                    queried=False,
                    layout=layout,
                )
            if rev.related is not False and _already_so(live, text, rev):
                # What was asked is already on the card ("change the time to
                # 16.15" said to an invite at 16:15): the card stays. A fresh
                # draft on the merged minute threw the attendee away and wrote
                # the request into the notes (2026-09-28 replay of 21:25).
                return PressResponse(
                    card=live.model_dump(mode="json"),
                    trace={"reason": "the card already says what was asked", "next_kind": "already so",
                           "corrected": text, "press_window_ms": said.waited_ms},
                    answer=queue.live_rank(), max_answers=max_answers, waiting=queue.waiting_count(), queried=False,
                    layout=_shown_layout(live),
                )
            if kind == "recall" and rev.related is not False and edits_the_card(text):
                # An instruction about this card that could not be applied: the
                # card stays as it was. A fresh recall question would replace
                # it with an unrelated answer (2026-09-28 replay). A draft still
                # falls open to a new draft on the merged words, which carries
                # the change ("add Mirna as well").
                return PressResponse(
                    card=live.model_dump(mode="json"),
                    trace={"reason": f"the change could not be applied ({rev.reason})", "next_kind": "not applied",
                           "corrected": text, "press_window_ms": said.waited_ms},
                    answer=queue.live_rank(), max_answers=max_answers, waiting=queue.waiting_count(), queried=False,
                    layout=_shown_layout(live),
                )
            # Not about the card, or no verdict: a fresh question on top of the
            # minute the card answered. The request is what the reader made of
            # everything said to the card; retrieval and slot filling see both.
            # A question the reviser could not fit into the card is a new
            # question too (2026-09-28 live suite: it tried to add "what is the
            # bandwidth of speech" as a bullet, was refused, and the fallback
            # mixed the old minute back in).
            if rev.related is None and _QUESTION_START.match(text) and not edits_the_card(text):
                rev = rev.__class__(related=False, reason=rev.reason, elapsed_ms=rev.elapsed_ms)
            if rev.related is False:
                # The reviser says the words are not about this card: a new
                # question, asked on its own words. Merged with the old minute
                # the search drew both subjects and the answer mixed them
                # (2026-09-28 live suite: "what is the bandwidth of speech" on a
                # FACS card came back half FACS, half a refusal).
                merged = said.situation.recent_transcript
            said = said.model_copy(update={"situation": said.situation.model_copy(update={"recent_transcript": merged})})
            moment = {"transcript_source": f"{said.source}, on top of the minute the card answered" if rev.related is not False else f"{said.source}, as a new question", "press_window_ms": said.waited_ms,
                      "next_kind": "correction", "corrected": text,
                      "revision": "unrelated" if rev.related is False else f"no verdict: {rev.reason}"}
            queue.skip(str(live.id))
            if kind == "action":
                return _press_action(text, said.situation, request.render, moment)
            return _press_recall(said.situation, request.render, moment)

        # Nothing said to it: the next ranked candidate, exactly as before.
        nxt = queue.advance(str(live.id))
        if kind == "action" and isinstance(nxt, ActionProposal):
            confirm_gate.register(nxt)
        rank = queue.live_rank()
        reason = (
            f"{'proposal' if kind == 'action' else 'answer'} {rank} of {max_answers}, from the same press"
            if nxt is not None else queue.records[-1].reason
        )
        if kind == "recall":
            _mark_surfaced(nxt)
        layout, layout_trace = _layout_for(request.render, nxt, "")
        return PressResponse(
            card=nxt.model_dump(mode="json") if nxt else None,
            trace={"reason": reason, "next_kind": "next candidate", **layout_trace},
            answer=rank,
            max_answers=max_answers,
            waiting=queue.waiting_count(),
            queried=False,
            layout=layout,
        )

    @app.post("/press", response_model=PressResponse)
    def press(request: PressRequest) -> PressResponse:
        """09-10: one press -> one answer; press again -> the next answer
        for the same moment, three at most; then the press is spent and
        the one after starts a new query. An action proposal is composed
        from several claims at once, so on that path every press is a
        new request (see pipeline/surface_queue.py).
        """
        press_rules.set((request.rules or "").strip())
        started = time.monotonic()
        # The study's press rules (2026-10-20: some participants press
        # again and again). One press at a time; nothing while a card is on
        # screen (the key is not "Regenerate" in a session); nothing outside a
        # task; a second press in a task brings back the card it showed.
        # Every ignored press is logged, never answered.
        guarded = study.enabled and request.kind == "auto"
        if guarded and not study_press_lock.acquire(blocking=False):
            return _press_ignored("a press is already under way", started)
        try:
            task = None
            if guarded:
                if _live_any():
                    return _press_ignored("a card is on screen", started)
                task = wizard.task if wizard is not None else None
                if wizard is not None and not task:
                    return _press_ignored("no task is running", started)
                again = _shown_again(task, request.render)
                if again is not None:
                    _log_turn("press", again, started, again=True)
                    return again
            if wizard is not None and wizard.active and request.kind == "auto":
                response = _wizard_turn("again" if _live_any() else "press")
                _log_turn("press", response, started, wizard=True)
            else:
                response = _press(request)
                _log_turn("press", response, started)
            if guarded and task and response.card:
                live = recall_queue.current() or action_queue.current()
                if live is not None and str(live.id) == str(response.card.get("id")):
                    app.state.study_shown[task] = live
            return response
        finally:
            if guarded:
                study_press_lock.release()
            # Idle again, whatever happened (the phase is what the banner
            # shows while it waits, 2026-09-27).
            app.state.press_phase = None

    def _press_ignored(reason: str, started: float) -> PressResponse:
        """A press the study's rules set aside: logged, no card, and marked so
        the app shows no notice for it."""
        study.event("press_ignored", reason=reason)
        return PressResponse(trace={"stopped_at": "study rules", "reason": reason, "ignored": True}, max_answers=max_answers)

    def _shown_again(task: Optional[str], render: Optional[Render]) -> Optional[PressResponse]:
        """The card a press already showed in this task, on screen again (no
        model call, no wait): a participant who closed it by accident gets it
        back, and pressing again never makes a second one."""
        card = app.state.study_shown.get(task) if task else None
        if card is None:
            return None
        if card.expires_at <= datetime.now(timezone.utc) + timedelta(seconds=60):
            card = card.model_copy(update={"expires_at": Surfaceable.expiry(600.0)})
        # Prepared again, not brought back: the card that was closed is over
        # for good (lifecycle.py), this is a new candidate with its content.
        card = card.model_copy(update={"candidate_id": uuid4(), "revision": 1})
        is_action = isinstance(card, ActionProposal)
        if is_action:
            confirm_gate.register(card)
        intent = Intent(kind="action" if is_action else "recall", user_initiated=True,
                        situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript=""))
        queue = action_queue if is_action else recall_queue
        queue.offer(intent, card, [], lambda _intent, _candidates: None)
        if queue.current() is None or str(queue.current().id) != str(card.id):
            return None
        app.state.study_shown[task] = card
        return PressResponse(card=card.model_dump(mode="json"), trace={"read": "shown again", "task": task},
                             max_answers=max_answers, layout=_shown_layout(card) if render == "json" else None)

    def _log_turn(event: str, response: PressResponse, started: float, **extra: Any) -> None:
        """One press or chat turn in the study log: what came back and how
        long it took. Ids and labels only (pipeline/study_log.py)."""
        if not study.enabled:
            return
        trace = response.trace or {}
        study.card(event, response.card, latency_ms=round((time.monotonic() - started) * 1000),
                   next_kind=trace.get("next_kind"), routed_to=trace.get("routed_to"), read=trace.get("read"),
                   stopped_at=trace.get("stopped_at"), reason=trace.get("reason") if response.card is None else None,
                   queried=response.queried, answer=response.answer, **extra)

    @app.post("/chat", response_model=PressResponse)
    def chat(request: ChatRequest) -> PressResponse:
        """Ask: a typed request, the path where the person states the need
        (architecture v2, SCENARIOS-v2.md K4). Built as the chat tool of the
        study: a typed message instead of a press.

        The same code answers it. With nothing on screen the message is the
        moment, exactly as a typed press is (`_auto_press`: no listening);
        with a card up it is what was said to the card (`_next_press`), so
        "ask if Thursday works" revises the draft and a new question
        replaces it. Only the way in differs -- which is the one variable
        the study isolates (2026-10-02)."""
        text = (request.message or "").strip()
        if not text:
            return PressResponse(trace={"stopped_at": "request", "reason": "nothing typed"}, max_answers=max_answers)
        press_rules.set((request.rules or "").strip())
        started = time.monotonic()
        as_press = PressRequest(kind="auto", request=text, render=request.render)
        app.state.press_phase = "thinking"
        try:
            if wizard is not None and wizard.active:
                response = _wizard_turn("chat", text)
                _log_turn("chat_turn", response, started, message=text, wizard=True)
                return response
            response = None
            for kind in ("action", "recall"):
                if (action_queue if kind == "action" else recall_queue).current() is not None:
                    response = _next_press(kind, as_press, said_text=text)
                    break
            if response is None:
                response = _auto_press(as_press)
            _log_turn("chat_turn", response, started, message=text)
            return response
        finally:
            app.state.press_phase = None

    def _release_held():
        """The oldest card, of either path, that a policy holds and a key may
        bring up (pipeline/initiative.py `key_releasable`), shown as it was
        made: no model call, no memory search. None when there is none, or a
        card is on screen. Under the built-in policies there never is one."""
        held = [(hold, queue) for queue in (recall_queue, action_queue) for hold in queue.held(key_releasable=True)[:1]]
        if not held:
            return None
        (_, card_id, hold), queue = min(held, key=lambda h: h[0][0])
        card = queue.release(lambda c: str(c.id) == card_id)
        if card is None:
            return None
        _mark_surfaced(lifecycle.present(card))
        logger.info("initiative: the key brought up a card held by %s (%s)", hold.policy, card_id[:8])
        return card, "recall" if queue is recall_queue else "action", hold

    def _press(request: PressRequest) -> PressResponse:
        if not (request.request or "").strip() and request.transcript is None:
            # The bare key while a policy keeps back a card a key may bring
            # up: that card, instead of a new request.
            released = _release_held()
            if released is not None:
                card, path, hold = released
                queue = recall_queue if path == "recall" else action_queue
                return PressResponse(
                    card=card.model_dump(mode="json"),
                    trace={"read": "held", "routed_to": path, "policy": hold.policy, "reason": hold.reason},
                    answer=queue.live_rank(), max_answers=max_answers, waiting=queue.waiting_count(), queried=False,
                    layout=_shown_layout(card) if (request.render or default_render) == "json" else None,
                )
        if request.kind == "auto":
            return _auto_press(request)
        if request.kind == "action":
            # Press again for the next suggestion (16-09): no new request, or
            # the same one, while a proposal is live = the next proposal for
            # that moment, composed from the remaining candidates.
            live_proposal = action_queue.current()
            if live_proposal is not None and (not request.request or request.request.strip() == (live_proposal.rationale or "").strip()):
                nxt = action_queue.advance(str(live_proposal.id))
                if isinstance(nxt, ActionProposal):
                    confirm_gate.register(nxt)
                rank = action_queue.live_rank()
                reason = f"proposal {rank} of {max_answers}, from the same press" if nxt is not None else action_queue.records[-1].reason
                layout, layout_trace = _layout_for(request.render, nxt, "")
                return PressResponse(
                    card=nxt.model_dump(mode="json") if nxt else None,
                    trace={"reason": reason, **layout_trace},
                    answer=rank,
                    max_answers=max_answers,
                    waiting=action_queue.waiting_count(),
                    queried=False,
                    layout=layout,
                )
            if not request.request:
                return PressResponse(
                    trace={"stopped_at": "trigger", "reason": "an action press needs a request"},
                    max_answers=max_answers,
                )
            situation, moment = _moment_for(request)
            if situation is None:
                # Nothing was said after the press, but the request is the
                # user's own words: it is the moment (19-09: a typed request
                # with the microphone off waited 45 s and then answered nothing).
                situation = ReplayTranscriptSource(
                    request.request, app_name=request.app_name, window_name=request.window_name
                ).current()
                why = moment.pop("reason", "nothing said")
                moment = {**moment, "transcript_source": f"the request itself ({why})"}
            result = _action_from(request.request, situation)
            layout, layout_trace = _layout_for(request.render, action_queue.current(), situation.recent_transcript)
            return PressResponse(
                card=result.proposal,
                trace={**result.trace, **moment, **layout_trace},
                candidates=result.candidates,
                answer=action_queue.live_rank(),
                max_answers=max_answers,
                waiting=result.waiting,
                queried=True,
                layout=layout,
            )

        live = recall_queue.current()
        # A press with a different context is a new moment, not "next": the
        # live card's press ends and memory is queried again. A press with
        # the same context, or a live one (no transcript), is "next".
        if live is not None and request.transcript is not None:
            moment = (recall_queue.live_moment() or "").strip()
            if request.transcript.strip() != moment:
                recall_queue.skip(str(live.id))
                live = None
        if live is not None:
            nxt = recall_queue.advance(str(live.id))
            _mark_surfaced(nxt)
            rank = recall_queue.live_rank()
            reason = (
                f"answer {rank} of {max_answers}, from the same press"
                if nxt is not None
                else recall_queue.records[-1].reason
            )
            layout, layout_trace = _layout_for(request.render, nxt, live.text if hasattr(live, "text") else "")
            return PressResponse(
                card=nxt.model_dump(mode="json") if nxt else None,
                trace={"reason": reason, **layout_trace},
                answer=rank,
                max_answers=max_answers,
                waiting=recall_queue.waiting_count(),
                queried=False,
                layout=layout,
            )

        situation, moment = _moment_for(request)
        if situation is None:
            return PressResponse(trace={"stopped_at": "transcript", **moment}, max_answers=max_answers)
        result = _recall_from(situation)
        layout, layout_trace = _layout_for(request.render, recall_queue.current(), situation.recent_transcript)
        return PressResponse(
            card=result.card,
            trace={**result.trace, **moment, **layout_trace},
            candidates=result.candidates,
            answer=recall_queue.live_rank(),
            max_answers=max_answers,
            waiting=result.waiting,
            queried=True,
            layout=layout,
        )

    def _layout_for(render: Optional[Render], surfaceable, transcript: str) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
        """The json arm's one extra call, for the card that is actually
        live -- never for a candidate nobody sees."""
        arm = render or default_render
        if arm != "json" or surfaceable is None:
            return None, {"render": arm}
        if getattr(surfaceable, "kind", "") == "action_proposal":
            # A draft is drawn from its own fields (card.js HEAD / summaryFields):
            # the layout call cost ~2 s a press and its dump of the fields
            # ("all_day: False") was what the window showed (2026-09-28 dry run).
            return None, {"render": arm, "layout_reason": "a draft shows its own fields"}
        made = layout_composer(surfaceable, transcript)
        trace: dict[str, Any] = {"render": arm, "layout_ms": made.elapsed_ms}
        if made.layout is None:
            trace["layout_reason"] = made.reason
        elif made.cached:
            trace["layout_reason"] = "reused for this card"
        return (made.layout.model_dump(mode="json") if made.layout else None), trace

    def _moment_for(request: PressRequest) -> tuple[Optional[Situation], dict[str, Any]]:
        """The moment a press is about, and how it was obtained -- the
        trace carries it so a card from a replayed transcript and one
        from live speech are never mistaken for each other."""
        if request.transcript is not None:
            situation = ReplayTranscriptSource(
                request.transcript, app_name=request.app_name, window_name=request.window_name
            ).current()
            return situation, {"transcript_source": "replayed transcript", "press_window_ms": 0.0}
        app.state.press_phase = "listening"
        consumed = getattr(app.state, "consumed_until", None)
        collected = (press_window.collect(not_before=consumed) if consumed is not None
                     and "not_before" in press_window.collect.__code__.co_varnames else press_window.collect())
        app.state.press_phase = "thinking"
        if collected.situation is not None:
            app.state.consumed_until = collected.situation.as_of
        moment = {
            "transcript_source": collected.source,
            "press_window_ms": collected.waited_ms,
            "press_stopped_by": collected.stopped_by,
        }
        if collected.situation is None:
            moment["reason"] = collected.source
        return collected.situation, moment

    # -- study mode: ratings, the hold, the wizard ---------------------------------

    @app.post("/rate")
    def rate(request: RateRequest) -> dict[str, Any]:
        """The three ratings of one card, logged (study mode); a no-op with
        the log off. The app's cards ask for them before Close or Confirm."""
        row = study.event("rating", card_id=request.card_id, needed=request.needed, correct=request.correct,
                          could_without=request.could_without)
        return {"logged": row is not None}

    @app.post("/study/hold")
    def study_hold(request: HoldRequest) -> dict[str, Any]:
        """Hold unasked cards back (the scripted call is playing) or let
        them through again (pipeline/proactive_loop.py `hold`).

        The span of a hold is the call the participant just heard, and the
        work block asks about it at once; capture transcribes in batch, so
        most of it is still untranscribed when the hold ends (2026-10-12: the
        first dry run found the outage figure missing from the store two
        minutes after the call). When a hold ends, the whole span is sent to
        screenpipe for transcription in the background, a minute's work for a
        six-minute call.

        A hold has sources, and stands while any of them holds (2026-10-13:
        a full-screen QuickTime reports Finder as the front app to every
        API -- System Events, NSWorkspace, Launch Services -- so the app's
        quiet rule released the runner's hold three seconds into the call).
        The app's quiet rule holds as "quiet", the runner as "call" while
        the clip plays; each releases only its own."""
        holds: set[str] = app.state.study_holds
        was = bool(holds)
        source = (request.source or "quiet").strip() or "quiet"
        if request.hold:
            holds.add(source)
        else:
            holds.discard(source)
        held = bool(holds)
        app.state.study_hold = held
        signals.set("study_hold", held)
        now = datetime.now(timezone.utc)
        if held and not was:
            app.state.study_hold_since = now
            app.state.study_held_spans.append((now, None))
        if was and not held and app.state.study_held_spans and app.state.study_held_spans[-1][1] is None:
            app.state.study_held_spans[-1] = (app.state.study_held_spans[-1][0], now)
        # Cards made while held wait unseen in the queue and come out in order
        # when the call ends (pipeline/pause_gate.py `held`, 2026-10-14).
        # the press condition keeps its cards back for good: only a press shows one
        pause_gate.hold(held or app.state.press_prepares)
        loop = app.state.proactive_loop
        if loop is not None:
            loop.hold(held)
        covered = None
        capture = app.state.nudge_client   # on app.state so a test can hand in a fake
        reads_call = loop is not None and getattr(loop, "digest_calls", False)
        if was and not held and reads_call:
            # The call is read whole once it is transcribed (below); the last
            # minute must not be judged on its own in between.
            loop.finished = True
            app.state.study_reading_call = capture is not None
        if was and not held and capture is not None:
            since = getattr(app.state, "study_hold_since", None) or (now - timedelta(minutes=10))
            start = since - timedelta(seconds=30)
            study.event("hold_cover", seconds=round((now - start).total_seconds()))

            def _cover_span() -> None:
                try:
                    capture.flush()
                    # a minute of whisper per six minutes of call: wait up to ten
                    done = capture.cover_press(start, now, timeout_seconds=600.0)
                    logger.info("study: the held span (%.0f s) transcribed: %d chunk(s)", (now - start).total_seconds(), done)
                except Exception:  # a failed cover must not break the release
                    logger.warning("study: covering the held span failed", exc_info=True)
                # How much of the call the memory actually holds, for the
                # runner's check (2026-10-19, e2e39: screenpipe lost the first
                # half of a call -- "failed to persist audio before deferral" --
                # and 15 lines of 33 reached the assistant; the chunk count
                # above says nothing about that).
                try:
                    lines = sum(1 for t in capture.transcript(start, now) if str(t.get("text") or "").strip())
                except Exception:
                    lines = -1
                study.event("cover_lines", lines=lines, seconds=round((now - start).total_seconds()))
                logger.info("study: the held span holds %d line(s) of speech", lines)
                if app.state.study_voice == "remote" and study.condition == "proactive":
                    # The proactive block captures nothing after the call
                    # (2026-10-14): its cards come from the call itself.
                    stopped = capture.stop_device(SYSTEM_AUDIO_DEVICE) if hasattr(capture, "stop_device") else False
                    app.state.study_capture_stopped_by_rule = True
                    lp = app.state.proactive_loop
                    if lp is not None:
                        lp.finished = True
                    study.event("capture_stopped", device="system audio", ok=bool(stopped))
                lp = app.state.proactive_loop
                if lp is not None and getattr(lp, "digest_calls", False):
                    # the call, transcribed, read whole once (2026-10-15)
                    try:
                        verdict = lp.digest(start, now)
                        logger.info("study: the call read whole: %s", verdict)
                    except Exception:
                        logger.warning("study: reading the call failed", exc_info=True)
                app.state.study_reading_call = False

            threading.Thread(target=_cover_span, name="study-hold-cover", daemon=True).start()
            covered = round((now - start).total_seconds())
        return {"hold": held, "sources": sorted(holds), "deferred": loop.deferred if loop is not None else 0, "covering_seconds": covered}

    def _devices_settle(capture, names: list[str], running: bool, within: float = 5.0) -> bool:
        """Wait until screenpipe reports every one of `names` running (or none
        of them), up to `within` seconds; True when it did."""
        until = time.monotonic() + within
        while True:
            now_running = capture.running_devices()
            if now_running is not None and all((n in now_running) is running for n in names):
                return True
            if time.monotonic() >= until:
                return False
            time.sleep(0.1)

    @app.post("/study/capture")
    def study_capture(request: CaptureRequest) -> dict[str, Any]:
        """The experimenter's pause button (2026-10-20): the participant
        is on a Zoom call and may ask something, which must not reach the
        capture. Off stops every device screenpipe is recording, at once;
        on starts them again. The services stay up: screenpipe pauses a
        device (it cuts the chunk open at the click and keeps what came
        before it), and the route waits until screenpipe reports the
        devices stopped, or running again, before it answers. Study mode
        only. A resume leaves off what a study rule stopped meanwhile (the
        proactive block captures nothing after its call)."""
        if not study.enabled:
            raise HTTPException(status_code=409, detail="the capture pause exists only in a study session")
        capture = app.state.nudge_client
        state = app.state.study_capture
        started = time.monotonic()
        if capture is None or not hasattr(capture, "running_devices"):
            return {**state, "confirmed": False, "ms": 0, "note": "no capture in this session"}
        if not request.on:
            if state["paused"]:
                return {**state, "confirmed": True, "ms": 0, "note": "already paused"}
            running = capture.running_devices()
            if running is None:
                raise HTTPException(status_code=503, detail="screenpipe did not answer: the capture is NOT paused")
            stopped = [d for d in running if capture.stop_device(d)]
            confirmed = _devices_settle(capture, running, running=False)
            app.state.study_capture = state = {"paused": True, "since": datetime.now(timezone.utc).isoformat(timespec="seconds"), "devices": running}
            ms = round((time.monotonic() - started) * 1000)
            study.event("capture_paused", devices=running, stopped=len(stopped), confirmed=confirmed, ms=ms)
            note = "" if running else "nothing was being captured"
            return {**state, "confirmed": confirmed, "ms": ms, "note": note}
        if not state["paused"]:
            return {**state, "confirmed": True, "ms": 0, "note": "not paused"}
        back = [d for d in state["devices"] if not (d == SYSTEM_AUDIO_DEVICE and app.state.study_capture_stopped_by_rule)]
        started_ok = [d for d in back if capture.start_device(d)]
        confirmed = _devices_settle(capture, back, running=True) if back else True
        ms = round((time.monotonic() - started) * 1000)
        left_off = [d for d in state["devices"] if d not in back]
        app.state.study_capture = state = {"paused": False, "since": None, "devices": []}
        study.event("capture_resumed", devices=back, started=len(started_ok), confirmed=confirmed, ms=ms, left_off=left_off)
        note = "system audio stays off: the proactive block captures nothing after its call" if left_off else ""
        return {**state, "devices": back, "confirmed": confirmed, "ms": ms, "note": note}

    def _capture_view() -> dict[str, Any]:
        """The pause as the experimenter's page shows it. While paused, a device
        screenpipe brought back by itself (a restart) is stopped again."""
        state = app.state.study_capture
        capture = app.state.nudge_client
        if state["paused"] and state["devices"] and capture is not None and hasattr(capture, "running_devices"):
            running = capture.running_devices() or []
            again = [d for d in state["devices"] if d in running]
            for d in again:
                capture.stop_device(d)
            if again:
                study.event("capture_paused_again", devices=again)
        return dict(state)

    @app.post("/study/seen")
    def study_seen(request: SeenRequest) -> dict[str, Any]:
        """A line the study runner put on the participant's screen -- the team
        chat's message when a task starts (2026-10-15). A study session
        captures no screen (only the call matters), so the runner is the
        screen for its own page; the proactive loop reads the line once, even
        after the call. Outside the proactive condition nothing reads it."""
        app.state.study_screen = (request.app or "", request.text or "")
        loop = app.state.proactive_loop
        # A task's instruction is the runner's own page, for the press to
        # match; the reading never takes it as something said or asked.
        if loop is None or (request.app or "").strip().lower() == "task":
            study.event("seen_posted", app=(request.app or "")[:40], read=False)
            return {"read": False}
        loop.post_seen(request.app, request.text)
        study.event("seen_posted", app=(request.app or "")[:40])   # the text is content: never logged
        return {"read": True}

    @app.get("/study/transcript")
    def study_transcript() -> dict[str, Any]:
        """The last held span (the call) as the whole-call reading saw it,
        line by line, for the experimenter and for replaying a call to the
        reading without playing it again (2026-10-15). Empty outside the
        proactive condition or before a call."""
        loop = app.state.proactive_loop
        spans = app.state.study_held_spans
        if loop is None or not spans:
            return {"lines": "", "start": None, "end": None}
        start, end = spans[-1]
        end = end or datetime.now(timezone.utc)
        return {"lines": loop.call_transcript(start - timedelta(seconds=30), end), "start": start.isoformat(), "end": end.isoformat()}

    def _live_any() -> bool:
        return recall_queue.current() is not None or action_queue.current() is not None

    def _wizard_build(spec: dict[str, Any], user_initiated: bool) -> dict[str, Any]:
        """A deck entry into the ordinary card: a recall card with its layout
        cached, or a proposal registered with the confirm gate; offered to
        the matching queue exactly as a model's card is."""
        now = datetime.now(timezone.utc)
        kind = str(spec.get("kind") or "").strip()
        deck_id = str(spec.get("id") or "")[:40]
        situation = Situation(as_of=now, recent_transcript="")
        if kind == "recall":
            text = str(spec.get("text") or "").strip()
            if not text:
                raise ValueError("a recall card needs 'text'")
            intent = Intent(kind="recall", situation=situation, reason="the wizard", user_initiated=user_initiated,
                            payload={"wizard": deck_id})
            card = RecallCard(intent_id=intent.id, expires_at=now + timedelta(seconds=form_selector.ttl_seconds),
                              form=spec.get("form") or "value", text=text, source_summary=str(spec.get("source") or ""))
            layout = None
            title = str(spec.get("title") or "").strip()[:80]
            points = [str(p).strip() for p in (spec.get("points") or []) if str(p).strip()][:10]
            if title or points:
                blocks = [LayoutBlock(type="bullets", content=points)] if points else [LayoutBlock(type="text", content=[text])]
                result = LayoutResult(layout=CardLayout(title=title or text[:80], blocks=blocks, show_source=False), reason="", elapsed_ms=0.0)
                layout_composer._cache[str(card.id)] = result
                layout = result.layout.model_dump(mode="json")
            live = recall_queue.offer(intent, card, [], form_selector)
            shown = live is not None and str(live.id) == str(card.id)
            return {"card": card.model_dump(mode="json"), "layout": layout, "path": "recall", "card_id": str(card.id),
                    "deck_id": deck_id, "shown": shown, "answer": recall_queue.live_rank(), "waiting": recall_queue.waiting_count()}
        if kind == "action":
            skill = registry.get(str(spec.get("skill") or ""))
            if skill is None:
                raise ValueError(f"unknown skill {spec.get('skill')!r}; one of {', '.join(registry.names())}")
            try:
                content = skill.schema(**(spec.get("content") or {})).model_dump(mode="json", exclude_none=True)
            except Exception as exc:  # pydantic's message says which field
                raise ValueError(f"{skill.component}: {exc}") from exc
            intent = Intent(kind="action", situation=situation, reason="the wizard", user_initiated=user_initiated,
                            payload={"wizard": deck_id})
            proposal = ActionProposal(intent_id=intent.id, expires_at=now + timedelta(seconds=slot_filling.ttl_seconds),
                                      skill=skill.name, component=skill.component, content=content, rationale="the wizard",
                                      source_summary=str(spec.get("source") or ""))
            confirm_gate.register(proposal)
            live = action_queue.offer(intent, proposal, [], slot_filling)
            shown = live is not None and str(live.id) == str(proposal.id)
            return {"card": proposal.model_dump(mode="json"), "layout": None, "path": "action", "card_id": str(proposal.id),
                    "deck_id": deck_id, "shown": shown, "answer": action_queue.live_rank(), "waiting": action_queue.waiting_count()}
        raise ValueError("a card is 'recall' or 'action'")

    if wizard is not None:
        # The rules push through the same builder as the control page.
        def _rule_push(spec: dict[str, Any], user_initiated: bool) -> dict[str, Any]:
            answer = _wizard_build(spec, user_initiated)
            study.event("wizard_push", card_id=answer["card_id"], kind=answer["card"].get("kind"), component=answer["card"].get("component"),
                        deck_id=answer["deck_id"], asked=user_initiated, user_initiated=user_initiated, shown=answer["shown"], rule=True)
            return answer

        wizard.pusher = _rule_push

    def _wizard_turn(kind: str, text: str = "") -> PressResponse:
        """A press or a typed message in phase 1: the wizard's card, as the
        model's would come back, or nothing when the wait ran out."""
        app.state.press_phase = "thinking"
        answer = wizard.ask(kind, text)
        if answer is None:
            return PressResponse(trace={"stopped_at": "wizard", "reason": "nothing said", "wizard": kind},
                                 max_answers=max_answers)
        return PressResponse(card=answer["card"] if answer.get("shown") else None, layout=answer.get("layout"),
                             trace={"routed_to": answer["path"], "routed_by": "the wizard", "wizard": kind,
                                    "reason": "the wizard" if answer.get("shown") else "held for a pause"},
                             answer=answer.get("answer", 0), max_answers=max_answers, waiting=answer.get("waiting", 0))

    def _wizard_only(token: Optional[str]) -> Wizard:
        if wizard is None:
            raise HTTPException(status_code=404, detail="the study control page exists in study mode only")
        if wizard.requires_token() and not wizard.check(token):
            raise HTTPException(status_code=403, detail="the wizard token is needed")
        return wizard

    def _token_of(request: Request) -> Optional[str]:
        return request.headers.get("x-wizard-token") or request.query_params.get("token")

    @app.get("/wizard", response_class=HTMLResponse)
    def wizard_page(request: Request) -> HTMLResponse:
        """The study control page (pipeline/wizard.html): the pending request,
        the decks, the task markers, the hold, the live card."""
        _wizard_only(_token_of(request))
        return HTMLResponse((Path(__file__).parent / "pipeline" / "wizard.html").read_text(encoding="utf-8"))

    @app.get("/wizard/state")
    def wizard_state(request: Request) -> dict[str, Any]:
        w = _wizard_only(_token_of(request))
        loop = app.state.proactive_loop
        recall_live, action_live = recall_queue.current(), action_queue.current()
        return {**w.state(), "condition": study.condition or None, "participant": study.participant or None,
                "hold": app.state.study_hold, "deferred": loop.deferred if loop is not None else 0,
                "press_phase": app.state.press_phase,
                "live": {"recall": recall_live.model_dump(mode="json") if recall_live else None,
                         "action": action_live.model_dump(mode="json") if action_live else None}}

    @app.get("/wizard/decks")
    def wizard_decks(request: Request) -> dict[str, Any]:
        return {"decks": _wizard_only(_token_of(request)).decks()}

    @app.post("/wizard/push")
    def wizard_push(body: WizardPush, request: Request) -> dict[str, Any]:
        """Show a card: the answer to the request waiting, or unasked."""
        w = _wizard_only(_token_of(request))
        if not w.active:
            raise HTTPException(status_code=409, detail="the wizard is off in this session (phase 2: the model answers)")
        try:
            answer, asked = w.resolve(lambda user_initiated: _wizard_build(body.card, user_initiated))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        study.event("wizard_push", card_id=answer["card_id"], kind=answer["card"].get("kind"), component=answer["card"].get("component"),
                    deck_id=answer["deck_id"], asked=asked, user_initiated=asked, shown=answer["shown"])
        return {"shown": answer["shown"], "answered": asked, "card_id": answer["card_id"], "path": answer["path"]}

    @app.post("/wizard/task")
    def wizard_task(body: WizardTask, request: Request) -> dict[str, Any]:
        w = _wizard_only(_token_of(request))
        try:
            return w.mark_task(body.task, body.action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/wizard/dismiss")
    def wizard_dismiss(request: Request) -> dict[str, Any]:
        """Take the live card down from the wizard's side (the participant
        moved on without closing it)."""
        _wizard_only(_token_of(request))
        gone = []
        for queue in (recall_queue, action_queue):
            live = queue.current()
            if live is not None:
                study.event("dismiss", card_id=str(live.id), how="wizard")
                queue.skip(str(live.id))
                gone.append(str(live.id))
        return {"dismissed": gone}

    @app.post("/dismiss", response_model=DismissResponse)
    def dismiss(request: DismissRequest) -> DismissResponse:
        """08-27: "if the first result is not useful, the system can
        surface another candidate". The next candidate is composed from
        what was already retrieved -- memory is not queried again. With
        reason "skip" (09-10) the press ends instead and nothing follows.
        """
        study.event("dismiss", card_id=request.surface_id, how=request.reason or "dismiss")
        if app.state.proactive_loop is not None:
            app.state.proactive_loop.note_closed()
        # Only the queue that holds the card acts (2026-10-19, e2e32: with a
        # recall card and an email live at once, the recall queue answered
        # the email's close with its own live card, the route returned it
        # as "next", and the email was never dismissed -- the note behind
        # it waited for ever and the recall card went unrated).
        for queue in (recall_queue, action_queue):
            if not queue.holds(request.surface_id):
                continue
            if request.reason == "skip":
                nxt = queue.skip(request.surface_id)
            else:
                nxt = queue.dismiss(request.surface_id, request.reason)
            if nxt is not None and str(nxt.id) != request.surface_id:
                _mark_surfaced(nxt)
                return DismissResponse(
                    next=nxt.model_dump(mode="json"), waiting=queue.waiting_count()
                )
            return DismissResponse(next=None, waiting=queue.waiting_count())
        return DismissResponse(next=None, waiting=recall_queue.waiting_count())

    @app.get("/press/phase")
    def press_phase() -> dict[str, Optional[str]]:
        """What a press in flight is doing: `listening` while the press
        window collects, `thinking` while the spine runs, `null` when no
        press is in flight. The app's banner shows the word (2026-09-27)."""
        return {"phase": getattr(app.state, "press_phase", None)}

    @app.get("/queue")
    def queue_state() -> dict[str, Any]:
        """What is live, what is waiting, and what happened to everything
        offered so far -- the engagement data the ranking feedback loop
        will read.
        """
        # A policy approval whose veto window ended is decided before the
        # queue is read (architecture v2; nothing when no policy is on).
        _authorize_due()
        # As it may be shown now: marked when what it rests on changed in
        # memory since it was prepared, or could not be checked (lifecycle.py).
        recall_live = lifecycle.present(recall_queue.current())
        action_live = lifecycle.present(action_queue.current())
        return {
            "recall": {
                "live": recall_live.model_dump(mode="json") if recall_live else None,
                "layout": _cached_layout(recall_live),
                "waiting": recall_queue.waiting_count(),
                "answer": recall_queue.live_rank(),
                "max_answers": max_answers,
            },
            "action": {
                "live": action_live.model_dump(mode="json") if action_live else None,
                "layout": _cached_layout(action_live),
                "waiting": action_queue.waiting_count(),
                "answer": action_queue.live_rank(),
                "max_answers": max_answers,
            },
            "render": default_render,
            "records": [
                record.model_dump(mode="json")
                for record in (recall_queue.records + action_queue.records)
            ],
        }

    @app.post("/queue/release")
    def queue_release() -> dict[str, Any]:
        """A key press, as the host reports it: the oldest held card a key
        may bring up comes on screen as it was made (`_release_held`).
        `{card: null}` when there is none."""
        released = _release_held()
        if released is None:
            return {"card": None}
        card, path, hold = released
        return {"card": card.model_dump(mode="json"), "routed_to": path, "policy": hold.policy, "reason": hold.reason,
                "layout": _cached_layout(card)}

    @app.get("/initiative")
    def initiative_state() -> dict[str, Any]:
        """The initiative policies in the order asked, the signals they read,
        and how many unasked cards they hold now (pipeline/initiative.py)."""
        held = recall_queue.held() + action_queue.held()
        return {
            "policies": initiative.names(),
            # JSON has no infinity: nothing heard yet reads as null
            "signals": {name: None if value == float("inf") else value for name, value in signals.items()},
            "held": len(held),
            "key_releasable": sum(1 for _, _, hold in held if hold.key_releasable),
        }

    built_in_policies = initiative.policies()

    @app.post("/initiative/policies")
    def initiative_policies(body: dict[str, Any]) -> dict[str, Any]:
        """Which extension initiative policies are asked, chosen while the
        assistant runs (architecture v2, SCENARIOS-v2.md K3): `{"active":
        ["name", ...]}` replaces the ones after the built-in policies with
        these registered ones, in that order; `[]` leaves the built-in ones
        only. A name nothing registered, or a built-in name, is refused (422)
        and nothing changes. What the person asks for is still never held."""
        names = body.get("active")
        if not isinstance(names, list) or not all(isinstance(n, str) and n.strip() for n in names):
            raise HTTPException(status_code=422, detail='{"active": [names of registered initiative policies]}')
        built = {policy.name for policy in built_in_policies}
        unknown = [n for n in names if n not in extensions.policies or n in built]
        if unknown:
            raise HTTPException(status_code=422, detail=f"not a registered extension policy: {', '.join(unknown)} "
                                                        f"(registered: {', '.join(extensions.policies) or 'none'})")
        try:
            initiative.reset([*built_in_policies, *(extensions.policies[n][0] for n in names)])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("initiative: the policies asked are now %s", ", ".join(initiative.names()))
        return {**initiative_state(), "registered": sorted(extensions.policies)}

    @app.post("/initiative/signals")
    def initiative_signals(values: dict[str, Any]) -> dict[str, Any]:
        """Signals the host reports (do-not-disturb, a meeting in progress),
        as a JSON object of name/value pairs; a policy reads them from its
        context. The core's own signals cannot be reported (422)."""
        try:
            signals.report(values)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return initiative_state()

    def _cached_layout(surfaceable) -> Optional[dict[str, Any]]:
        # Only what was already made for this card: the queue poll must
        # not trigger a model call.
        if surfaceable is None:
            return None
        hit = layout_composer._cache.get(str(surfaceable.id))
        return hit.layout.model_dump(mode="json") if hit and hit.layout else None

    def _mark_surfaced(surfaceable) -> None:
        if surfaceable is None:
            return
        for claim_id in surfaceable.source_claim_ids:
            novelty_gate.mark_surfaced(claim_id)

    @app.post("/confirm", response_model=ConfirmResponse)
    def confirm(request: ConfirmRequest) -> ConfirmResponse:
        """Confirm-first, never auto. Execution takes the outcome, not the
        proposal, so there is no call shape that skips this step.

        The decision is the ledger's, and atomic (pipeline/lifecycle.py): an
        approval runs the execution once, and only when it names the current
        revision of a candidate that is still open and whose evidence still
        stands. Otherwise nothing runs and the outcome says why
        (`superseded`, `expired`, `stale`, `unverified`, with a `detail` the
        app shows); the same approval again gets the first answer.
        """
        try:
            decided = confirm_gate.confirm(request.proposal_id, request.approved, request.edited_content,
                                           candidate_id=request.candidate_id, revision=request.revision, execute=execution)
        except Exception as exc:
            # The capability's own code raised after the approval was recorded
            # (its schema, its execute). The ledger keeps that attempt as
            # failed and runs no other; the host is told nothing ran, and why,
            # in the shape it reads a refusal from.
            logger.exception("confirm: the approved %s failed when it ran", request.proposal_id or request.candidate_id)
            why = f"the capability failed: {exc}"
            return JSONResponse({"detail": why, "outcome": {"proposal_id": request.proposal_id, "outcome": "failed", "detail": why}}, status_code=500)
        outcome, proposal, record = decided.outcome, decided.proposal, decided.execution

        study.card("confirm" if request.approved else "reject", proposal, outcome=outcome.outcome,
                   edited=bool(request.edited_content))
        if not request.approved and app.state.proactive_loop is not None:
            app.state.proactive_loop.note_closed()
        if proposal is not None and decided.changed:
            # Decided is decided: the proposal must not stay live behind
            # the next request. A refused approval leaves the card where it is.
            action_queue.dismiss(str(proposal.id), reason=outcome.outcome)

        return ConfirmResponse(
            outcome=outcome.model_dump(mode="json"),
            execution=record.model_dump(mode="json") if record else None,
        )

    @app.post("/executed")
    def executed(request: ExecutedRequest) -> dict[str, Any]:
        """What the host did with an approved proposal, from the desktop app
        after its host skill returned: `done` or `failed`. Kept as its own
        record beside the approval (`GET /outcomes`); a report that never
        comes leaves it `unknown`, and neither is followed by another run."""
        attempt = lifecycle.executed(request.proposal_id, request.status, request.detail,
                                     candidate_id=request.candidate_id, revision=request.revision)
        if attempt is None:
            raise HTTPException(status_code=404, detail="no execution was started under that id")
        return {"execution": attempt.model_dump(mode="json")}

    @app.get("/outcomes")
    def outcomes() -> dict[str, list[dict[str, Any]]]:
        """Section 9: every proposal and its outcome, so behaviour is
        inspectable rather than guessed at. Two records: `outcomes` is what
        was decided, `executions` what became of each approved revision
        (`unknown` until the host reports).
        """
        return {"outcomes": [o.model_dump(mode="json") for o in confirm_gate.outcomes],
                "executions": [a.model_dump(mode="json") for a in lifecycle.executions]}

    def _situation_for(
        transcript: Optional[str], app_name: Optional[str], window_name: Optional[str]
    ) -> Optional[Situation]:
        if transcript is not None:
            return ReplayTranscriptSource(
                transcript, app_name=app_name, window_name=window_name
            ).current()
        return live_source.current()

    def _no_transcript() -> dict[str, Any]:
        return {
            "stopped_at": "transcript",
            "reason": "no transcript given and no live situation available",
        }

    @app.get("/capabilities")
    def capabilities() -> dict[str, Any]:
        """The presentation contract: every registered capability with how its
        draft is shown, edited and approved (`action/skills/base.py`
        `presentation`), in registry order, and which kinds of card are decided
        at all. The app's card and any other view render from this."""
        kind = lambda model: model.model_fields["kind"].default
        return {"capabilities": registry.describe(), "cards": {kind(RecallCard): {"decides": False}, kind(ActionProposal): {"decides": True}}}

    @app.get("/extensions")
    def extensions_state() -> dict[str, Any]:
        """What ASSISTANT_EXTENSIONS asked for and what became of it, read-only:
        each module as `loaded` or `failed` with the reason, and the
        capabilities and policies it registered (`extension_api.py`); the
        policy names the configuration asked for and did not get."""
        return {"extensions": extensions.report, "left_out": extensions.left_out}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    def _on_screen() -> Optional[dict[str, Any]]:
        from .pipeline.proactive_loop import _card_summary
        live = action_queue.current() or recall_queue.current()
        return _card_summary(live)

    @app.get("/study")
    def study_state() -> dict[str, Any]:
        """What study mode is doing, for the experimenter: the condition, whether
        the log is on, and what the proactive loop last decided. Everything is
        off/None outside study mode."""
        loop = app.state.proactive_loop
        state = {"condition": study.condition or None, "participant": study.participant or None, "log": study.enabled,
                 "proactive": None if loop is None else {"last": loop.last, "running": loop._thread is not None,
                                                         "hold": loop.held, "deferred": loop.deferred,
                                                         "trace": list(loop.trace)[-15:]},
                 # what the person sees now and whether a press is running (the experimenter's live view, 2026-10-14)
                 "press_phase": app.state.press_phase,
                 "on_screen": _on_screen(),
                 # cards made and waiting their turn (unseen while the call plays)
                 "waiting": recall_queue.waiting_count() + action_queue.waiting_count(),
                 "voice": app.state.study_voice or None,
                 "capture": _capture_view() if study.enabled else None}
        if wizard is not None and wizard.active:   # the key exists only in phase 1
            state["wizard"] = {"pending": wizard.pending(), "task": wizard.task, "pushes": wizard.pushes}
        return state

    # -- the proactive condition of the study (pipeline/proactive_loop.py) ------
    # Built only when asked for: ASSISTANT_STUDY_CONDITION=proactive, or
    # `proactive=True` from a test. Otherwise there is no reader, no loop
    # and no thread, and nothing above behaves differently.
    # Outside the study the loop is the app's own setting (2026-10-27,
    # ASSISTANT_PROACTIVE): the same loop with the everyday timings, no study
    # log and no hold. Before, the study condition was the only way in.
    want_proactive = proactive if proactive is not None else (
        os.environ.get("ASSISTANT_STUDY_CONDITION", "").strip().lower() == "proactive"
        or os.environ.get("ASSISTANT_PROACTIVE", "").strip().lower() in ("on", "1", "true", "yes"))
    # Never beside the wizard: phase 1 captures nothing, and every unasked
    # card there is the wizard's.
    if (want_proactive or app.state.press_prepares) and not (wizard is not None and wizard.active):
        proactive_reader = ProactiveReader(llm, reasoning_effort=os.environ.get("ASSISTANT_READER_REASONING_EFFORT", "low").strip() or None,
                                           model=os.environ.get("ASSISTANT_PROACTIVE_READER_MODEL", ""),
                                           name=os.environ.get("ASSISTANT_USER_NAME", ""), registry=registry)

        def _offer(reading: ProactiveReading, situation: Situation):
            """The ordinary spine, on an intent nobody pressed for. The gates
            decide whether anything is shown; the queue decides when."""
            # The triggers are handed the reading the loop decided on, not the
            # reader: asked again, the reader judged the situation afresh (or
            # returned its cached last reading), so the second offer of a
            # reading, a merged request and every offer of the whole call were
            # composed from another request (2026-10-15: the plan note came out
            # as a note about the email).
            decided = lambda _transcript, r=reading: r
            if reading.kind == "offer_action":
                trigger = ActionTrigger(CommitmentDetector(decided), intent_filter, _router_for(reading.skill))
                kept: dict = {}
                result = _action_from(reading.request, situation, trigger=trigger, keep=kept)
                # The card just made, not whatever is live: while the call plays it
                # waits unseen in the queue (2026-10-14), and the experimenter's view
                # and the log should still name it.
                card = kept.get("composed") or result.proposal
            else:
                # The question is the reading's request, as a press's is the
                # person's words: the spine's query is built from the
                # transcript it is handed, and the whole window (speech plus
                # whatever the screen showed) once gave a query about another
                # window's text (2026-10-13: "Leonardo, how long was the
                # outage" searched for a browser page about something else).
                asked = situation.model_copy(update={"recent_transcript": f"you: {reading.request}"})
                spine = _recall_spine(asked, trigger=CueRecallTrigger(decided))
                if spine.intent is not None:   # what was heard when the card was made, kept beside the rewritten question for an initiative policy
                    spine.intent.payload["heard"] = situation.recent_transcript
                shown = _recall_from(asked, result=spine).card
                card = spine.surfaceable or shown
                # the layout of the card just made, ready for when it is shown
                if spine.surfaceable is not None:
                    _layout_for("json", spine.surfaceable, asked.recent_transcript)
            waiting = recall_queue.waiting_count() + action_queue.waiting_count()
            loop = app.state.proactive_loop
            heard_at = getattr(loop, "last_heard_at", None) if loop is not None else None
            # heard_at: when the words were said; the row's own `at` is when the
            # card was offered -- the study's spoken-sentence-to-card latency.
            # shown = on screen now; a card behind the other path's card waits (2026-10-19)
            live_ids = {str(c.id) for c in (recall_queue.current(), action_queue.current()) if c is not None}
            study.card("offer", card, offer=reading.kind, shown=card is not None and str(getattr(card, "id", "")) in live_ids, held=pause_gate.held or None, waiting=waiting,
                       heard_at=heard_at.isoformat(timespec="milliseconds") if heard_at else None,
                       heard_ago_ms=round((datetime.now(timezone.utc) - heard_at).total_seconds() * 1000) if heard_at else None)
            # Held for a pause in the talk (the Pause gate): made, not yet shown.
            return card if card is not None else ({"kind": "held for a pause"} if waiting else None)

        def _busy() -> bool:
            # A press under way, only (2026-10-14): a card on screen used to stop
            # the loop from reading at all, and a chat question that came while
            # cards were up was never read. New offers now wait in the queue.
            # a key-only press waiting for the loop's own cards must not stop it
            return app.state.press_phase is not None and not getattr(app.state, "press_waits_for_reading", False)

        def _cover(start: datetime, end: datetime) -> None:
            if nudge_client is not None:
                nudge_client.flush()
                nudge_client.cover_press(start, end)

        app.state.proactive_loop = ProactiveLoop(
            read=(nudge_client.transcript if nudge_client is not None else (lambda start, end: [])),
            reader=proactive_reader,
            offer=_offer,
            busy=_busy,
            cover=_cover if nudge_client is not None else None,
            see=nudge_client.screen if nudge_client is not None else None,
            withdraw=lambda card_id: action_queue.withdraw(card_id, "merged into one card") or recall_queue.withdraw(card_id, "merged into one card"),
            observe=signals.observe,
            every_seconds=_env_float("ASSISTANT_PROACTIVE_EVERY_SECONDS", 15.0),
            window_seconds=_env_float("ASSISTANT_PROACTIVE_WINDOW_SECONDS", 60.0),
            min_gap_seconds=_env_float("ASSISTANT_PROACTIVE_MIN_GAP_SECONDS", 60.0),
            cooldown_seconds=_env_float("ASSISTANT_PROACTIVE_COOLDOWN_SECONDS", 120.0),
            settle_seconds=_env_float("ASSISTANT_PROACTIVE_SETTLE_SECONDS", 6.0),
            max_wait_seconds=_env_float("ASSISTANT_PROACTIVE_MAX_WAIT_SECONDS", 45.0),
            log=study.event,
            preparation=preparation,
        )
        # The study's remote setup reads each call whole when it ends (2026-10-15).
        app.state.proactive_loop.digest_calls = app.state.study_voice == "remote"
        if app.state.press_prepares:
            # made, never shown unasked: the press brings them up one by one
            app.state.proactive_loop.digest_calls = True
            pause_gate.hold(True)
        if proactive is None and press_prepares is None:   # started by the environment, not by a test
            app.state.proactive_loop.start()

    # A policy approval is decided when its veto window ends even if nobody
    # reads the queue (architecture v2). Only with an authorization policy
    # switched on, and not where a test hands in its own clock and calls
    # `app.state.authorize_due` itself, or sets the tick to 0 (the lifecycle
    # driver: due approvals are then decided when the queue is read).
    tick_seconds = _env_float("ASSISTANT_AUTHORIZATION_TICK_SECONDS", 1.0)
    if authorization.names() and now is None and tick_seconds > 0:
        def _authorize_loop() -> None:
            while True:
                time.sleep(tick_seconds)
                try:
                    _authorize_due()
                except Exception:
                    logger.exception("authorization: deciding the due approvals failed; trying again in a second")

        threading.Thread(target=_authorize_loop, name="authorize-due", daemon=True).start()

    return app
