"""The scripted sessions the trace is recorded over.

Every session builds a fresh `assistant.app.create_app(...)` with a
`RecordingLLM`, a fake memory and a scripted press window, drives it through
`fastapi.testclient.TestClient` (and, where no route reaches a model call
site, calls the stage object directly -- marked "DIRECT" below), and returns
the list of model calls it made, in order.

Nothing in the package is edited. What is time- or random-dependent is
controlled from here:

  * the clock: every `datetime` name in an `assistant.*` module is replaced
    for the length of a run by `FrozenDatetime`, whose `now()` is `NOW`
    (queue expiry, the replayed transcript's `as_of`, `Surfaceable.expiry`,
    the "Now:" line of the slot-filling prompt, the span of a summary);
  * the zone: ASSISTANT_TIMEZONE is set (else `user_timezone()` asks the OS);
  * the environment: every ASSISTANT_* / MEMORY_* variable of the caller is
    removed, so a developer's shell cannot change a prompt;
  * concurrency: the press starts a speculative recall search in a thread
    beside the Request reader, the spine starts the composer beside a gate
    that allows it (`parallel_with_compose`), the Novelty gate asks one
    verdict per claim in a pool, the whole-call reading asks its questions
    in a pool. The real
    order of those calls is nondeterministic, so the pools are replaced by a
    serial executor that runs the task when it is submitted. The recorded
    order is therefore "the order of a serial execution", and it is what a
    refactor has to keep;
  * ids: claims carry fixed ids and timestamps. uuid4 ids of cards and
    intents are random but do not reach any prompt (proved by the
    two-process comparison, see README).

`python validation/trace/sessions.py --coverage` prints which model call
sites (file:line) the sessions reached; `--dump FILE` writes the trace.
"""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import json
import os
import sys
from concurrent.futures import Future
from datetime import datetime as _REAL_DATETIME
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fastapi.testclient import TestClient  # noqa: E402

import assistant.app as app_module  # noqa: E402
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft  # noqa: E402
from assistant.action.blank_reminder_gate import UpliftVerdict  # noqa: E402
from assistant.action.execution import DryRunExecutor  # noqa: E402
from assistant.action.skill_router import SkillChoice  # noqa: E402
from assistant.action.skills import (  # noqa: E402
    CalendarSkill, EmailDraft, EmailSkill, MessagingSkill, NotesSkill, SkillRegistry,
)
from assistant.action.skills.calendar import CalendarEvent  # noqa: E402
from assistant.action.skills.messaging import Message  # noqa: E402
from assistant.action.skills.notes import Note  # noqa: E402
from assistant.models import Situation  # noqa: E402
from assistant.pipeline.card_layout import CardLayout, LayoutBlock  # noqa: E402
from assistant.pipeline.card_reviser import PointsRevision, RecallRevision, proposal_revision  # noqa: E402
from assistant.pipeline.press_window import PressWindowResult  # noqa: E402
from assistant.pipeline.proactive_loop import ProactiveReading  # noqa: E402
from assistant.pipeline.request_reader import RequestReading  # noqa: E402
from assistant.recall.form_selector import ComposedAnswer  # noqa: E402
from assistant.recall.novelty_gate import NoveltyVerdict  # noqa: E402
from assistant.recall.query_builder import QueryDraft as RecallQueryDraft  # noqa: E402
from assistant.recall.span_summary import SpanDigest  # noqa: E402

from recorder import RecordingLLM, canonical  # noqa: E402

# --------------------------------------------------------------------------
# Determinism harness
# --------------------------------------------------------------------------

NOW = _REAL_DATETIME(2026, 11, 16, 10, 0, 0, tzinfo=timezone.utc)   # a Monday
BASE_ENV = {
    "ASSISTANT_TIMEZONE": "Europe/Rome",
    # Without it create_app builds a RetranscribeNudge (screenpipe client); the
    # proactive loop would then read the real capture over the network.
    "ASSISTANT_RAW_ENABLED": "off",
}


class _Meta(type):
    def __instancecheck__(cls, obj):   # a real datetime is a FrozenDatetime too
        return isinstance(obj, _REAL_DATETIME)


class FrozenDatetime(_REAL_DATETIME, metaclass=_Meta):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NOW.replace(tzinfo=None)
        return NOW.astimezone(tz)


class SerialPool:
    """A `ThreadPoolExecutor` that runs each task when it is submitted."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> "SerialPool":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def submit(self, fn: Callable, *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:   # noqa: BLE001 -- as a real pool does
            future.set_exception(exc)
        return future

    def map(self, fn: Callable, *iterables: Any):
        return iter([fn(*args) for args in zip(*iterables)])

    def shutdown(self, *args: Any, **kwargs: Any) -> None:
        pass


@contextlib.contextmanager
def frozen_world(env: Optional[dict[str, str]] = None):
    saved_env = dict(os.environ)
    for key in list(os.environ):
        if key.startswith(("ASSISTANT_", "MEMORY_", "OLLAMA")):
            del os.environ[key]
    os.environ.update(BASE_ENV)
    os.environ.update(env or {})
    patched = []
    for name, mod in list(sys.modules.items()):
        if name.startswith("assistant") and mod is not None and getattr(mod, "datetime", None) is _REAL_DATETIME:
            mod.datetime = FrozenDatetime
            patched.append(mod)
    import assistant.pipeline.orchestrator as orchestrator_module
    import assistant.recall.novelty_gate as novelty_module
    old = (app_module._SPINE_POOL, orchestrator_module._POOL, novelty_module.ThreadPoolExecutor)
    app_module._SPINE_POOL = SerialPool()          # the speculative recall search beside the Request reader
    orchestrator_module._POOL = SerialPool()       # the composer started beside the gate
    novelty_module.ThreadPoolExecutor = SerialPool  # one verdict per claim
    try:
        yield
    finally:
        app_module._SPINE_POOL, orchestrator_module._POOL, novelty_module.ThreadPoolExecutor = old
        for mod in patched:
            mod.datetime = _REAL_DATETIME
        os.environ.clear()
        os.environ.update(saved_env)


@contextlib.contextmanager
def serial_futures():
    """For the whole-call reading, which imports `concurrent.futures` inside
    the method. Scoped tightly: nothing else may run while it is patched."""
    old = concurrent.futures.ThreadPoolExecutor
    concurrent.futures.ThreadPoolExecutor = SerialPool
    try:
        yield
    finally:
        concurrent.futures.ThreadPoolExecutor = old


# --------------------------------------------------------------------------
# Fakes (the same shapes as tests/conftest.py and tests/test_press_routing.py,
# with fixed ids and timestamps)
# --------------------------------------------------------------------------

def claim(n: int, text: str, subject: str, claim_type: str = "decision") -> dict[str, Any]:
    return {
        "id": f"claim-{n:04d}", "episode_id": f"episode-{n:04d}", "text": text, "subject": subject,
        "speaker": "PM", "type": claim_type, "status": "active", "timestamp": f"2026-11-13T1{n}:00:00+00:00",
    }


CLAIM_DEPLOY = claim(1, "The deploy window was moved to Friday at 18:00 after the rollback on Wednesday.", "the deploy window")
CLAIM_SARAH = claim(2, "Sarah Rossi (sarah.rossi@acme.example) owns the release checklist and is the contact for the deploy.",
                    "Sarah Rossi", "context")
CLAIM_MARCO = claim(3, "Marco Bianchi (marco.bianchi@acme.example) reviews the dashboards every Friday afternoon.",
                    "Marco Bianchi", "context")
CLAIM_ANNA = claim(4, "Anna Verdi (+39 340 000 0000) is the on-call engineer this week.", "Anna Verdi", "context")


class FakeMemory:
    def __init__(self, results: Optional[list[dict[str, Any]]] = None, episodes: Optional[list[dict[str, Any]]] = None,
                 overview: Optional[str] = None) -> None:
        self.results = results or []
        self.rows = episodes or []
        self.queries: list[Any] = []
        if overview is not None:
            self.overview = lambda: overview

    def search(self, query: Any) -> list[dict[str, Any]]:
        self.queries.append(query)
        return [dict(c) for c in self.results]

    def episodes(self, since: Any, until: Any) -> list[dict[str, Any]]:
        return [dict(r) for r in self.rows]


class ScriptedWindow:
    """Stands in for PressWindow. `collect` is what was said before a press
    (None: not used), `corrections` is what is said to a card on each later
    press, one entry per press; an empty string is silence."""

    def __init__(self, said: Optional[str] = None, corrections: Optional[list[str]] = None) -> None:
        self.said = said
        self.corrections = list(corrections or [])

    def collect(self, pressed_at=None):
        return PressWindowResult(
            situation=Situation(as_of=NOW, recent_transcript=self.said or "", active_speaker_ids=[1]),
            stopped_by="before the press", turns=1, speech_seconds=4.0, waited_ms=0.0,
            source="before the press: 1 turn, 4.0 s",
        )

    def collect_correction(self, start, until=None):
        text = self.corrections.pop(0) if self.corrections else ""
        if not text:
            return PressWindowResult(situation=None, stopped_by="silent", turns=0, speech_seconds=0.0,
                                     waited_ms=0.0, source="nothing said to the card")
        return PressWindowResult(
            situation=Situation(as_of=NOW, recent_transcript=text, active_speaker_ids=[1]),
            stopped_by="correction", turns=1, speech_seconds=2.0, waited_ms=0.0,
            source="said to the card: 1 turn, 2.0 s",
        )


class NoLiveSituation:
    def current(self):
        return None


def registry() -> SkillRegistry:
    return SkillRegistry([EmailSkill(), CalendarSkill(), MessagingSkill(), NotesSkill()])


class Rig:
    def __init__(self, llm: RecordingLLM, memory: FakeMemory, window: ScriptedWindow, app: Any) -> None:
        self.llm, self.memory, self.window, self.app = llm, memory, window, app
        self.client = TestClient(app)
        self.steps: list[str] = []

    def press(self, **body: Any) -> dict[str, Any]:
        body.setdefault("kind", "auto")
        out = self.client.post("/press", json=body)
        assert out.status_code == 200, out.text
        data = out.json()
        self.steps.append(f"press {body.get('request') or body.get('transcript') or '(key)'!r:.60} -> "
                          f"{(data.get('card') or {}).get('kind')}/{(data.get('card') or {}).get('component') or ''} "
                          f"{data['trace'].get('next_kind') or data['trace'].get('routed_to') or data['trace'].get('stopped_at')}")
        return data

    def chat(self, message: str, **extra: Any) -> dict[str, Any]:
        out = self.client.post("/chat", json={"message": message, **extra})
        assert out.status_code == 200, out.text
        data = out.json()
        self.steps.append(f"chat {message!r:.60} -> {(data.get('card') or {}).get('kind')}/{data['trace'].get('next_kind') or data['trace'].get('routed_to') or data['trace'].get('stopped_at')}")
        return data

    def confirm(self, card: dict[str, Any], approved: bool = True, edited: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        out = self.client.post("/confirm", json={"proposal_id": card["id"], "approved": approved, "edited_content": edited})
        assert out.status_code == 200, out.text
        data = out.json()
        self.steps.append(f"confirm approved={approved} edited={bool(edited)} -> {data['outcome']['outcome']}")
        return data

    def dismiss(self, card: dict[str, Any], reason: str = "") -> dict[str, Any]:
        out = self.client.post("/dismiss", json={"surface_id": card["id"], "reason": reason})
        assert out.status_code == 200, out.text
        self.steps.append(f"dismiss reason={reason!r} -> next={bool(out.json().get('next'))}")
        return out.json()

    def queue(self) -> dict[str, Any]:
        return self.client.get("/queue").json()


SESSIONS: list[tuple[str, Callable[[], list[dict[str, Any]]]]] = []
LOG: dict[str, list[str]] = {}


def session(fn: Callable[..., Any]):
    """Register a session. The function receives a `build` factory and
    returns nothing; the registered wrapper returns its recorded calls."""
    name = fn.__name__

    def run() -> list[dict[str, Any]]:
        built: list[Rig] = []

        @contextlib.contextmanager
        def build(answers: dict, *, results=None, episodes=None, overview=None, said=None, corrections=None,
                  env=None, proactive=False):
            with frozen_world(env):
                llm = RecordingLLM(answers)
                memory = FakeMemory(results if results is not None else [CLAIM_DEPLOY], episodes, overview)
                window = ScriptedWindow(said, corrections)
                app = app_module.create_app(
                    memory=memory, llm=llm, live_source=NoLiveSituation(), registry=registry(),
                    executor=DryRunExecutor(), similarity_floor=0.0, press_window=window,
                    proactive=proactive,
                )
                rig = Rig(llm, memory, window, app)
                built.append(rig)
                yield rig

        fn(build)
        assert built, f"{name}: no rig was built"
        rig = built[0]
        LOG[name] = rig.steps
        return rig.llm.records, rig.llm.sites   # type: ignore[return-value]

    SESSIONS.append((name, run))
    return fn


# --------------------------------------------------------------------------
# Scripted answers shared by the sessions
# --------------------------------------------------------------------------

def reading(kind: str, request: str = "", skill: str = "") -> RequestReading:
    return RequestReading(kind=kind, request=request, skill=skill)


GOOD_ANSWER = ComposedAnswer(found=True, answer="The deploy window moved to Friday at 18:00 after Wednesday's rollback.",
                             source="the deploy window", form="value")
SECOND_ANSWER = ComposedAnswer(found=True, answer="Sarah Rossi owns the release checklist and is the deploy contact.",
                               source="Sarah Rossi", form="frame")
LAYOUT_BULLETS = CardLayout(title="Deploy window moved", blocks=[LayoutBlock(type="bullets", content=[
    "Moved to Friday at 18:00", "After the rollback on Wednesday"])])
LAYOUT_BAD_TITLE = CardLayout(title="Recall details", blocks=[LayoutBlock(type="text", content=["Friday at 18:00."])])

EMAIL_OK = EmailDraft(
    to=["sarah.rossi@acme.example"], subject="Deploy window on Friday",
    body="Hi Sarah,\n\nI am writing to confirm that the deploy window is Friday at 18:00, after the rollback. "
         "Could you let me know whether the release checklist is ready by then?\n\nThanks,\nFatih")
EMAIL_BAD_ADDRESS = EMAIL_OK.model_copy(update={"to": ["sarah@acme-corp.com"]})
CAL_OK = CalendarEvent(
    title="Sync with Marco", start=_REAL_DATETIME(2026, 11, 20, 15, 0, tzinfo=timezone(timedelta(hours=1))),
    end=_REAL_DATETIME(2026, 11, 20, 16, 0, tzinfo=timezone(timedelta(hours=1))), location="Online",
    notes="Marco reviews the dashboards with us; we agree the release time.")
CAL_DINNER = CalendarEvent(
    title="Dinner with Marco", start=_REAL_DATETIME(2026, 11, 19, 20, 0, tzinfo=timezone(timedelta(hours=1))),
    end=_REAL_DATETIME(2026, 11, 19, 22, 0, tzinfo=timezone(timedelta(hours=1))), location="Online",
    notes="Dinner with Marco Bianchi; he reviews the dashboards on Fridays.")
MESSAGE_OK = Message(to="Anna", text="Hi Anna, I am running late, I will be there in twenty minutes.")
NOTE_OK = Note(title="Deploy window", body="The release slot moved to Friday at 18:00 after the rollback.", folder=None)

ACTION_STAGES = {
    ActionQueryDraft: ActionQueryDraft(query="the deploy window and who owns the release checklist"),
    UpliftVerdict: UpliftVerdict(uplift=True, what="the deploy window moved to Friday at 18:00"),
}
RECALL_STAGES = {
    RecallQueryDraft: RecallQueryDraft(query="the deploy window decision"),
    NoveltyVerdict: NoveltyVerdict(redundant=False),
}


def _do_session(build, typed: str, skill_named: str, draft: Any, results=None, edit: Optional[dict] = None,
                model_choice: Optional[str] = None, confirm: bool = True, answers_extra: Optional[dict] = None) -> None:
    answers: dict = {
        **RECALL_STAGES, **ACTION_STAGES,
        RequestReading: reading("do", typed, skill_named),
        type(draft): draft,
        **(answers_extra or {}),
    }
    if model_choice:
        answers[SkillChoice] = SkillChoice(skill=model_choice, why="fits")
    with build(answers, results=results or [CLAIM_DEPLOY, CLAIM_SARAH, CLAIM_MARCO, CLAIM_ANNA]) as rig:
        out = rig.press(request=typed)
        assert out["card"] and out["card"]["kind"] == "action_proposal", out["trace"]
        if confirm:
            rig.confirm(out["card"], True, edit)
        else:
            rig.dismiss(out["card"])


# --------------------------------------------------------------------------
# The sessions
# --------------------------------------------------------------------------

# --- ask (recall path) -----------------------------------------------------

@session
def ask_typed_json_next_dismiss(build):
    """Typed question; json layout whose first title is refused (the layout is
    asked twice); Regenerate with silence: the next candidate, composed lazily;
    dismiss; skip."""
    answers = {**RECALL_STAGES, RequestReading: reading("ask", "what was decided about the deploy window"),
               ComposedAnswer: [GOOD_ANSWER, SECOND_ANSWER], CardLayout: [LAYOUT_BAD_TITLE, LAYOUT_BULLETS]}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH]) as rig:
        first = rig.press(request="what was decided about the deploy window", render="json")
        assert first["card"] and first["layout"], first["trace"]
        second = rig.press(render="json")          # a card is up, silence: the next candidate
        assert second["trace"]["next_kind"] == "next candidate", second["trace"]
        rig.queue()
        rig.dismiss(second["card"], "not useful")
        rig.dismiss(first["card"], "skip")


@session
def ask_window_rules_overview_refusal_retry(build):
    """The minute comes from the press window (not typed); the user's press
    rules ride on the prompts; the memory's overview is in the pages; the
    answer model refuses once and is asked again."""
    answers = {**RECALL_STAGES, RequestReading: reading("ask", "what was the deploy window"),
               ComposedAnswer: [ComposedAnswer(found=False), GOOD_ANSWER]}
    said = "heard: so when are we actually shipping\nyou: what was the deploy window"
    with build(answers, said=said, overview="The project: a release train. People: Sarah Rossi (checklist), Marco Bianchi.") as rig:
        out = rig.press(rules="Answer in one short sentence. Never mention dates in the past.")
        assert out["card"], out["trace"]


@session
def ask_replayed_transcript_and_explicit_endpoints(build):
    """The older explicit routes: /recall with a transcript, /press kind=recall
    with a transcript, /action with a request (router by model choice), /press
    kind=action. The Request reader is not on these routes."""
    answers = {**RECALL_STAGES, **ACTION_STAGES, ComposedAnswer: GOOD_ANSWER, SkillChoice: SkillChoice(skill="email"),
               EmailDraft: EMAIL_OK, CardLayout: LAYOUT_BULLETS}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH], said="you: sarah should hear about the deploy date") as rig:
        r = rig.client.post("/recall", json={"transcript": "you: when are we shipping the release, friday or monday",
                                             "app_name": "Zoom", "window_name": "Weekly sync"})
        assert r.status_code == 200 and r.json()["card"], r.text
        rig.client.post("/dismiss", json={"surface_id": r.json()["card"]["id"], "reason": "skip"})
        out = rig.press(kind="recall", transcript="you: who owns the release checklist", render="json")
        assert out["card"], out["trace"]
        rig.dismiss(out["card"], "skip")
        a = rig.client.post("/action", json={"request": "write to sarah about the deploy date",
                                             "transcript": "you: sarah should know the deploy date"})
        assert a.status_code == 200 and a.json()["proposal"], a.text
        rig.client.post("/confirm", json={"proposal_id": a.json()["proposal"]["id"], "approved": False})
        out = rig.press(kind="action", request="tell sarah the deploy date")
        assert out["card"], out["trace"]


# --- summary -------------------------------------------------------------

@session
def summary_span_with_asks_again(build):
    """A summary of yesterday. The log has five or more stretches, so a
    "nothing" is a sample and is asked again; the second reply reads as a
    refusal and is asked again once more."""
    episodes = [
        {"start_time": f"2026-11-15T{9 + i}:00:00+00:00", "end_time": f"2026-11-15T{9 + i}:40:00+00:00",
         "apps": [app], "windows": [win], "said": said}
        for i, (app, win, said) in enumerate([
            ("Code", "press_window.py - thesis", "make the press wait for the words"),
            ("Zoom", "Weekly sync", "the deploy window moved to friday"),
            ("Mail", "Inbox", ""),
            ("Safari", "Grafana dashboards", ""),
            ("Notes", "Release checklist", "write down the checklist owner"),
        ])]
    digests = [SpanDigest(found=False),
               SpanDigest(found=True, title="Release prep", points=["There was no activity recorded."]),
               SpanDigest(found=True, title="Release prep and the deploy window",
                          points=["You adjusted the press window code.", "You agreed the deploy window moves to Friday."])]
    answers = {**RECALL_STAGES, RequestReading: reading("summary", "what did I do yesterday"), SpanDigest: digests,
               CardLayout: LAYOUT_BULLETS}
    with build(answers, episodes=episodes) as rig:
        out = rig.press(request="what did I do yesterday", render="json")
        assert out["card"] and out["trace"].get("summary_of") == "yesterday", out["trace"]


# --- nothing ------------------------------------------------------------

@session
def nothing_asked(build):
    answers = {**RECALL_STAGES, RequestReading: reading("nothing")}
    with build(answers, said="heard: yeah the weather was really nice over there") as rig:
        out = rig.press()
        assert out["card"] is None and out["trace"]["stopped_at"] == "request", out["trace"]


# --- do: each skill, once by the verb shortcut, once by the router's model choice

@session
def do_email_by_verb(build):
    _do_session(build, "email Sarah Rossi to confirm the deploy window on Friday", "", EMAIL_OK,
                edit={"to": ["sarah.rossi@acme.example"], "cc": [], "bcc": [], "subject": "Deploy window (edited)",
                      "body": "Hi Sarah, the window is Friday at 18:00. Fatih"})


@session
def do_email_by_model_choice(build):
    _do_session(build, "send Sarah Rossi a line about the deploy date", "", EMAIL_OK, model_choice="email")


@session
def do_calendar_by_verb(build):
    _do_session(build, "schedule a sync with Marco on Friday at 3 pm", "", CAL_OK)


@session
def do_calendar_by_model_choice(build):
    _do_session(build, "put dinner with Marco on thursday at eight on my agenda", "", CAL_DINNER, model_choice="calendar")


@session
def do_messaging_by_verb(build):
    _do_session(build, "text Anna that I am running late", "", MESSAGE_OK, confirm=False)


@session
def do_messaging_by_model_choice(build):
    _do_session(build, "let Anna know I am running late", "", MESSAGE_OK, model_choice="messaging")


@session
def do_notes_by_verb(build):
    _do_session(build, "write down that the deploy window is Friday at 18:00", "", NOTE_OK,
                edit={"title": "Deploy window", "body": "Friday at 18:00, per the rollback decision.", "folder": "Release"})


@session
def do_notes_by_model_choice(build):
    _do_session(build, "keep in mind the deploy window is Friday at 18:00", "", NOTE_OK, model_choice="notes")


@session
def do_skill_named_by_reader_bypasses_router(build):
    """The reader names the skill, so the Skill router is not asked."""
    _do_session(build, "let Anna know I am running late", "messaging", MESSAGE_OK)


@session
def do_router_names_nothing_falls_back_to_verb_then_address(build):
    """Two verbs ("text me a note") send the request to the model; the model
    names an unregistered skill, so the verbs decide (the first matching
    one) -- and an address-only request falls to email."""
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: [
        reading("do", "text me a note about the deploy window"), reading("do", "sarah.rossi at acme.example")],
        SkillChoice: [SkillChoice(skill="fax"), SkillChoice(skill="")], MESSAGE_OK.__class__: MESSAGE_OK,
        EmailDraft: EMAIL_OK}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH]) as rig:
        first = rig.press(request="text me a note about the deploy window")
        assert first["card"], first["trace"]
        rig.dismiss(first["card"])
        second = rig.press(request="sarah.rossi at acme.example")
        assert second["card"], second["trace"]


@session
def do_supervision_asks_the_draft_again(build):
    """The first draft has an address nothing said or remembered: slot
    filling's supervisor hands it back, the second draft is kept."""
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: reading("do", "email Sarah Rossi to confirm the deploy window"),
               EmailDraft: [EMAIL_BAD_ADDRESS, EMAIL_OK]}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH]) as rig:
        out = rig.press(request="email Sarah Rossi to confirm the deploy window")
        assert out["card"] and out["card"]["content"]["to"] == ["sarah.rossi@acme.example"], out


@session
def do_with_persona_and_address_lookup(build):
    """ASSISTANT_USER_NAME is set: the writer line, the own-task keywords of
    the action query builder, and the address lookup in memory."""
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: reading("do", "email Sarah Rossi the thing she asked me to do"),
               EmailDraft: EMAIL_OK}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH], env={"ASSISTANT_USER_NAME": "Fatih Test"}) as rig:
        out = rig.press(request="email Sarah Rossi the thing she asked me to do")
        assert out["card"], out["trace"]


# --- change: a card on screen revised ----------------------------------

@session
def change_answer_card_text_refused_then_applied(build):
    """An answer card (text, no layout): 'make it shorter'. The first revision
    is longer, so it is refused and the model is told so; the second is kept."""
    short = "Friday at 18:00."
    answers = {**RECALL_STAGES, RequestReading: [reading("ask", "what was decided about the deploy window"),
                                                  reading("change", "make it shorter")],
               ComposedAnswer: GOOD_ANSWER,
               RecallRevision: [RecallRevision(related=False),
                                RecallRevision(related=True, text=GOOD_ANSWER.answer + " Also Sarah.", note="added"),
                                RecallRevision(related=True, text=short, note="shortened")]}
    with build(answers, corrections=["you: make it shorter"]) as rig:
        first = rig.press(request="what was decided about the deploy window")
        assert first["card"]
        second = rig.press()
        assert second["trace"].get("next_kind") == "revision", second["trace"]


@session
def change_answer_card_points(build):
    """A card shown as bullets (json layout): the points reviser; its first
    reply says 'not about the list' though the words are an instruction, so it
    is asked again."""
    answers = {**RECALL_STAGES, RequestReading: [reading("ask", "what was decided about the deploy window"),
                                                  reading("change", "add one more bullet and write 32 in it")],
               ComposedAnswer: GOOD_ANSWER, CardLayout: LAYOUT_BULLETS,
               PointsRevision: [PointsRevision(related=False),
                                PointsRevision(related=True, points=["Moved to Friday at 18:00", "After the rollback on Wednesday", "32"],
                                               note="added a point")]}
    with build(answers, corrections=["you: add one more bullet and write 32 in it"]) as rig:
        first = rig.press(request="what was decided about the deploy window", render="json")
        assert first["layout"]
        second = rig.press(render="json")
        assert second["trace"].get("next_kind") == "revision", second["trace"]


@session
def change_proposal_email(build):
    """A draft on screen and a spoken change: the proposal reviser (the
    draft's schema nested), then supervision of the result."""
    Rev = proposal_revision(EmailDraft)
    asked = EMAIL_OK.model_copy(update={"body": EMAIL_OK.body.replace("Thanks,", "Would Thursday afternoon work for a call?\n\nThanks,")})
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: [reading("do", "email Sarah Rossi to confirm the deploy window", "email"),
                                                                   reading("change", "ask if Thursday afternoon works")],
               EmailDraft: EMAIL_OK, Rev: Rev(related=True, content=asked, note="asked about Thursday")}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH], corrections=["you: ask if Thursday afternoon works"]) as rig:
        first = rig.press(request="email Sarah Rossi to confirm the deploy window")
        assert first["card"]
        second = rig.press()
        assert second["trace"].get("next_kind") == "revision", second["trace"]
        rig.confirm(second["card"], True)


@session
def change_proposal_without_verdict_is_written_again(build):
    """The reviser gives no reply on a change the reader heard: slot filling
    writes the draft again from the same material (`rewrite`)."""
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: [reading("do", "email Sarah Rossi to confirm the deploy window", "email"),
                                                                   reading("change", "add that I need the checklist by thursday")],
               EmailDraft: [EMAIL_OK, EMAIL_OK.model_copy(update={"body": EMAIL_OK.body.replace("Thanks,", "I need the checklist by Thursday.\n\nThanks,")})]}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH], corrections=["you: add that I need the checklist by thursday"]) as rig:
        first = rig.press(request="email Sarah Rossi to confirm the deploy window")
        assert first["card"]
        second = rig.press()
        assert second["card"], second["trace"]


@session
def change_calendar_proposal(build):
    Rev = proposal_revision(CalendarEvent)
    moved = CAL_OK.model_copy(update={"start": _REAL_DATETIME(2026, 11, 20, 16, 15, tzinfo=timezone(timedelta(hours=1))),
                                      "end": _REAL_DATETIME(2026, 11, 20, 17, 15, tzinfo=timezone(timedelta(hours=1)))})
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: [reading("do", "schedule a sync with Marco on Friday at 3 pm", "calendar"),
                                                                   reading("change", "change the time to 16.15")],
               CalendarEvent: CAL_OK, Rev: Rev(related=True, content=moved, note="moved to 16:15")}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_MARCO], corrections=["you: change the time to 16.15"]) as rig:
        first = rig.press(request="schedule a sync with Marco on Friday at 3 pm")
        assert first["card"]
        second = rig.press()
        assert second["trace"].get("next_kind") == "revision", second["trace"]


# --- again/next presses that change path ------------------------------

@session
def next_press_new_request_and_new_question(build):
    """An answer is up. Said to it: 'create a calendar invite ...' (a new
    draft on top of it, skill named by the reader), dismissed; then a new
    answer and 'what is the checklist owner' (a new question, asked on its own
    words)."""
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: [
        reading("ask", "what was decided about the deploy window"),
        reading("do", "create a calendar invite for the deploy on friday", "calendar"),
        reading("ask", "what was decided about the deploy window"),
        reading("ask", "who owns the release checklist")],
        ComposedAnswer: [GOOD_ANSWER, GOOD_ANSWER, SECOND_ANSWER], CalendarEvent: CAL_OK}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH],
               corrections=["you: create a calendar invite for the deploy on friday", "you: who owns the release checklist"]) as rig:
        first = rig.press(request="what was decided about the deploy window")
        assert first["card"]
        second = rig.press()
        assert second["trace"].get("next_kind") == "new request", second["trace"]
        rig.dismiss(second["card"])
        third = rig.press(request="what was decided about the deploy window")
        assert third["card"], third["trace"]
        fourth = rig.press()
        assert fourth["trace"].get("next_kind") == "correction", fourth["trace"]


@session
def next_press_summary_switch(build):
    """A summary asked of a card on screen."""
    episodes = [{"start_time": "2026-11-16T08:00:00+00:00", "end_time": "2026-11-16T09:00:00+00:00",
                 "apps": ["Code"], "windows": ["app.py"], "said": "fixing the press window"}]
    answers = {**RECALL_STAGES, RequestReading: [reading("ask", "what was decided about the deploy window"),
                                                  reading("summary", "what did I do today")],
               ComposedAnswer: GOOD_ANSWER,
               SpanDigest: SpanDigest(found=True, title="Press window work", points=["You fixed the press window."])}
    with build(answers, episodes=episodes, corrections=["you: what did I do today"]) as rig:
        first = rig.press(request="what was decided about the deploy window")
        assert first["card"]
        second = rig.press()
        assert second["trace"].get("next_kind") == "new request", second["trace"]


# --- chat -----------------------------------------------------------------

@session
def chat_draft_revise_new_question_confirm(build):
    """/chat: a message makes a draft; the next message revises it; a third is
    a new question; empty message; rules ride along."""
    Rev = proposal_revision(EmailDraft)
    asked = EMAIL_OK.model_copy(update={"body": EMAIL_OK.body.replace("Thanks,", "Would Thursday afternoon work?\n\nThanks,")})
    answers = {**RECALL_STAGES, **ACTION_STAGES, RequestReading: [
        reading("do", "send the deploy confirmation to Sarah Rossi", "email"),
        reading("change", "ask if Thursday afternoon works"),
        reading("ask", "who owns the release checklist")],
        EmailDraft: EMAIL_OK, Rev: Rev(related=True, content=asked, note="asked"), ComposedAnswer: SECOND_ANSWER}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH]) as rig:
        first = rig.chat("send the deploy confirmation to Sarah Rossi", rules="Write short emails.", render="json")
        assert first["card"], first["trace"]
        second = rig.chat("ask if Thursday afternoon works")
        assert second["trace"]["next_kind"] == "revision", second["trace"]
        rig.confirm(second["card"], True, {**second["card"]["content"], "subject": "Edited subject"})
        third = rig.chat("who owns the release checklist")
        assert third["card"], third["trace"]
        assert rig.chat("   ")["trace"]["reason"] == "nothing typed"


# --- proactive loop -----------------------------------------------------

def _turn(at: float, text: str) -> dict[str, Any]:
    start = NOW - timedelta(seconds=30) + timedelta(seconds=at)
    return {"start_time": start.isoformat(), "end_time": (start + timedelta(seconds=4)).isoformat(),
            "text": text, "device_type": "output"}


@session
def proactive_offers_action_then_recall(build):
    """The loop's reader and the spine on an intent nobody pressed for: an
    offered email (non-user-initiated: the blank-reminder gate decides), then
    an offered recall with its json layout. Driven through `loop.tick()` with
    an injected clock and an injected reader of speech."""
    offer_email = ProactiveReading(kind="offer_action", skill="email",
                                   request="send Sarah Rossi the deploy confirmation before the Friday window", for_whom="me")
    offer_recall = ProactiveReading(kind="offer_recall", request="what was the deploy window again")
    answers = {**RECALL_STAGES, **ACTION_STAGES, ProactiveReading: [offer_email, offer_recall],
               EmailDraft: EMAIL_OK, ComposedAnswer: GOOD_ANSWER, CardLayout: LAYOUT_BULLETS}
    with build(answers, results=[CLAIM_DEPLOY, CLAIM_SARAH], proactive=True) as rig:
        loop = rig.app.state.proactive_loop
        turns = [_turn(0, "each of us should send Sarah Rossi the deploy confirmation before the Friday window")]
        loop.read = lambda start, end: list(turns)
        clock = {"now": NOW}
        loop._now = lambda: clock["now"]
        assert loop.tick() == "offer_action: offered", loop.last
        card = rig.queue()["action"]["live"]
        if card:
            rig.confirm(card, True)
        clock["now"] = NOW + timedelta(seconds=400)
        turns[:] = [_turn(400, "what was the deploy window again, I forgot when it was")]
        assert loop.tick() == "offer_recall: offered", loop.last
        rig.queue()
        rig.steps.append(f"tick -> {loop.last}")


@session
def proactive_digest_of_a_whole_call(build):
    """The whole-call reading: one question per kind, on the lines code marked
    (email, plan note), both read in a pool in real life and serially here;
    then every item through the spine. The reader's two digest prompts are
    reached only through `ProactiveReader.digest` (called by the loop's
    `digest`), which the app starts only at the end of a study call: DIRECT
    call of `loop.digest()` with an injected reader of speech."""
    email_item = ProactiveReading(
        kind="offer_action", skill="email", for_whom="me",
        request="Email Andrea Moretti confirming that I will send the incident summary by Tuesday",
        said="Leonardo, please send Andrea Moretti the incident summary by Tuesday.")
    note_item = ProactiveReading(
        kind="offer_action", skill="notes", for_whom="me",
        request="Update the project plan: the release goes in two waves instead of one big release",
        said="The decision is that the release goes in two waves instead of one big release, so update the project plan.")
    call = [_turn(0, "Leonardo, please send Andrea Moretti the incident summary by Tuesday."),
            _turn(8, "The decision is that the release goes in two waves instead of one big release, so update the project plan.")]
    answers = {**RECALL_STAGES, **ACTION_STAGES, ProactiveReading: [email_item, note_item],
               EmailDraft: EMAIL_OK.model_copy(update={"to": ["andrea.moretti@acme.example"]}), Note: NOTE_OK}
    claims = [CLAIM_DEPLOY, claim(5, "Andrea Moretti (andrea.moretti@acme.example) wrote the incident report.", "Andrea Moretti", "context")]
    with build(answers, results=claims, proactive=True, env={"ASSISTANT_USER_NAME": "Leonardo Test"}) as rig:
        loop = rig.app.state.proactive_loop
        loop.read = lambda start, end: list(call)
        with serial_futures():
            verdict = loop.digest(NOW - timedelta(minutes=5), NOW)
        rig.steps.append(f"digest -> {verdict}")


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

def run_all() -> tuple[list[dict[str, Any]], list[tuple[str, int]]]:
    """(sessions, sites): sessions is the golden shape -- a list of
    {"session": name, "calls": [...]}; sites is every (file, line) a model
    call came from, over all sessions."""
    sessions: list[dict[str, Any]] = []
    sites: list[tuple[str, int]] = []
    for name, run in SESSIONS:
        records, session_sites = run()
        sessions.append({"session": name, "calls": records})
        sites.extend(session_sites)
    return sessions, sites


def call_sites_in_package() -> list[tuple[str, int, int]]:
    """Every `.structured(` / `.complete(` call in assistant/: (file, first
    line, last line), found with the AST."""
    root = Path(app_module.__file__).resolve().parent
    found: list[tuple[str, int, int]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("structured", "complete"):
                # `complete(` of slot_filling is a plain function, not the LLM's
                if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "llm":
                    found.append((str(path), node.lineno, node.end_lineno or node.lineno))
    return found


def coverage(sites: list[tuple[str, int]]) -> tuple[list[str], list[str]]:
    root = Path(app_module.__file__).resolve().parent.parent
    hit, miss = [], []
    for path, first, last in call_sites_in_package():
        rel = f"{Path(path).relative_to(root)}:{first}"
        reached = any(f == path and first <= line <= last for f, line in sites)
        (hit if reached else miss).append(rel)
    return hit, miss


def trace_json(sessions: list[dict[str, Any]]) -> str:
    return json.dumps(sessions, sort_keys=True, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", help="write the trace to this file")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--steps", action="store_true")
    args = parser.parse_args()
    all_sessions, all_sites = run_all()
    if args.dump:
        Path(args.dump).write_text(trace_json(all_sessions), encoding="utf-8")
    print(f"{len(all_sessions)} sessions, {sum(len(s['calls']) for s in all_sessions)} calls")
    if args.steps:
        for name, steps in LOG.items():
            print(name)
            for step in steps:
                print("   ", step)
    if args.coverage:
        hit, miss = coverage(all_sites)
        print("REACHED:", *hit, sep="\n  ")
        print("NOT REACHED:", *(miss or ["(none)"]), sep="\n  ")
