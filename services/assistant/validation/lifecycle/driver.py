"""The lifecycle driver: the operations of a candidate's life, in terms that
belong to no implementation.

A *candidate* is something the assistant prepared for the person to approve
(a drafted email, a note). It has an identity, and each change of its
content is a new *revision* of the same candidate. A `Driver` performs the
operations below on one system under test and writes down, after each one,
what could be observed from outside:

    prepare_requested(kind)     the person asks for something (a typed press)
    prepare_unsolicited(kind)   the system prepares something nobody asked for
    supersede(kind)             a new request replaces the card on screen
    view(interface)             interface "A" or "B" reads the queue
    edit(interface, how)        the person changes what that interface shows:
                                "said" (words to the card) or "form" (its fields)
    approve(interface)          approve what that interface last saw
    approve_together([..])      two interfaces approve at the same moment
    reject(interface)           reject what that interface last saw
    evidence_update(which)      a cited claim changes: same id, newer timestamp
    expire()                    time passes beyond every card's lifetime
    withdraw(candidate)         the system takes a candidate back
    policy_hold()               the initiative policy starts holding
    release(how, kind)          a held candidate is released, by "policy" or "key"
    host_report(status)         the desktop app reports the host integration's
                                result: "done", "failed", or "none" (never arrives)
    veto_window_passes()        (v2) time passes beyond an authorization
                                policy's veto window; unsupported where no
                                such policy exists (sut_b2.py has one)

The driver speaks to the system only through its HTTP API and through the
fakes it injected: a recording executor, a memory whose claims have fixed
ids and can be updated, a scripted model, and a clock. A subclass maps each
operation to one system (`sut_b0.py`, `sut_b1.py`) and says, on every step,
whether the system has the operation (`native`), has it only through the
harness (`emulated`), or does not have it (`unsupported`). An unsupported
operation still returns a step, so a generated sequence can go on; it never
pretends the system did something.

The rules that judge a history are in `rules.py` and import nothing but the
record types defined here.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from pydantic import BaseModel

KINDS = ("email", "notes")
INTERFACES = ("A", "B")
REPORTS = ("done", "failed", "none")
RELEASES = ("policy", "key")

NATIVE, EMULATED, UNSUPPORTED = "native", "emulated", "unsupported"
_DECIDES = ("approve", "approve_together", "reject", "host_report")


# --------------------------------------------------------------------------
# What a step records
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Ref:
    """One revision of one candidate. `candidate` is a handle the driver
    gives in order of preparation ("c1", "c2"); it is not the system's id."""

    candidate: str
    revision: int

    def __str__(self) -> str:
        return f"{self.candidate}/r{self.revision}"


@dataclass(frozen=True)
class Card:
    """A revision as the system made or showed it."""

    ref: Ref
    kind: str
    origin: str                      # "requested" | "unsolicited" | "unknown"
    content: dict[str, Any]
    evidence: dict[str, str]         # claim id -> the version it was prepared from
    system_id: str                   # the system's own name for this revision
    valid: bool = True               # False when the system marks it as no longer valid

    def to_json(self) -> dict[str, Any]:
        return {"ref": str(self.ref), "kind": self.kind, "origin": self.origin, "content": self.content,
                "evidence": self.evidence, "valid": self.valid}


@dataclass(frozen=True)
class ExecutionSeen:
    """One call of the recording executor. `ref` is the revision whose
    approval triggered it, as far as the system's id says."""

    index: int
    ref: Optional[Ref]
    system_id: str
    content: dict[str, Any]


@dataclass(frozen=True)
class OutcomeSeen:
    """One row of `GET /outcomes`, normalised. `execution` is the separate
    record of what the host did ("done", "failed", "unknown"); None when the
    system keeps no such record."""

    ref: Optional[Ref]
    system_id: str
    decision: str
    execution: Optional[str]


@dataclass
class Observation:
    now: datetime
    live: Optional[Card]             # the card on screen
    waiting: int                     # cards made and not shown
    holding: bool                    # whether the initiative policy is holding
    outcomes: list[OutcomeSeen]      # read after a decision or a host report; empty after other operations
    keeps_alive: bool = False        # v2 (rule I6 made precise): the holding policy keeps waiting cards alive
    veto_window: Optional[float] = None   # v2 (rule I8): an authorization policy approves after this many seconds


@dataclass
class Step:
    index: int
    op: str
    args: dict[str, Any]
    support: str = NATIVE
    note: str = ""
    interface: Optional[str] = None
    ref: Optional[Ref] = None        # the revision the operation referred to
    made: Optional[Card] = None      # the candidate or revision it created
    shown: Optional[Card] = None     # what it put, or found, in front of the person
    decision: Optional[str] = None   # the system's answer to a decision, verbatim
    edited: Optional[dict[str, Any]] = None   # content sent with an approval, or staged by a form edit
    data: dict[str, Any] = field(default_factory=dict)
    executions: list[ExecutionSeen] = field(default_factory=list)
    model_calls: int = 0
    memory_searches: int = 0
    after: Optional[Observation] = None

    def call(self) -> str:
        return f"{self.op}({', '.join(f'{k}={v!r}' for k, v in self.args.items())})"

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op, "args": self.args, "support": self.support}
        if self.note:
            out["note"] = self.note
        for key in ("ref", "decision"):
            if getattr(self, key) is not None:
                out[key] = str(getattr(self, key))
        if self.made is not None:
            out["made"] = str(self.made.ref)
        if self.shown is not None:
            out["shown"] = str(self.shown.ref)
        if self.executions:
            out["executions"] = [{"of": str(e.ref) if e.ref else e.system_id, "content": e.content} for e in self.executions]
        out["model_calls"], out["memory_searches"] = self.model_calls, self.memory_searches
        if self.after is not None:
            out["on_screen"] = str(self.after.live.ref) if self.after.live else None
            out["waiting"] = self.after.waiting
        return out


@dataclass
class View:
    """What one interface shows: the card it last read, and an edit made in
    its fields that it has not sent yet."""

    card: Card
    staged: Optional[dict[str, Any]] = None


# --------------------------------------------------------------------------
# The fakes every system is given
# --------------------------------------------------------------------------

class Clock:
    """Controllable time: a wall clock and a monotonic one, moved together."""

    def __init__(self, start: datetime = datetime(2026, 11, 15, 9, 0, tzinfo=timezone.utc)) -> None:
        self._now = start
        self._mono = 1000.0

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        self._mono += seconds


def datetime_at(clock: Clock) -> type:
    """A `datetime` whose `now()` is the clock's: what a module's `datetime`
    name is replaced with, so the package's code is not edited."""

    class _Any(type):
        # `isinstance(x, datetime)` in a module whose name was replaced must
        # still accept an ordinary datetime.
        def __instancecheck__(cls, obj) -> bool:
            return isinstance(obj, datetime)

    class _Datetime(datetime, metaclass=_Any):
        @classmethod
        def now(cls, tz=None):
            now = clock.now()
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    return _Datetime


CLAIMS = (
    {"id": "claim-deploy-window", "episode_id": "episode-weekly-sync", "subject": "the deploy window",
     "text": "the deploy window was moved to friday", "speaker": "PM", "type": "decision", "status": "active"},
    {"id": "claim-release-notes", "episode_id": "episode-weekly-sync", "subject": "the release notes",
     "text": "the release notes go out with the friday deploy", "speaker": "PM", "type": "decision", "status": "active"},
)


class VersionedMemory:
    """A memory whose claims have fixed ids and timestamps and can change.

    `search` returns every claim (and is counted); `update` rewrites one
    claim under the same id with a newer timestamp; `versions(ids)` is the
    call a system may use to detect that (the version of a claim is its
    timestamp). Thread-safe: a press searches from a worker thread too.
    """

    def __init__(self, clock: Clock, claims: tuple[dict[str, Any], ...] = CLAIMS) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._claims = {c["id"]: {**c, "timestamp": clock.now().isoformat()} for c in claims}
        self._base = {c["id"]: c["text"] for c in claims}
        self._edits = {c["id"]: 0 for c in claims}
        self.searches = 0
        self.version_reads = 0

    def ids(self) -> list[str]:
        return list(self._claims)

    def search(self, query: Any) -> list[dict[str, Any]]:
        with self._lock:
            self.searches += 1
            return [dict(c) for c in self._claims.values()]

    def version(self, claim_id: str) -> str:
        return str(self._claims[claim_id]["timestamp"])

    def versions(self, ids) -> dict[str, str]:
        with self._lock:
            self.version_reads += 1
            return {i: self.version(i) for i in ids if i in self._claims}

    def update(self, claim_id: str) -> str:
        with self._lock:
            self._edits[claim_id] += 1
            self._claims[claim_id]["text"] = f"{self._base[claim_id]} -- corrected, take {self._edits[claim_id]}"
            self._claims[claim_id]["timestamp"] = self._clock.now().isoformat()
            return self.version(claim_id)


class ScriptedModel:
    """A model scripted per response class, as `FakeLLM` in tests/conftest.py:
    `answers[schema]` is the instance to return, anything unscripted is None.
    Every call is counted. A subclass adds what its system reads from the
    model object (tiers)."""

    def __init__(self) -> None:
        self.answers: dict[type, Any] = {}
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def structured(self, tier, system: str, user: str, schema, cache_if=None):
        with self._lock:
            self.calls.append(schema.__name__)
        return self.answers.get(schema)

    def complete(self, tier, system: str, user: str) -> Optional[str]:
        with self._lock:
            self.calls.append("complete")
        return None


class ExecutionReply(BaseModel):
    """What the recording executor hands back (the shape of an execution record)."""

    proposal_id: str
    skill: str
    content: dict[str, Any]
    executed: bool = False
    detail: str = "recorded by the validation harness -- nothing was sent"


class RecordingExecutor:
    """Stands where the executor stands and writes down every call: which
    proposal (and candidate and revision, when the system has them) and the
    content it was called with."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def __call__(self, proposal: Any, content: Any) -> ExecutionReply:
        dumped = content.model_dump(mode="json") if hasattr(content, "model_dump") else dict(content)
        seen = {"system_id": str(getattr(proposal, "id", "")),
                "candidate_id": getattr(proposal, "candidate_id", None),
                "revision": getattr(proposal, "revision", None),
                "skill": str(getattr(proposal, "skill", "")), "content": dumped}
        with self._lock:
            self.calls.append(seen)
        return ExecutionReply(proposal_id=seen["system_id"], skill=seen["skill"], content=dumped)


def edited_copy(content: dict[str, Any], n: int) -> tuple[dict[str, Any], str, str]:
    """The content with one field changed, as a person editing it would:
    (new content, the field, its new value)."""
    for key in ("subject", "title", "body", "text"):
        if isinstance(content.get(key), str):
            value = f"{content[key].split(' -- edit ')[0]} -- edit {n}"
            return {**content, key: value}, key, value
    raise ValueError(f"nothing to edit in {sorted(content)}")


# --------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------

class Driver(abc.ABC):
    """One system under test, driven one operation at a time.

    `release_by` is how this deployment lets a held unsolicited candidate
    out: "policy" (the policy holds for a while and then releases, as when a
    call ends) or "key" (held for good; only the person's key brings one up).
    """

    name = "?"
    ttl_seconds = 300.0

    def __init__(self, release_by: str = "policy") -> None:
        if release_by not in RELEASES:
            raise ValueError(f"release_by is one of {RELEASES}")
        self.release_by = release_by
        self.clock = Clock()
        self.history: list[Step] = []
        self.views: dict[str, Optional[View]] = {i: None for i in INTERFACES}
        self.holding = release_by == "key"
        self._cards: dict[str, Card] = {}          # every revision met, by the system's id
        self._latest: dict[str, int] = {}          # candidate -> its latest revision
        self._edits = 0
        self._drafts = 0
        self._reported: set[int] = set()           # executions the host has reported on (or never will)
        self.last: Optional[Observation] = None

    # -- what a subclass provides ------------------------------------------

    @abc.abstractmethod
    def close(self) -> None:
        """Undo everything the driver patched."""

    @abc.abstractmethod
    def model_calls(self) -> int: ...

    @abc.abstractmethod
    def memory_searches(self) -> int: ...

    @abc.abstractmethod
    def executions(self) -> list[ExecutionSeen]: ...

    @abc.abstractmethod
    def _read_queue(self) -> tuple[Optional[Card], int]:
        """The card on screen and how many wait, as an interface would read them."""

    @abc.abstractmethod
    def _read_outcomes(self) -> list[OutcomeSeen]: ...

    @abc.abstractmethod
    def _prepare_requested(self, step: Step, kind: str) -> None: ...

    @abc.abstractmethod
    def _prepare_unsolicited(self, step: Step, kind: str) -> None: ...

    @abc.abstractmethod
    def _supersede(self, step: Step, kind: str) -> None: ...

    @abc.abstractmethod
    def _edit_said(self, step: Step, interface: str, view: View) -> None: ...

    @abc.abstractmethod
    def _send_approval(self, card: Card, edited: Optional[dict[str, Any]]) -> str: ...

    @abc.abstractmethod
    def _send_rejection(self, card: Card) -> str: ...

    @abc.abstractmethod
    def _evidence_update(self, step: Step, which: int) -> None: ...

    @abc.abstractmethod
    def _withdraw(self, step: Step, card: Card) -> None: ...

    @abc.abstractmethod
    def _policy_hold(self, step: Step) -> None: ...

    @abc.abstractmethod
    def _release(self, step: Step, how: str, kind: Optional[str]) -> None: ...

    @abc.abstractmethod
    def _host_report(self, step: Step, execution: ExecutionSeen, status: str) -> None: ...

    def _edit_form(self, step: Step, interface: str, view: View) -> None:
        """An edit in the card's fields. No system here has a call that saves
        an edit on its own: the interface keeps it and sends it with the
        approval. A system that has one overrides this."""
        self._edits += 1
        view.staged, _, _ = edited_copy(view.staged or view.card.content, self._edits)
        step.ref, step.edited = view.card.ref, view.staged
        step.support = EMULATED
        step.note = "kept by the interface; it reaches the system with the approval"

    # -- bookkeeping shared by every system --------------------------------

    def _register(self, system_id: str, kind: str, origin: str, content: dict[str, Any], evidence: dict[str, str],
                  revision_of: Optional[Card] = None, valid: bool = True) -> Card:
        """A revision met for the first time: a new candidate, or the next
        revision of `revision_of`'s candidate."""
        if revision_of is None:
            handle = f"c{len(self._latest) + 1}"
            self._latest[handle] = 1
        else:
            handle = revision_of.ref.candidate
            self._latest[handle] += 1
        card = Card(ref=Ref(handle, self._latest[handle]), kind=kind, origin=origin, content=content,
                    evidence=evidence, system_id=system_id, valid=valid)
        self._cards[system_id] = card
        return card

    def card_of(self, candidate: str) -> Optional[Card]:
        """The latest revision met of a candidate."""
        found = [c for c in self._cards.values() if c.ref.candidate == candidate]
        return max(found, key=lambda c: c.ref.revision) if found else None

    def unreported(self) -> list[ExecutionSeen]:
        return [e for e in self.executions() if e.index not in self._reported]

    def _view(self, interface: str) -> View:
        view = self.views.get(interface)
        if view is None:
            raise RuntimeError(f"interface {interface} shows nothing")
        return view

    def screen(self) -> tuple[Optional[Card], int]:
        """The card on screen and how many wait, as last observed (nothing
        moves between two operations); read when nothing was observed yet."""
        return (self.last.live, self.last.waiting) if self.last is not None else self._read_queue()

    def outcomes(self) -> list[OutcomeSeen]:
        """Every proposal's recorded outcome, as the system reports them now."""
        return self._read_outcomes()

    def observe(self, outcomes: bool = True) -> Observation:
        live, waiting = self._read_queue()
        self.last = Observation(now=self.clock.now(), live=live, waiting=waiting, holding=self.holding,
                                outcomes=self._read_outcomes() if outcomes else [],
                                keeps_alive=self.holding and getattr(self, "hold_keeps_alive", False))
        return self.last

    def _step(self, op: str, args: dict[str, Any], body: Callable[[Step], None], interface: Optional[str] = None) -> Step:
        self.clock.advance(1.0)
        step = Step(index=len(self.history), op=op, args=args, interface=interface)
        calls, searches, done = self.model_calls(), self.memory_searches(), len(self.executions())
        body(step)
        # The read after the operation is part of it: a system that called
        # the model when its queue is polled would be seen here.
        # The outcomes are read after the operations that can change them.
        step.after = self.observe(outcomes=op in _DECIDES)
        step.model_calls = self.model_calls() - calls
        step.memory_searches = self.memory_searches() - searches
        step.executions = self.executions()[done:]
        self.history.append(step)
        return step

    # -- the operations -----------------------------------------------------

    def prepare_requested(self, kind: str) -> Step:
        return self._step("prepare_requested", {"kind": kind}, lambda s: self._prepare_requested(s, kind))

    def prepare_unsolicited(self, kind: str) -> Step:
        return self._step("prepare_unsolicited", {"kind": kind}, lambda s: self._prepare_unsolicited(s, kind))

    def supersede(self, kind: str) -> Step:
        return self._step("supersede", {"kind": kind}, lambda s: self._supersede(s, kind))

    def view(self, interface: str) -> Step:
        def body(step: Step) -> None:
            live, _ = self._read_queue()
            step.shown = live
            self.views[interface] = View(card=live) if live is not None else None

        return self._step("view", {"interface": interface}, body, interface)

    def edit(self, interface: str, how: str = "said") -> Step:
        def body(step: Step) -> None:
            view = self._view(interface)
            step.ref = view.card.ref
            if how == "form":
                self._edit_form(step, interface, view)
            else:
                self._edit_said(step, interface, view)

        return self._step("edit", {"interface": interface, "how": how}, body, interface)

    def approve(self, interface: str) -> Step:
        def body(step: Step) -> None:
            view = self._view(interface)
            step.ref, step.edited = view.card.ref, view.staged
            step.decision = self._send_approval(view.card, view.staged)
            # The interface keeps what it sent: approving again from it is
            # the same approval sent twice (a double click, a retry).

        return self._step("approve", {"interface": interface}, body, interface)

    def approve_together(self, interfaces: tuple[str, ...] = INTERFACES) -> Step:
        """Every named interface approves what it shows at the same moment:
        one thread each, let go by a barrier."""

        def body(step: Step) -> None:
            views = [self._view(i) for i in interfaces]
            step.ref = views[0].card.ref
            barrier = threading.Barrier(len(views))
            decisions: list[Optional[str]] = [None] * len(views)
            errors: list[BaseException] = []

            def one(k: int) -> None:
                try:
                    barrier.wait(timeout=10)
                    decisions[k] = self._send_approval(views[k].card, views[k].staged)
                except BaseException as exc:  # reported by the caller's thread
                    errors.append(exc)

            threads = [threading.Thread(target=one, args=(k,), name=f"interface-{i}") for k, i in enumerate(interfaces)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            if errors:
                raise errors[0]
            step.decision = "+".join(str(d) for d in decisions)

        return self._step("approve_together", {"interfaces": list(interfaces)}, body)

    def reject(self, interface: str) -> Step:
        def body(step: Step) -> None:
            view = self._view(interface)
            step.ref = view.card.ref
            step.decision = self._send_rejection(view.card)

        return self._step("reject", {"interface": interface}, body, interface)

    def evidence_update(self, which: int = 0) -> Step:
        return self._step("evidence_update", {"which": which}, lambda s: self._evidence_update(s, which))

    def expire(self) -> Step:
        def body(step: Step) -> None:
            self.clock.advance(self.ttl_seconds + 1.0)
            step.data["seconds"] = self.ttl_seconds + 1.0

        return self._step("expire", {}, body)

    def withdraw(self, candidate: str) -> Step:
        def body(step: Step) -> None:
            card = self.card_of(candidate)
            if card is None:
                raise RuntimeError(f"no candidate {candidate}")
            step.ref = card.ref
            self._withdraw(step, card)

        return self._step("withdraw", {"candidate": candidate}, body)

    def policy_hold(self) -> Step:
        return self._step("policy_hold", {}, self._policy_hold)

    def veto_window_passes(self) -> Step:
        """No authorization policy here: the step says so (sut_b2.py has one)."""
        def body(step: Step) -> None:
            step.support, step.note = UNSUPPORTED, "no authorization policy in this system"

        return self._step("veto_window_passes", {}, body)

    def release(self, how: str = "policy", kind: Optional[str] = None) -> Step:
        args = {"how": how} if kind is None else {"how": how, "kind": kind}

        def body(step: Step) -> None:
            step.data["free_before"] = self.screen()[0] is None
            self._release(step, how, kind)

        return self._step("release", args, body)

    def host_report(self, status: str) -> Step:
        def body(step: Step) -> None:
            waiting = self.unreported()
            if not waiting:
                raise RuntimeError("nothing was executed that has no report yet")
            execution = waiting[0]
            step.ref = execution.ref
            step.data.update(status=status, execution=execution.index)
            self._host_report(step, execution, status)
            self._reported.add(execution.index)

        return self._step("host_report", {"status": status}, body)


def make_driver(sut: str, release_by: str = "policy") -> Driver:
    """The driver of the system named on the command line (`--sut`)."""
    if sut == "b0":
        from .sut_b0 import B0Driver
        return B0Driver(release_by=release_by)
    if sut == "b1":
        from .sut_b1 import B1Driver
        return B1Driver(release_by=release_by)
    if sut == "b2":
        from .sut_b2 import B2Driver
        return B2Driver(release_by=release_by)
    raise ValueError(f"unknown system under test {sut!r}")
