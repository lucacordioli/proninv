"""The **initiative policy** of the *Queue + pause gate* box
(assistant-architecture.svg; the *Pause gate* box of the recall diagram and
the "at a pause" of the action diagram's Proposal queue; architecture.md
section 8, "one at a time").

WHEN a card nobody asked for may be shown, as one interface. The queue
(`surface_queue.py`) asks a `PolicyChain` about each waiting candidate; each
`InitiativePolicy` answers HOLD, RELEASE or PASS, and the first answer that is
not PASS decides. A policy lives in its own module, outside the package if it
likes, and is registered through `extension_api.py`: no existing file changes.

**The core rule is not a policy.** What the person asked for is never held:
the queue shows a `user_initiated` candidate before the chain is consulted,
so no policy can keep an answer from the person waiting for it.

**Today's behaviour is two policies** that wrap the Pause gate, which stays
as it was: `StudyHoldPolicy` (the study's call is playing, `PauseGate.held`)
and `PausePolicy` (wait for a pause in the talk, the gate's quiet seconds),
in that order, as `PauseGate.is_open` checks them (`default_chain`).

**A hold may say two things about the candidate it keeps back.**
`keep_alive`: the queue does not expire it while this policy holds it, and
its lifetime starts again when the hold ends or it is shown (a card's
lifetime is fixed when it is composed, so a hold that outlasts it would
otherwise always end in an expired card). `key_releasable`: a key press may
bring it up early (`POST /queue/release`, and the press itself).

**Signals** are what a policy may know of the moment beside the candidate:
a read-only mapping the core keeps (`Signals`). The core's own are read when
asked for: `quiet_seconds`, `study_hold`, `app_name`, `window_name`,
`transcript`. The host adds its own (do-not-disturb, a meeting in progress)
with `POST /initiative/signals`. A policy reads time from the context
(`ctx.now`, the queue's injected clock), never from the wall clock.

**Not here:** the proactive loop's rations (`proactive_loop.py`: minimum
gap, cool-down, settle, maximum wait) decide when the reader runs, that is
when a card starts being prepared, not when a prepared card is shown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Protocol, runtime_checkable

from ..models import Intent, Situation, Surfaceable
from .pause_gate import PauseGate

logger = logging.getLogger(__name__)


class Verdict(str, Enum):
    HOLD = "hold"
    RELEASE = "release"
    PASS = "pass"


@dataclass(frozen=True)
class Decision:
    """One policy's answer about one candidate. `policy` is filled in by the
    chain with the name of the policy that decided."""

    verdict: Verdict
    reason: str = ""
    keep_alive: bool = False
    key_releasable: bool = False
    policy: str = ""

    @classmethod
    def hold(cls, reason: str, *, keep_alive: bool = False, key_releasable: bool = False) -> "Decision":
        return cls(Verdict.HOLD, reason, keep_alive, key_releasable)

    @classmethod
    def release(cls, reason: str = "") -> "Decision":
        return cls(Verdict.RELEASE, reason)

    @classmethod
    def passes(cls, reason: str = "") -> "Decision":
        return cls(Verdict.PASS, reason)

    @property
    def holds(self) -> bool:
        return self.verdict is Verdict.HOLD


@dataclass(frozen=True)
class InitiativeContext:
    """What a policy is asked about: one unasked candidate, at one time."""

    now: datetime                 # aware, from the queue's injected clock
    candidate: Surfaceable
    intent: Intent
    waiting_since: datetime       # when the candidate was offered to the queue
    signals: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class InitiativePolicy(Protocol):
    name: str

    def decide(self, ctx: InitiativeContext) -> Decision: ...


CORE_SIGNALS = ("quiet_seconds", "study_hold", "app_name", "window_name", "transcript")


class Signals(Mapping[str, Any]):
    """The signals store. `quiet_seconds` is read from the Pause gate when a
    policy asks for it (never before: the gate's clock is read only then);
    the rest are set by the core (`observe`, `set`) or reported by the host
    (`report`), which cannot overwrite the core's."""

    def __init__(self, pause_gate: Optional[PauseGate] = None) -> None:
        self.pause_gate = pause_gate or PauseGate()
        self._live: dict[str, Callable[[], Any]] = {"quiet_seconds": self.pause_gate.quiet_seconds_so_far}
        self._values: dict[str, Any] = {"study_hold": False, "app_name": None, "window_name": None, "transcript": ""}

    def observe(self, situation: Situation) -> None:
        """A situation update: the Pause gate's observation (its quiet timer),
        then the frontmost app and window when known, and the transcript."""
        self.pause_gate.observe(situation)
        self._values["transcript"] = situation.recent_transcript
        for name in ("app_name", "window_name"):
            if getattr(situation, name) is not None:
                self._values[name] = getattr(situation, name)

    def set(self, name: str, value: Any) -> None:
        self._values[name] = value

    def report(self, values: Mapping[str, Any]) -> None:
        """Host-reported signals. Raises ValueError, changing nothing, when
        one of the names is the core's own."""
        taken = sorted(name for name in values if name in CORE_SIGNALS)
        if taken:
            raise ValueError(f"the core keeps {', '.join(taken)}; a host cannot report it")
        self._values.update(values)

    def view(self) -> Mapping[str, Any]:
        """What a policy is handed: the same signals, read-only."""
        return MappingProxyType(self)

    def __getitem__(self, name: str) -> Any:
        return self._live[name]() if name in self._live else self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter([*self._live, *self._values])

    def __len__(self) -> int:
        return len(self._live) + len(self._values)


class StudyHoldPolicy:
    """The study's call is playing (`PauseGate.held`, 2026-10-14): unasked
    cards are made and queued, not shown."""

    name = "study_hold"

    def __init__(self, pause_gate: PauseGate) -> None:
        self.pause_gate = pause_gate

    def decide(self, ctx: InitiativeContext) -> Decision:
        return Decision.hold("the call is playing") if self.pause_gate.held else Decision.passes()


class PausePolicy:
    """Wait for a pause in the talk: the Pause gate's quiet seconds."""

    name = "pause"

    def __init__(self, pause_gate: PauseGate) -> None:
        self.pause_gate = pause_gate

    def decide(self, ctx: InitiativeContext) -> Decision:
        quiet = self.pause_gate.quiet_seconds_so_far() >= self.pause_gate.quiet_seconds
        return Decision.passes() if quiet else Decision.hold("someone is talking")


class PolicyChain:
    """The policies, in the order they are asked. The first decision that is
    not PASS wins; all PASS means release. A policy that raises, or answers
    with something that is not a `Decision`, counts as PASS and is logged
    once: the queue must never break because of a policy."""

    def __init__(self, policies: Iterable[InitiativePolicy] = (), signals: Optional[Signals] = None) -> None:
        self.signals = signals if signals is not None else Signals()
        self._policies: list[InitiativePolicy] = []
        self._warned: set[str] = set()
        for policy in policies:
            self.add(policy)

    def add(self, policy: InitiativePolicy, *, before: Optional[str] = None) -> None:
        """Appends a policy, or puts it in front of the one named `before`.
        ValueError when it has no name or no `decide`, when its name is
        already in the chain, or when `before` names no policy in it."""
        name = getattr(policy, "name", None)
        if not isinstance(name, str) or not name.strip() or not callable(getattr(policy, "decide", None)):
            raise ValueError(f"an initiative policy has a name and decide(ctx): {policy!r}")
        if name in self.names():
            raise ValueError(f"initiative policy {name!r} is already in the chain")
        if before is not None and before not in self.names():
            raise ValueError(f"initiative policy {name!r} asks to go before {before!r}, which is not in the chain ({', '.join(self.names())})")
        self._policies.insert(self.names().index(before) if before is not None else len(self._policies), policy)

    def names(self) -> list[str]:
        return [policy.name for policy in self._policies]

    def reset(self, policies: Iterable[InitiativePolicy]) -> None:
        """The chain becomes `policies`, in that order, in one step (a decision
        under way sees the old chain or the new one, never half of each).
        Checked as `add` checks; on a ValueError the chain is left as it was.
        Architecture v2: initiative chosen while the assistant runs."""
        checked = PolicyChain(policies)
        self._policies = checked._policies

    def policies(self) -> list[InitiativePolicy]:
        """The policies themselves, in the order asked (the contract suite runs on each)."""
        return list(self._policies)

    def decide(self, ctx: InitiativeContext) -> Decision:
        for policy in self._policies:
            try:
                decision = policy.decide(ctx)
                if not isinstance(decision, Decision):
                    raise TypeError(f"decide() returned {decision!r}, not a Decision")
            except Exception:
                if policy.name not in self._warned:
                    self._warned.add(policy.name)
                    logger.warning("initiative policy %r failed: counted as PASS (logged once)", policy.name, exc_info=True)
                continue
            if decision.verdict is not Verdict.PASS:
                return Decision(decision.verdict, decision.reason, decision.keep_alive, decision.key_releasable, policy.name)
        return Decision.release("no policy holds it")


def default_chain(pause_gate: PauseGate) -> PolicyChain:
    """Today's behaviour: the study's hold, then the pause in the talk, as
    `PauseGate.is_open` asks them."""
    return PolicyChain([StudyHoldPolicy(pause_gate), PausePolicy(pause_gate)], signals=Signals(pause_gate))
