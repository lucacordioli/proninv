"""The **preparation policy** of the *Proactive loop* box
(assistant-architecture.svg; architecture.md section 8, "one at a time";
architecture v2, `validation/SCENARIOS-v2.md` K1).

WHEN unasked assistance may start being prepared, as one interface. The
initiative policy (`initiative.py`) decides when a card already made may be
shown; this decides when the loop may read what was said and make one. The
two are separate on purpose: preparing ahead and leaving the moment of
showing to the person is a combination of the two, not a mode of either.

The proactive loop (`proactive_loop.py`) asks a `PreparationChain` once per
round, after its own rations (minimum gap, cool-down, settle, maximum wait)
and before it reads. Each `PreparationPolicy` answers SKIP or PASS; the first
SKIP decides and the round reads nothing. **A policy can only defer**: it
cannot make the loop read more often than its rations allow, so the cost of
preparation has the same bound with any policy. Speech left unread by a
skipped round is read by a later one (the loop's catch-up), not lost.

**What the person asked for is never asked about.** A press or a typed
request is prepared at once; the chain is consulted by the loop only.

A policy reads time from its context (`ctx.now`, the loop's clock) and the
same `Signals` the initiative policies read (host-reported do-not-disturb, a
meeting, the front application). A policy that raises, or answers with
something that is not a `PreparationDecision`, counts as PASS and is logged
once: the loop must never stop because of a policy.

No preparation policy is built in: with none registered the loop behaves as
in v1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Protocol, runtime_checkable

from ..models import Situation

logger = logging.getLogger(__name__)


class PrepVerdict(str, Enum):
    SKIP = "skip"
    PASS = "pass"


@dataclass(frozen=True)
class PreparationDecision:
    """One policy's answer for one round. `policy` is filled in by the chain."""

    verdict: PrepVerdict
    reason: str = ""
    policy: str = ""

    @classmethod
    def skip(cls, reason: str) -> "PreparationDecision":
        return cls(PrepVerdict.SKIP, reason)

    @classmethod
    def passes(cls, reason: str = "") -> "PreparationDecision":
        return cls(PrepVerdict.PASS, reason)

    @property
    def skips(self) -> bool:
        return self.verdict is PrepVerdict.SKIP


@dataclass(frozen=True)
class PreparationContext:
    """What a policy is asked about: one round of the loop, at one time.

    `situation`: what the loop is about to read (the window of speech and
    screen lines). `unread_since`: when the oldest line not read yet was said,
    None when there is none. `last_heard`: the end of the newest line.
    `readings`: when each earlier reading of the loop was made, oldest first.
    """

    now: datetime
    situation: Situation
    unread_since: Optional[datetime] = None
    last_heard: Optional[datetime] = None
    readings: tuple[datetime, ...] = ()
    signals: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class PreparationPolicy(Protocol):
    name: str

    def decide(self, ctx: PreparationContext) -> PreparationDecision: ...


class PreparationChain:
    """The policies, in the order asked. The first SKIP wins; all PASS means
    the round reads. Empty: every round reads, as in v1."""

    def __init__(self, policies: Iterable[PreparationPolicy] = (), signals: Optional[Mapping[str, Any]] = None) -> None:
        self.signals = signals if signals is not None else {}
        self._policies: list[PreparationPolicy] = []
        self._warned: set[str] = set()
        for policy in policies:
            self.add(policy)

    def add(self, policy: PreparationPolicy) -> None:
        """Appends a policy. ValueError when it has no name or no `decide`, or
        its name is already in the chain."""
        name = getattr(policy, "name", None)
        if not isinstance(name, str) or not name.strip() or not callable(getattr(policy, "decide", None)):
            raise ValueError(f"a preparation policy has a name and decide(ctx): {policy!r}")
        if name in self.names():
            raise ValueError(f"preparation policy {name!r} is already in the chain")
        self._policies.append(policy)

    def names(self) -> list[str]:
        return [policy.name for policy in self._policies]

    def policies(self) -> list[PreparationPolicy]:
        return list(self._policies)

    def decide(self, ctx: PreparationContext) -> PreparationDecision:
        for policy in self._policies:
            try:
                decision = policy.decide(ctx)
                if not isinstance(decision, PreparationDecision):
                    raise TypeError(f"decide() returned {decision!r}, not a PreparationDecision")
            except Exception:
                if policy.name not in self._warned:
                    self._warned.add(policy.name)
                    logger.warning("preparation policy %r failed: counted as PASS (logged once)", policy.name, exc_info=True)
                continue
            if decision.skips:
                return PreparationDecision(decision.verdict, decision.reason, policy.name)
        return PreparationDecision.passes("no policy defers it")
