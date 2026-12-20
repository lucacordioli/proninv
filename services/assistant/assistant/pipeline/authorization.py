"""The **authorization policy** of the *Confirm-first* box
(assistant-architecture.svg; the action diagram's Confirm-first; architecture.md
section 9, "confirm-first"; architecture v2, `validation/SCENARIOS-v2.md` K2).

WHO authorizes the effect of an action proposal, as one interface. By default
the person does, for every proposal: that is the v1 rule ("never auto") and it
stays the rule unless a policy is registered. A policy may instead approve a
proposal itself **after a veto window**: the proposal is shown, and if the
person neither rejects nor changes it within the window, the policy's approval
is recorded and the proposal executes once. That is the level of automation
that "allows the human a restricted time to veto before automatic execution"
(Sheridan), not execution behind the person's back.

The core keeps three things out of any policy's reach:

- **A capability says whether a policy may approve it at all**
  (`CapabilityMeta.authority`: "user", the default, or "policy"). For a
  capability whose authority is "user" the chain is not asked: an email still
  needs the person, whatever a policy answers.
- **A policy's approval is an ordinary decision of the ledger**
  (`lifecycle.py`): the revision it names, the evidence it rests on, a state
  that is over, a second execution are checked as for the person's approval.
  A rejection or an edit inside the window leaves the policy's approval
  nothing to approve.
- **What a policy answered is recorded**: the outcome's detail names the
  policy and its window.

`AuthorizationChain.decide` is asked when a proposal is shown. The first
answer that is not PASS decides; all PASS means the person. A policy that
raises, or answers something that is not an `AuthorizationDecision` (or a
window that is not a number of seconds from 0 up), counts as PASS and is
logged once.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Protocol, runtime_checkable

from ..models import Surfaceable

logger = logging.getLogger(__name__)

AUTHORITIES = ("user", "policy")


class AuthVerdict(str, Enum):
    USER = "user"              # the person approves (the default)
    AUTO_AFTER = "auto_after"  # the policy approves after a veto window
    PASS = "pass"


@dataclass(frozen=True)
class AuthorizationDecision:
    """One policy's answer about one proposal. `policy` is filled in by the chain."""

    verdict: AuthVerdict
    seconds: float = 0.0
    reason: str = ""
    policy: str = ""

    @classmethod
    def user(cls, reason: str = "") -> "AuthorizationDecision":
        return cls(AuthVerdict.USER, 0.0, reason)

    @classmethod
    def auto_after(cls, seconds: float, reason: str = "") -> "AuthorizationDecision":
        return cls(AuthVerdict.AUTO_AFTER, seconds, reason)

    @classmethod
    def passes(cls, reason: str = "") -> "AuthorizationDecision":
        return cls(AuthVerdict.PASS, 0.0, reason)

    @property
    def automatic(self) -> bool:
        return self.verdict is AuthVerdict.AUTO_AFTER


@dataclass(frozen=True)
class AuthorizationContext:
    """What a policy is asked about: one proposal, when it is shown."""

    now: datetime
    proposal: Surfaceable
    skill: str
    authority: str
    signals: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class AuthorizationPolicy(Protocol):
    name: str

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision: ...


class AuthorizationChain:
    """The policies, in the order asked. Empty: the person approves every
    proposal, as in v1."""

    def __init__(self, policies: Iterable[AuthorizationPolicy] = (), signals: Optional[Mapping[str, Any]] = None) -> None:
        self.signals = signals if signals is not None else {}
        self._policies: list[AuthorizationPolicy] = []
        self._warned: set[str] = set()
        for policy in policies:
            self.add(policy)

    def add(self, policy: AuthorizationPolicy) -> None:
        """Appends a policy. ValueError when it has no name or no `decide`, or
        its name is already in the chain."""
        name = getattr(policy, "name", None)
        if not isinstance(name, str) or not name.strip() or not callable(getattr(policy, "decide", None)):
            raise ValueError(f"an authorization policy has a name and decide(ctx): {policy!r}")
        if name in self.names():
            raise ValueError(f"authorization policy {name!r} is already in the chain")
        self._policies.append(policy)

    def names(self) -> list[str]:
        return [policy.name for policy in self._policies]

    def policies(self) -> list[AuthorizationPolicy]:
        return list(self._policies)

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision:
        """The decision for one proposal. The person's, without asking any
        policy, when the capability's authority is "user"."""
        if ctx.authority != "policy":
            return AuthorizationDecision(AuthVerdict.USER, 0.0, f"only the person may approve {ctx.skill or 'it'}", "core")
        for policy in self._policies:
            try:
                decision = policy.decide(ctx)
                if not isinstance(decision, AuthorizationDecision):
                    raise TypeError(f"decide() returned {decision!r}, not an AuthorizationDecision")
                if decision.automatic and not (isinstance(decision.seconds, (int, float)) and not isinstance(decision.seconds, bool)
                                               and math.isfinite(decision.seconds) and decision.seconds >= 0):
                    raise ValueError(f"a veto window is a number of seconds from 0 up, not {decision.seconds!r}")
            except Exception:
                if policy.name not in self._warned:
                    self._warned.add(policy.name)
                    logger.warning("authorization policy %r failed: counted as PASS (logged once)", policy.name, exc_info=True)
                continue
            if decision.verdict is not AuthVerdict.PASS:
                return AuthorizationDecision(decision.verdict, float(decision.seconds), decision.reason, policy.name)
        return AuthorizationDecision.user("no policy approves it")
