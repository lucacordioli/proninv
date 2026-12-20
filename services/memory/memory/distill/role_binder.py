"""FIXED stage — speaker -> project role. AMI/QMSum have no role data, and
neither does a first POLIMI lecture transcript, so PassthroughRoleBinder
is the default everywhere: it leaves the claim unchanged. `AmiRoleBinder`
is a real implementation, opt-in and AMI-scoped. Another real
binder (config-driven lookup, or calendar/roster-derived) implements the
same protocol later, once there's an actual project with real roles —
the Conflict resolver's "role first" rule simply falls back to recency
alone until then.
"""

from __future__ import annotations

from typing import Protocol

from memory.models import Claim


class RoleBinder(Protocol):
    def bind(self, claim: Claim) -> Claim: ...


class PassthroughRoleBinder:
    def bind(self, claim: Claim) -> Claim:
        return claim
