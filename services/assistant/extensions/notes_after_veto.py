"""The **Approve local notes after a veto window** authorization policy
(scenario Z1 of `validation/SCENARIOS-v2.md`): one policy of the
*Confirm-first* box (assistant-architecture.svg; architecture.md section 9;
architecture v2).

A note proposal is approved by this policy when the person has neither
rejected nor changed it within a window after it was shown; it then runs once.
Anything else, an email above all, waits for the person: the core does not
even ask this policy about a capability whose authority is the person's alone
(`CapabilityMeta.authority`). The level of automation is "allows the human a
restricted time to veto before automatic execution" (Sheridan); the risk
decides (OrchestrAI): a private note on the person's own Mac.

Setting, read in `register`:

- `ASSISTANT_NOTE_VETO_SECONDS`: the window (default 10). A value that is
  not a number from 0 up raises, so the core leaves the policy out.
"""

from __future__ import annotations

import os

from assistant.extension_api import AuthorizationContext, AuthorizationDecision


class NotesAfterVeto:
    name = "notes_after_veto"

    def __init__(self, seconds: float = 10.0) -> None:
        if not seconds >= 0:
            raise ValueError(f"the veto window is a number of seconds from 0 up, not {seconds!r}")
        self.seconds = seconds

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision:
        if ctx.skill != "notes":
            return AuthorizationDecision.passes()
        return AuthorizationDecision.auto_after(self.seconds, "a private note: approved unless the person objects")


def register(api) -> None:
    raw = os.environ.get("ASSISTANT_NOTE_VETO_SECONDS", "").strip()
    api.register_authorization_policy(NotesAfterVeto(float(raw) if raw else 10.0))
