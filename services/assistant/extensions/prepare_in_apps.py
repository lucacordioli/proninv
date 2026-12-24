"""The **Prepare only in listed applications** preparation policy (scenario
Q3 of `validation/SCENARIOS-v2.md`, held-out): one policy of the *Proactive
loop* box (assistant-architecture.svg; architecture.md section 8;
architecture v2).

Unasked help is prepared only while one of the listed applications is in
front (a meeting client, say): with another one in front the loop reads
nothing, and reading resumes when a listed one comes back. What the person
asks for is answered in any application. The person decides which activities
the assistant works on unasked (Arora et al. 2026, "information and memory").

The front application is the `app_name` signal the core keeps from what the
capture side reports. Nothing known about the front application: nothing is
prepared.

Setting, read in `register`:

- `ASSISTANT_PREPARE_IN_APPS`: comma-separated application names, matched
  without case (`Zoom, Microsoft Teams, Google Meet`). Empty: raises, so the
  core leaves the policy out and says so (an empty list would prepare
  nothing, silently).
"""

from __future__ import annotations

import os

from assistant.extension_api import PreparationContext, PreparationDecision


class PrepareInApps:
    name = "prepare_in_apps"

    def __init__(self, apps: list[str]) -> None:
        names = [a.strip().lower() for a in apps if a and a.strip()]
        if not names:
            raise ValueError("ASSISTANT_PREPARE_IN_APPS names no application: nothing would ever be prepared")
        self.apps = tuple(names)

    def decide(self, ctx: PreparationContext) -> PreparationDecision:
        front = ctx.signals.get("app_name") or ctx.situation.app_name or ""
        if str(front).strip().lower() in self.apps:
            return PreparationDecision.passes()
        return PreparationDecision.skip(f"{front or 'no application'} is in front, not one of {', '.join(self.apps)}")


def register(api) -> None:
    api.register_preparation_policy(PrepareInApps(os.environ.get("ASSISTANT_PREPARE_IN_APPS", "").split(",")))
