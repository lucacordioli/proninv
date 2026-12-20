"""The **Page settled** initiative policy (scenario W-P2 of
services/web-assistant/web_validation/SCENARIOS.md): an *initiative policy* of the
architectural model (the architectural model figure of the paper, extension point
"initiative policies"), asked by the core's queue like the policies of
ProNInv's *Queue + pause gate* box (architecture.md section 8).

Nothing unasked is shown until the page has stopped changing for
`WEB_ASSISTANT_SETTLED_SECONDS` (default 2). It reads the core's own signal
`quiet_seconds`: in ProNInv the seconds since the talk last changed, here the
seconds since what is read on the page last changed, because the web instance
hands the core the page's text where ProNInv hands it the transcript.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

import os

from assistant.extension_api import Decision, InitiativeContext


class PageSettled:
    name = "page_settled"

    def __init__(self, seconds: float = 2.0) -> None:
        self.seconds = seconds

    def decide(self, ctx: InitiativeContext) -> Decision:
        quiet = ctx.signals.get("quiet_seconds")
        if isinstance(quiet, (int, float)) and quiet < self.seconds:
            return Decision.hold("the page is still changing", keep_alive=True)
        return Decision.passes()


def register(api) -> None:
    api.register_policy(PageSettled(float(os.environ.get("WEB_ASSISTANT_SETTLED_SECONDS", "2") or 2)))
