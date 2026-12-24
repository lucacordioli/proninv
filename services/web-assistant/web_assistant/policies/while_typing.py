"""The **While typing** initiative policy (scenario W-P1 of
services/web-assistant/web_validation/SCENARIOS.md): an *initiative policy* of the
architectural model (the architectural model figure of the paper, extension point
"initiative policies"), asked by the core's queue like the policies of
ProNInv's *Queue + pause gate* box (architecture.md section 8).

Nothing unasked is shown while the person types in a field of the page. The
host script reports `typing` (`POST /initiative/signals`). The card is kept
past its lifetime and shown as it was made when the typing stops, or at once
when the key is pressed. What the person asked for is never held: that is the
core's rule.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

from assistant.extension_api import Decision, InitiativeContext


class WhileTyping:
    name = "while_typing"

    def decide(self, ctx: InitiativeContext) -> Decision:
        if ctx.signals.get("typing") is True:
            return Decision.hold("the person is typing", keep_alive=True, key_releasable=True)
        return Decision.passes()


def register(api) -> None:
    api.register_policy(WhileTyping())
