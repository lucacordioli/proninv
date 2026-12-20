"""The **Hold for the key** initiative policy (used by scenario R1 and
composition X3 of `validation/SCENARIOS-v2.md`): one policy of the
*Queue + pause gate* box (assistant-architecture.svg; architecture.md
section 8).

Nothing unasked is shown: every card the assistant prepared by itself waits,
alive, until the key brings it up (`key_releasable`), as it was made, with no
model call. With a preparation policy that prepares ahead this is Press: help
prepared in advance whose moment the person chooses. Switched on and off while
the assistant runs with `POST /initiative/policies` (R1).

No setting.
"""

from __future__ import annotations

from assistant.extension_api import Decision, InitiativeContext


class HoldForKey:
    name = "hold_for_key"

    def decide(self, ctx: InitiativeContext) -> Decision:
        return Decision.hold("help waits for the key", keep_alive=True, key_releasable=True)


def register(api) -> None:
    api.register_policy(HoldForKey(), before="study_hold")
