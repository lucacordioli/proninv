"""The **No unattended execution during a call** authorization policy
(scenario Z2 of `validation/SCENARIOS-v2.md`, held-out): one policy of the
*Confirm-first* box (assistant-architecture.svg; architecture.md section 9;
architecture v2).

While the host reports a call (`call_active`, posted to
`POST /initiative/signals` by the reporter in `extensions/host/`), every
proposal waits for the person, whatever a later policy would answer: it is
asked first and answers USER. Outside a call it passes, and the policies
after it decide (`notes_after_veto`, for instance). Study participants did
not want unprompted help during meetings, least of all while sharing the
screen; actions visible to others want confirmation (Pochampally et al.).

No setting. Switched on before the policy it restricts:
`ASSISTANT_AUTHORIZATION_POLICIES=not_during_call,notes_after_veto`.
"""

from __future__ import annotations

from assistant.extension_api import AuthorizationContext, AuthorizationDecision


class NotDuringCall:
    name = "not_during_call"

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision:
        if ctx.signals.get("call_active"):
            return AuthorizationDecision.user("a call is on: the person decides")
        return AuthorizationDecision.passes()


def register(api) -> None:
    api.register_authorization_policy(NotDuringCall())
