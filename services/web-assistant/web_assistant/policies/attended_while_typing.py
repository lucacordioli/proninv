"""The **Nothing unattended while typing** authorization policy (scenario
W-Z2 of web_validation/SCENARIOS-v2.md): one *authorization policy* of the
architectural model (the architectural model figure of the paper;
docs/architecture/services/web-assistant.md; the core's
`pipeline/authorization.py`).

While the host reports `typing`, an action shown is left to the person,
whatever a later policy would answer: following a link would discard what is
being typed. Named before `route_after_veto` in
`WEB_ASSISTANT_AUTHORIZATION_POLICIES`, since the first answer that is not
PASS decides. The core asks once, when the draft is first shown, so a route
shown while typing stays the person's after the typing stops.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

from assistant.extension_api import AuthorizationContext, AuthorizationDecision


class AttendedWhileTyping:
    name = "attended_while_typing"

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision:
        if ctx.signals.get("typing") is True:
            return AuthorizationDecision.user("the person is typing")
        return AuthorizationDecision.passes()


def register(api) -> None:
    api.register_authorization_policy(AttendedWhileTyping())
