"""The **Follow a route after a veto window** authorization policy (scenario
W-Z1 of web_validation/SCENARIOS-v2.md): one *authorization policy* of the
architectural model, the extension point that decides who authorizes an
action's effects (the architectural model figure of the paper;
docs/architecture/services/web-assistant.md; the core's
`pipeline/authorization.py`).

A route follows links inside the site and submits nothing. This policy
approves one when the person has neither rejected nor changed it within a
window after it was shown; the page then follows it once. A filled form is
never its business: `fill_form` declares that only the person may authorize
it, and the core does not ask a policy about such a capability.

Setting, read in `register`:

- `WEB_ASSISTANT_ROUTE_VETO_SECONDS`: the window (default 10). A value that
  is not a number from 0 up raises, so the core leaves the policy out.

Imports from the core only `assistant.extension_api`, like every extension.
"""

from __future__ import annotations

import os

from assistant.extension_api import AuthorizationContext, AuthorizationDecision


class RouteAfterVeto:
    name = "route_after_veto"

    def __init__(self, seconds: float = 10.0) -> None:
        if not seconds >= 0:
            raise ValueError(f"the veto window is a number of seconds from 0 up, not {seconds!r}")
        self.seconds = seconds

    def decide(self, ctx: AuthorizationContext) -> AuthorizationDecision:
        if ctx.skill != "navigate":
            return AuthorizationDecision.passes()
        return AuthorizationDecision.auto_after(self.seconds, "links inside the site: followed unless the person objects")


def register(api) -> None:
    raw = os.environ.get("WEB_ASSISTANT_ROUTE_VETO_SECONDS", "").strip()
    api.register_authorization_policy(RouteAfterVeto(float(raw) if raw else 10.0))
