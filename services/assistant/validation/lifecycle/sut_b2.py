"""The driver of architecture v2 with an authorization policy (b2): the b1
driver (`sut_b1.py`) in an app that loaded the policy below, so that rule I8
can be observed (validation/SCENARIOS-v2.md). `--sut=b2` selects it; the
rules (rules.py) and the machine (test_lifecycle_machine.py) run on it
unchanged, with one operation more:

    veto_window_passes()    the clock moves past the policy's veto window
                            and the queue is read (GET /queue decides the
                            policy approvals that are due: the tick thread
                            is off, ASSISTANT_AUTHORIZATION_TICK_SECONDS=0)

The policy is defined here and registered through `assistant.extension_api`
(this module is its own extension, as in test_policy_held.py): it approves
every proposal it is asked about after `WINDOW` seconds. The core asks it
only about capabilities whose authority is "policy" (notes); an email waits
for the person.

Every other operation is b1's. The window is shorter than a card's lifetime
(300 s), so `expire()` moves past both and the core finds the card expired
before it decides the approval (I6).
"""

from __future__ import annotations

from typing import Optional

from assistant.extension_api import AuthorizationDecision

from .driver import NATIVE, Observation, Step
from .sut_b0 import _environment
from .sut_b1 import B1Driver

POLICY = "val_after_veto"
WINDOW = 30.0


class AfterVeto:
    name = POLICY

    def decide(self, ctx) -> AuthorizationDecision:
        return AuthorizationDecision.auto_after(WINDOW, "the lifecycle driver's policy")


def register(api) -> None:
    api.register_authorization_policy(AfterVeto())


class B2Driver(B1Driver):
    veto_window: Optional[float] = WINDOW

    def __init__(self, release_by: str = "policy") -> None:
        with _environment({"ASSISTANT_EXTENSIONS": __name__, "ASSISTANT_AUTHORIZATION_POLICIES": POLICY,
                           "ASSISTANT_AUTHORIZATION_TICK_SECONDS": "0"}):
            super().__init__(release_by)
        loaded = self._http().get("/extensions").json()
        assert [row["status"] for row in loaded["extensions"]] == ["loaded"] and not loaded["left_out"], loaded
        assert self.app.state.authorization.names() == [POLICY]

    def observe(self, outcomes: bool = True) -> Observation:
        seen = super().observe(outcomes)
        seen.veto_window = WINDOW
        return seen

    def veto_window_passes(self) -> Step:
        def body(step: Step) -> None:
            self.clock.advance(WINDOW + 1.0)
            step.data["seconds"] = WINDOW + 1.0
            step.support = NATIVE

        return self._step("veto_window_passes", {}, body)
