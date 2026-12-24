"""The **After the meeting** initiative policy (scenario P2 of
`validation/SCENARIOS.md`): one policy of the *Queue + pause gate* box
(assistant-architecture.svg; architecture.md section 8, "one at a time").

While a call is in progress nothing unasked is shown. The cards are made as
the call goes, kept past their lifetime, and come out when it ends, in the
order they were made, one at a time, as they were made. A key press during
the call stays what it is, a new request: it does not bring a held card up.

**The call is a host signal**, `call_active` (JSON `true` while a call is
on), reported with `POST /initiative/signals`: the core has no signal for it
(its `study_hold` is the study's scripted call, its `app_name` the app in
front, which changes when the person looks something up during the call).
`extensions/host/report-call.sh` is a reporter for the Mac. Nothing reported:
no call known, nothing held.

No settings. Asked before the built-in pause (`before="pause"`): during a
call somebody is nearly always talking, the pause would answer first, and its
hold does not keep a card alive.
"""

from __future__ import annotations

from assistant.extension_api import Decision, InitiativeContext


class AfterMeeting:
    name = "after_meeting"

    def decide(self, ctx: InitiativeContext) -> Decision:
        if ctx.signals.get("call_active") is True:
            return Decision.hold("a call is in progress", keep_alive=True)
        return Decision.passes()


def register(api) -> None:
    api.register_policy(AfterMeeting(), before="pause")
