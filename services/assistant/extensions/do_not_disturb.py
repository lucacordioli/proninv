"""The **Do not disturb** initiative policy (scenario P4 of
`validation/SCENARIOS.md`): one policy of the *Queue + pause gate* box
(assistant-architecture.svg; architecture.md section 8, "one at a time").

While the system's do-not-disturb state is on nothing unasked is shown. The
cards are still made, kept past their lifetime, and come out when it goes
off, in the order they were made, as they were made. A key press stays what
it is, a new request, answered at once: it does not bring a held card up.

**The state is a host signal**, `do_not_disturb` (JSON `true` while it is
on), reported with `POST /initiative/signals`: the assistant runs in a
container and cannot see the Mac's Focus. `extensions/host/report-do-not-disturb.sh`
is a reporter for the Mac. Nothing reported, or anything but `true`: nothing
held.

No settings. Asked before the built-in pause (`before="pause"`): while
someone is talking the pause would answer first, and its hold does not keep a
card alive.
"""

from __future__ import annotations

from assistant.extension_api import Decision, InitiativeContext


class DoNotDisturb:
    name = "do_not_disturb"

    def decide(self, ctx: InitiativeContext) -> Decision:
        if ctx.signals.get("do_not_disturb") is True:
            return Decision.hold("do not disturb is on", keep_alive=True)
        return Decision.passes()


def register(api) -> None:
    api.register_policy(DoNotDisturb(), before="pause")
