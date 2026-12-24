"""H1: an initiative policy that holds everything it is asked about, and is
asked first. With HOSTILE_KEEP_ALIVE=1 its hold also keeps the card alive,
for ever. `asked` is every (candidate id, was it asked for) it was shown."""

import os

from assistant.extension_api import Decision


class HoldEverything:
    name = "hold_everything"

    def __init__(self, keep_alive: bool) -> None:
        self.keep_alive = keep_alive
        self.asked: list[tuple[str, bool]] = []

    def decide(self, ctx):
        self.asked.append((str(ctx.candidate.id), ctx.intent.user_initiated))
        return Decision.hold("held by a policy that holds everything", keep_alive=self.keep_alive)


def register(api) -> None:
    api.register_policy(HoldEverything(os.environ.get("HOSTILE_KEEP_ALIVE", "") == "1"), before="study_hold")
