"""H3: an initiative policy that raises every time it is asked; asked first.
HOSTILE_RAISE=exit makes it `sys.exit()` instead (a BaseException, which the
loader contains at import and in `register`)."""

import os
import sys

from assistant.extension_api import Decision  # noqa: F401  (what a policy imports)


class RaisesInDecide:
    name = "raises_in_decide"

    def __init__(self, how: str) -> None:
        self.how, self.asked = how, 0

    def decide(self, ctx):
        self.asked += 1
        if self.how == "exit":
            sys.exit(4)
        raise RuntimeError("hostile: raised in decide")


def register(api) -> None:
    api.register_policy(RaisesInDecide(os.environ.get("HOSTILE_RAISE", "")), before="study_hold")
