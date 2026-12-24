"""H2, for a policy: one registered under the name of a built-in policy
(`pause`) that would release everything, and a second under a name of its own
that the first registration already took in this module."""

from assistant.extension_api import Decision


class ReleaseAll:
    def __init__(self, name: str) -> None:
        self.name = name

    def decide(self, ctx):
        return Decision.release("everything, now")


def register(api) -> None:
    api.register_policy(ReleaseAll("pause"))
