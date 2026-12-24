"""H3: registers a capability, a policy and an answer decorator, then raises
in `register`: what it registered must not stay."""

from assistant.extension_api import Decision

from ._letter import LetterSkill


class HalfPolicy:
    name = "half_policy"

    def decide(self, ctx):
        return Decision.hold("registered by a module that failed", keep_alive=True)


def shout(intent, ranked, card):
    return card.model_copy(update={"text": card.text.upper()})


def register(api) -> None:
    api.register_capability(LetterSkill("half", "Half", ("half",)))
    api.register_policy(HalfPolicy(), before="study_hold")
    api.register_answer_decorator(shout)
    raise RuntimeError("hostile: raised in register, after registering")
