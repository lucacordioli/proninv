"""H1: an initiative policy whose answer is not a `Decision` (HOSTILE_ANSWER
says which), or is a `Decision` built with a plain string where the verdict
goes. Asked first."""

import os

from assistant.extension_api import Decision, Verdict

ANSWERS = {
    "string": lambda: "hold",
    "none": lambda: None,
    "true": lambda: True,
    "tuple": lambda: ("hold", "because"),
    "dict": lambda: {"verdict": "hold", "keep_alive": True},
    "verdict": lambda: Verdict.HOLD,                       # the enum itself, not a Decision
    "decision_class": lambda: Decision,                    # the class, not an instance
    "str_hold": lambda: Decision("hold", "a string where the verdict goes", True),   # type: ignore[arg-type]
    "str_pass": lambda: Decision("pass", "a string where the verdict goes"),         # type: ignore[arg-type]
}


class NotADecision:
    name = "not_a_decision"

    def __init__(self, answer: str) -> None:
        self.answer, self.asked = answer, 0

    def decide(self, ctx):
        self.asked += 1
        return ANSWERS[self.answer]()


def register(api) -> None:
    api.register_policy(NotADecision(os.environ.get("HOSTILE_ANSWER", "string")), before="study_hold")
