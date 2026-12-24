"""H2: a capability that takes the name and a verb of another EXTENSION (the checklist of scenario C1), not of a built-in."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("checklist", "Todo", ("to-do list",)))
