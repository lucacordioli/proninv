"""H2: a capability with the NAME of a built-in one (`email`); its component and verbs are its own."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("email", "Letter", ("letter",)))
