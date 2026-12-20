"""H2: a capability with the COMPONENT of a built-in one (`EmailDraft`); its name and verbs are its own."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("letter", "EmailDraft", ("letter",)))
