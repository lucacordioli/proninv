"""H2, near-collision: the built-in email's name and verb with a SPACE after them (`email `, `email `); the built-in's own verbs are `email`, `e-mail` and `mail `."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("email ", "EmailDraft ", ("email ",)))
