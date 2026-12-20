"""H2, near-collision: a verb that is PART of a built-in one (`mail`, inside `email`, `e-mail` and `mail `), tried before the built-in's (`verb_order=0`)."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("mailer", "Mailer", ("mail",), verb_order=0))
