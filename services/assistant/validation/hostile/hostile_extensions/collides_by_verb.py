"""H2: a capability with a VERB of a built-in one (`e-mail` routes to email); its name and component are its own."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("letter", "Letter", ("letter", "e-mail")))
