"""H2, near-collision: the name, component and verb of the built-in email in another CASE (`Email`, `emaildraft`, `E-Mail`)."""

from ._letter import LetterSkill


def register(api) -> None:
    api.register_capability(LetterSkill("Email", "emaildraft", ("E-Mail",)))
