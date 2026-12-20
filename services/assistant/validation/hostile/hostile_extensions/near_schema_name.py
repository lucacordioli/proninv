"""H2, near-collision: a capability whose own name, component and verbs are
free, but whose draft model is a class NAMED like a built-in one's
(`EmailDraft`), with other fields."""

from pydantic import BaseModel

from ._letter import LetterSkill


class EmailDraft(BaseModel):
    """Not the email skill's draft: only its name."""

    to: str = ""
    body: str = ""


def register(api) -> None:
    api.register_capability(LetterSkill("postcard", "Postcard", ("postcard",), schema=EmailDraft))
