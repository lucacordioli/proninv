"""What the colliding capabilities of H2 share: a small, well-formed draft (a
letter) and a skill made around it with the name, component and verbs a
module asks for. Everything about it is valid except what collides."""

from pydantic import BaseModel, Field

from assistant.extension_api import CapabilityMeta


class Letter(BaseModel):
    """The Letter component's props."""

    to: str = Field(default="", description="Who the letter is for.")
    body: str = Field(default="", description="What it says.")


class LetterSkill:
    description = "Write a letter on paper, to be reviewed before it is printed."

    def __init__(self, name: str, component: str, verbs: tuple, verb_order: int = 100, schema=Letter) -> None:
        self.name, self.component, self._schema = name, component, schema
        self.meta = CapabilityMeta(noun="a letter", verbs=verbs, verb_order=verb_order, confirm_label="Print", line_fields=("to",))
        self.executed: list = []

    @property
    def schema(self):
        return self._schema

    def execute(self, content) -> str:
        self.executed.append(content)
        return "printed"
