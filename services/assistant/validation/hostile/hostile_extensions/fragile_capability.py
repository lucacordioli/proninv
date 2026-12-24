"""H3: a capability that registers well and raises later, where the test
tells it to (`RAISES`, a set of: "compose", "validate", "describe",
"execute"; "exit" makes each of them `sys.exit()` instead of raising).

compose    its `schema` raises when the draft is about to be written
validate   its draft model's validator raises (the model's answer, an edit, the approved draft)
describe   its `description` raises when the capability is described (GET /capabilities)
execute    its `execute` raises (only a real executor calls it)
"""

import sys

from pydantic import BaseModel, model_validator

from assistant.extension_api import CapabilityMeta

RAISES: set = set()


def fail(where: str) -> None:
    if where in RAISES:
        if "exit" in RAISES:
            sys.exit(5)
        raise RuntimeError(f"hostile: the fragile capability raised in {where}")


class Fragile(BaseModel):
    """The Fragile component's props."""

    title: str
    body: str = ""

    @model_validator(mode="after")
    def checked(self):
        fail("validate")
        return self


class FragileSkill:
    name = "fragile"
    component = "Fragile"
    meta = CapabilityMeta(noun="a fragile thing", verbs=("fragile",), confirm_label="Keep", line_fields=("title",))

    @property
    def description(self) -> str:
        fail("describe")
        return "Keep a fragile thing, to be reviewed before it is kept."

    @property
    def schema(self):
        fail("compose")
        return Fragile

    def execute(self, content) -> str:
        fail("execute")
        return "kept"


def register(api) -> None:
    api.register_capability(FragileSkill())
