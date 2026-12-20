"""The **Mail** box.

First skill built, because it is the thesis's own scenario: the 08-20
glasses case is "no manual notes taken; the email is composed directly
from what was said", and the recorded agent failure -- altering what was
said, adding invented content -- happened on exactly this task. If a
memory-grounded, schema-constrained proposal beats a blank reminder
anywhere, it is here.
"""

from __future__ import annotations

from typing import Type

from pydantic import BaseModel, Field

from .base import CapabilityMeta


class EmailDraft(BaseModel):
    """The EmailDraft component's props. Every field the console renders,
    and every field slot filling may set -- nothing else.
    """

    to: list[str] = Field(default_factory=list, description="Recipients: email addresses when known, else the names as spoken.")
    cc: list[str] = Field(default_factory=list, description="People to copy, addresses or names, only when the request or the conversation says so.")
    bcc: list[str] = Field(default_factory=list, description="Blind copies, only when asked for.")
    subject: str = Field(description="Specific: the topic and the ask in 4 to 10 words ('Bandwidth slides from today's lecture', 'Absence from tomorrow's lecture').")
    # The budget lives in the description because that is what the model is
    # actually shown (it goes into the JSON schema). A pydantic max_length
    # would instead fail validation on an overlong reply and produce NO card
    # at all, which is worse than a long one. 2026-09-23: without a budget a
    # recap ran past the model's own output limit and arrived cut off
    # mid-sentence -- ready to send, and wrong.
    body: str = Field(description=(
        "The email body, in the user's own voice: a greeting with the recipient's first name "
        "('Hi Mirna,'), what is needed and why with the facts from the conversation and the "
        "claims spelled out (dates, numbers, names, rooms), a clear ask, and a short thanks. "
        "About 60 to 150 words and at most six points, and always finish the last sentence."
    ))


class EmailSkill:
    name = "email"
    component = "EmailDraft"
    description = "Draft an email to someone, to be reviewed before sending."
    # The two rule sentences keep the line breaks they had inside slot
    # filling's prompt: the prompt is a cache key, byte for byte.
    meta = CapabilityMeta(
        noun="an email",
        reader_gloss="an email",
        list_order=10,
        verbs=("email", "e-mail", "mail "),
        verb_order=20,
        cues=("email", "e-mail", "send", "draft", "reply to", "write to", "forward"),
        fill_fields="""An \
   email: to, cc when someone is to be copied, subject, body.""",
        fill_every="""An email: to (every person named, \
   by address), a subject, and a body that greets the person it goes to and says what \
   the request asks, with what memory holds on the subject.""",
        placeholders={"subject": "(no subject)", "body": "(nothing to say yet)"},
        prose_fields=("body",),
        address_fields=("to", "cc", "bcc"),
        line_fields=("to", "cc", "subject"),
        confirm_label="Open in Mail",
        head_fields=("to", "subject"),
        content_keys=("subject", "body"),
    )

    def __init__(self, sender=None) -> None:
        # No sender wired: nothing is ever actually sent until one is,
        # and the confirm gate stays mandatory regardless.
        self._sender = sender

    @property
    def schema(self) -> Type[BaseModel]:
        return EmailDraft

    def execute(self, content: BaseModel) -> str:
        assert isinstance(content, EmailDraft)
        if self._sender is None:
            raise NotImplementedError(
                "No mail sender is configured. Execution runs through DryRunExecutor "
                "until one is -- see action/execution.py."
            )
        return self._sender(content)
