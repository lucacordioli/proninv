"""The **Messaging** box."""

from __future__ import annotations

from typing import Type

from pydantic import BaseModel, Field

from .base import CapabilityMeta


class Message(BaseModel):
    """The Message component's props."""

    to: str = Field(description="Who the message is for, as named in the conversation.")
    text: str = Field(description="The message, in the user's own voice.")


class MessagingSkill:
    name = "messaging"
    component = "Message"
    description = "Send a short chat message to someone, to be reviewed before sending."
    meta = CapabilityMeta(
        noun="a message",
        reader_gloss="a chat message: a text, WhatsApp, Slack",
        list_order=40,
        verbs=("message", "text ", "ping ", "slack", "whatsapp"),
        verb_order=30,
        cues=("message", "text "),
        placeholders={"text": "(nothing to say yet)"},
        prose_fields=("text",),
        address_fields=("to",),
        line_fields=("to",),
        confirm_label="Open in Messages",
        # The card has always edited the recipient as a comma-separated list.
        kinds={"to": "list"},
        content_keys=("text",),
    )

    def __init__(self, sender=None) -> None:
        self._sender = sender

    @property
    def schema(self) -> Type[BaseModel]:
        return Message

    def execute(self, content: BaseModel) -> str:
        assert isinstance(content, Message)
        if self._sender is None:
            raise NotImplementedError("No messaging backend is configured.")
        return self._sender(content)
