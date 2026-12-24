from .base import CapabilityMeta, Skill, SkillRegistry
from .calendar import CalendarEvent, CalendarSkill
from .email import EmailDraft, EmailSkill
from .messaging import MessagingSkill, Message
from .notes import Note, NotesSkill


def builtin_skills() -> list[Skill]:
    """The skills the daemon starts with, in the order their names are
    listed to the model. A skill inside the package is registered here; one
    outside it through `assistant/extension_api.py`."""
    return [EmailSkill(), CalendarSkill(), MessagingSkill(), NotesSkill()]


# What a stage built without a registry (a test, a script) reads. Never
# added to: `app.default_registry()` makes a new registry each time.
BUILTIN = SkillRegistry(builtin_skills())

__all__ = [
    "BUILTIN",
    "builtin_skills",
    "CapabilityMeta",
    "Skill",
    "SkillRegistry",
    "EmailSkill",
    "EmailDraft",
    "CalendarSkill",
    "CalendarEvent",
    "MessagingSkill",
    "Message",
    "NotesSkill",
    "Note",
]
