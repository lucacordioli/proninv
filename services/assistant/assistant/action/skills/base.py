"""The **Mail · Calendar · Messaging** boxes, as one contract.

A skill is three things: a name the router can choose, a Pydantic schema
that *is* the UI component's props, and an `execute` that does the thing.

The schema doing double duty is the whole guardrail. FastAPI emits it in
the OpenAPI document, the console generates its TypeScript from that, and
the T2 slot-filling call is constrained to it -- so a hallucinated field
fails at the boundary rather than reaching the user. That is the direct
answer to the 08-20 failure: an agent given permission to send an email
"altered what had actually been said and added invented content", and
"moving the same task into code produced better results".

Adding a skill means adding a module and registering it (here, or from
outside the package through `assistant/extension_api.py`). Until 2026-11-15
this docstring said "nothing in the pipeline changes", and it was false: a
fifth skill had to edit thirteen existing files, because the reader's list
of kinds, the router's verbs, the cue words, slot filling's blanks and rules
and four field walkers each knew the skills by name. That knowledge is now
`CapabilityMeta`, declared by the skill and read from the registry by every
stage; what is still keyed on a field name or on the study is listed in
docs/architecture/services/assistant.md ("Not built").
"""

from __future__ import annotations

import dataclasses
import logging
import types
from datetime import date, datetime
from typing import Any, Mapping, Optional, Protocol, Type, Union, get_args, get_origin

from pydantic import BaseModel

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class CapabilityMeta:
    """What a skill knows about itself that a shared stage needs. Every field
    is optional: a skill that declares nothing is still routed by the model
    and filled from its schema."""

    # -- how the prompts name it ------------------------------------------------
    # "an email": the Card reviser's list of the kinds of draft.
    noun: str = ""
    # What a person asks to have made (the Request reader's "do"); `noun` when empty.
    asked_as: str = ""
    # The Request reader's `skill` line: "<name>" (<reader_gloss>).
    reader_gloss: str = ""
    # The Proactive reader's `skill` line; the name alone when empty.
    proactive_gloss: str = ""
    # What else counts as words about this draft, for the Card reviser
    # (", and so are words that ...").
    revise_hint: str = ""
    # Its place where a prompt lists the kinds of draft in a sentence, and
    # among the cue words. Lower first; a tie keeps the registration order.
    list_order: int = 100
    # -- how a request reaches it -----------------------------------------------
    # The Skill router's verb shortcuts, tried in `verb_order` (lower first):
    # calendar before email, so "invite mirna to ..." is an event.
    verbs: tuple[str, ...] = ()
    verb_order: int = 100
    # The Commitment detector's cue words: what makes spoken words a request.
    cues: tuple[str, ...] = ()
    # -- how its draft is filled and checked (action/slot_filling.py) -----------
    # Its sentence in rule 3 (the fields a draft has) and in rule 16 (what
    # each one is filled with), in `verb_order`.
    fill_fields: str = ""
    fill_every: str = ""
    # field -> the marked blank a required text field gets when nothing supports it.
    placeholders: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # Fields a sign-off, a label or the person's own sentence can land in.
    prose_fields: tuple[str, ...] = ()
    # Fields that hold who it goes to: checked against what was said and remembered.
    address_fields: tuple[str, ...] = ()
    # field -> what to tell the model when the draft leaves it empty.
    when_empty: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # The least reasoning effort its draft is written at ("medium"), or None.
    draft_effort: Optional[str] = None
    # -- what is shown and logged -----------------------------------------------
    # The fields that say which draft it is in one line (app `_card_line`).
    line_fields: tuple[str, ...] = ()
    # Field names that carry what was said: never written to the study log.
    content_keys: tuple[str, ...] = ()
    # -- how the app shows its draft (`presentation`, GET /capabilities) --------
    # What the card's primary button does, in the person's words ("Open in Mail").
    confirm_label: str = ""
    # The fields that lead the notification; `line_fields` when empty.
    head_fields: tuple[str, ...] = ()
    # field -> its label, where the key's own words are not it ({"url": "Link"}).
    # A field of a nested list's items is named "items.text", here and in `kinds`.
    labels: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # field -> how it is shown and edited (text, long, time, bool, list, email,
    # items), where the schema's type and `prose_fields` do not already say.
    kinds: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # The fields that read as one moment on the card:
    # {"label": "When", "start": ..., "end": ..., "all_day": ...}.
    when: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # -- who may approve its draft (pipeline/authorization.py, architecture v2) --
    # "user": only the person, whatever an authorization policy answers (the
    # default, and v1's rule for every capability); "policy": a registered
    # authorization policy may approve it after a veto window.
    authority: str = "user"

    def __post_init__(self) -> None:
        # A value of the wrong shape is refused where it is written, not found
        # later by a prompt or the router: `verbs=("pack")` is a string, and
        # every letter of it would be a verb shortcut.
        for f in dataclasses.fields(self):
            value, kind = getattr(self, f.name), str(f.type)
            if kind.startswith("Mapping"):
                ok = isinstance(value, Mapping) and all(isinstance(x, str) for kv in value.items() for x in kv)
            elif kind.startswith("tuple"):
                ok = isinstance(value, (tuple, list)) and all(isinstance(x, str) for x in value)
            elif kind == "int":
                ok = isinstance(value, int) and not isinstance(value, bool)
            else:
                ok = isinstance(value, str) or (value is None and kind.startswith("Optional"))
            if not ok:
                raise TypeError(f"CapabilityMeta.{f.name} is {kind}, not {value!r}")
        if self.authority not in ("user", "policy"):
            raise TypeError(f"CapabilityMeta.authority is 'user' or 'policy', not {self.authority!r}")


def meta_of(skill: Any) -> CapabilityMeta:
    return getattr(skill, "meta", None) or CapabilityMeta()


def _shown_as(annotation: Any) -> tuple[str, Any]:
    """How a schema type is shown, and the item model of a list of objects."""
    if get_origin(annotation) in (Union, types.UnionType):
        return _shown_as(next((a for a in get_args(annotation) if a is not type(None)), str))
    if get_origin(annotation) in (list, tuple):
        item = next(iter(get_args(annotation)), str)
        return ("items", item) if isinstance(item, type) and issubclass(item, BaseModel) else ("list", None)
    return {bool: "bool", datetime: "time", date: "time"}.get(annotation, "text"), None


def field_hints(schema: Type[BaseModel], meta: CapabilityMeta, prefix: str = "") -> list[dict[str, Any]]:
    """Each field of a draft as the app shows it: its key, label and kind, in
    the schema's order. The schema says most of it (a datetime is a time, a
    list of models is a nested list with the item's own fields), a prose field
    is long text, and the skill's `labels` and `kinds` say the rest."""
    hints = []
    for key, field in schema.model_fields.items():
        path = prefix + key
        kind, item = _shown_as(field.annotation)
        kind = meta.kinds.get(path, "long" if path in meta.prose_fields else kind)
        hint = {"key": key, "label": meta.labels.get(path) or key.replace("_", " ").capitalize(), "kind": kind}
        if kind == "items" and item is not None:
            hint["fields"] = field_hints(item, meta, path + ".")
        hints.append(hint)
    return hints


def presentation(skill: Any) -> dict[str, Any]:
    """The presentation contract of one capability: everything the app's card
    (apps/proninv/ui/card.js) or another view needs to show, edit and approve
    its draft without knowing the capability by name."""
    meta = meta_of(skill)
    return {"name": skill.name, "component": skill.component, "description": skill.description,
            "confirm": meta.confirm_label, "head": list(meta.head_fields or meta.line_fields),
            "when": dict(meta.when) or None, "fields": field_hints(skill.schema, meta)}


def is_nested(value: Any) -> bool:
    """A value that holds objects (a checklist's items) rather than a string,
    a number or a list of strings."""
    return isinstance(value, dict) or (isinstance(value, (list, tuple)) and any(isinstance(v, (dict, list, tuple)) for v in value))


def as_text(value: Any) -> str:
    """A draft's value as a person reads it: a list joined with commas, an
    object as its values with the flags that are set after them
    ({"text": "Tag the build", "done": True} -> "Tag the build (done)")."""
    if isinstance(value, dict):
        said = " ".join(as_text(v) for v in value.values() if not isinstance(v, bool) and v not in (None, "", [], {}))
        flags = [k for k, v in value.items() if v is True]
        return said + (f" ({', '.join(flags)})" if flags else "")
    if isinstance(value, (list, tuple)):
        return ", ".join(as_text(v) for v in value)
    return str(value)


def is_blank(value: Any) -> bool:
    """Nothing in it: None, an empty or blank string, a list or an object
    whose every value is blank (a flag is not content)."""
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return all(isinstance(v, bool) or is_blank(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(is_blank(v) for v in value)
    return value is None


class Skill(Protocol):
    name: str
    component: str
    description: str
    # Optional: a skill without it has an empty `CapabilityMeta`.
    meta: CapabilityMeta

    @property
    def schema(self) -> Type[BaseModel]:
        """The component's props. Slot filling fills exactly this."""
        ...

    def execute(self, content: BaseModel) -> str:
        """Runs the action. Only ever called after the confirm gate."""
        ...


class SkillRegistry:
    """The set of skills the router may choose between.

    Deliberately explicit rather than discovered: the router's choice is
    constrained to what is registered, so a model inventing a skill name
    fails to route rather than routing somewhere unexpected.
    """

    def __init__(self, skills: list[Skill]) -> None:
        self._skills: dict[str, Skill] = {}
        # Each skill's schema as read when it was registered: `of` is asked on
        # every draft, of any skill, and must not run another skill's code.
        self._schemas: dict[str, Any] = {}
        self._undescribed: set[str] = set()
        for skill in skills:
            self.register(skill)

    def register(self, skill: Skill) -> None:
        """Adds a skill, or refuses it: a name, a component or a verb
        shortcut another skill already has would make routing ambiguous."""
        for other in self._skills.values():
            for what, mine, theirs in (("name", skill.name, other.name), ("component", skill.component, other.component)):
                if mine == theirs:
                    raise ValueError(f"capability {skill.name!r}: the {what} {mine!r} is already registered (by {other.name!r})")
            shared = sorted(set(meta_of(skill).verbs) & set(meta_of(other).verbs))
            if shared:
                raise ValueError(f"capability {skill.name!r}: the verb shortcut {shared[0]!r} already routes to {other.name!r}")
        schema = skill.schema
        self._skills[skill.name], self._schemas[skill.name] = skill, schema

    def remove(self, name: str) -> None:
        """Takes a skill back out (an extension that failed after registering it)."""
        self._skills.pop(name, None)
        self._schemas.pop(name, None)

    def names(self) -> list[str]:
        return sorted(self._skills)

    def order(self) -> tuple[str, ...]:
        """The names as registered: the order a response schema lists them in."""
        return tuple(self._skills)

    def skills(self, order: Optional[str] = None) -> list[Any]:
        """The skills as registered, or by one of the metadata's orders
        ("verb_order", "list_order"; a tie keeps the registration order)."""
        found = list(self._skills.values())
        return sorted(found, key=lambda s: getattr(meta_of(s), order)) if order else found

    def of(self, draft: Any) -> Optional[CapabilityMeta]:
        """The metadata of the skill a draft (or its schema) belongs to;
        None when no registered skill fills that schema."""
        schema = draft if isinstance(draft, type) else type(draft)
        return next((meta_of(self._skills[name]) for name, known in self._schemas.items() if known is schema), None)

    def get(self, name: str) -> Any:
        return self._skills.get(name)

    def schema(self, name: str) -> Any:
        """A skill's schema as it was read when the skill was registered; None for a name not registered."""
        return self._schemas.get(name)

    def describe(self) -> list[dict[str, Any]]:
        """Every skill's `presentation`, as registered (`GET /capabilities`).
        A skill that raises while it describes itself is left out and said
        once in the log: the others are still described, and the app shows
        its drafts as plain fields."""
        described = []
        for name, skill in self._skills.items():
            try:
                described.append(presentation(skill))
            except Exception:
                if name not in self._undescribed:
                    self._undescribed.add(name)
                    logger.warning("capability %r failed while it described itself: left out of the description (logged once)", name, exc_info=True)
        return described

    def catalogue(self) -> str:
        """What the router's T1 prompt sees."""
        return "\n".join(f"- {skill.name}: {skill.description}" for skill in self._skills.values())

    def __len__(self) -> int:
        return len(self._skills)
