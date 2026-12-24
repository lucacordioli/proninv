"""The **Study log** box (study mode only; architecture.md section 12, "the
study"; not drawn on the recall or action diagram).

The user study of October 2026 compares three ways of getting the same
help -- a chat, the press, and unprompted offers -- on one Mac. What it
measures is interaction: what was pressed, what was offered, what was
confirmed, closed or asked again, and how long each took. This box writes
exactly that, one JSON line per event, to the file `ASSISTANT_STUDY_LOG`
names.

It keeps nothing of the participant. `event()` writes numbers, ids,
booleans and short labels the system itself produced; a string longer than
a label, or under a key that could carry what was said, is replaced by its
length. Audio, screen capture, transcripts and the session's memory are
deleted with the session folder (apps/proninv/scripts/study-session.sh).

The one piece of content kept is the assistant's own output
(2026-10-20): `card_shown()` writes the text of each card when it reaches the
screen, under `card_text` -- what the system wrote, from the scripted calls
and the template memory, so it can be read back and checked afterwards.

Off unless the variable is set: with study mode off the app has no log
file and every call here returns at once.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ..action.skills import BUILTIN
from ..action.skills.base import SkillRegistry, as_text, is_nested, meta_of

logger = logging.getLogger(__name__)

# The longest string kept as it is: a label ("revision", "EmailDraft", "the
# card already says what was asked"). Anything longer could be content.
LABEL_CHARS = 80
# Keys that would carry what was said or shown, whatever their length: the
# log's own, and the fields each skill says hold content (`CapabilityMeta.content_keys`).
def content_keys(registry: SkillRegistry) -> frozenset[str]:
    return frozenset({"text", "transcript", "request", "message", "content", "corrected", "note", "said"}
                     | {key for skill in registry.skills() for key in meta_of(skill).content_keys})


_CONTENT_KEYS = content_keys(BUILTIN)


class StudyLog:
    def __init__(self, path: Optional[str] = None, participant: str = "", condition: str = "",
                 clock: Optional[Callable[[], datetime]] = None) -> None:
        # create_app() adds its registry's skills' keys (`content_keys`).
        self.content_keys = _CONTENT_KEYS
        self.path = Path(path) if path else None
        self.participant = participant
        self.condition = condition
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._warned = False

    @classmethod
    def from_env(cls) -> "StudyLog":
        return cls(
            os.environ.get("ASSISTANT_STUDY_LOG", "").strip() or None,
            participant=os.environ.get("ASSISTANT_STUDY_PARTICIPANT", "").strip(),
            condition=os.environ.get("ASSISTANT_STUDY_CONDITION", "").strip(),
        )

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def _row(self, name: str, fields: dict[str, Any]) -> dict[str, Any]:
        row: dict[str, Any] = {"at": self._clock().isoformat(timespec="milliseconds"), "participant": self.participant,
                               "condition": self.condition, "event": name}
        for key, value in fields.items():
            if value is None:
                continue
            if isinstance(value, str):
                if key in self.content_keys or len(value) > LABEL_CHARS:
                    row[f"{key}_chars"] = len(value)
                else:
                    row[key] = value
            elif isinstance(value, (bool, int, float)):
                row[key] = value
            else:
                # Lists and objects are counted, never written.
                row[f"{key}_count"] = len(value) if hasattr(value, "__len__") else 1
        return row

    def _write(self, row: dict[str, Any]) -> None:
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            # A log that cannot be written must not fail a press; said once.
            if not self._warned:
                self._warned = True
                logger.warning("StudyLog: cannot write %s: %s", self.path, exc)

    def event(self, name: str, **fields: Any) -> Optional[dict[str, Any]]:
        """One line. Returns what was written (for tests), or None when off."""
        if self.path is None:
            return None
        row = self._row(name, fields)
        self._write(row)
        return row

    def card_shown(self, card_id: str, text: str, **fields: Any) -> Optional[dict[str, Any]]:
        """The text of a card the assistant showed (2026-10-20): the system's
        output, written as it is -- the only content this log keeps. The other
        fields go through the usual rules. One line, written once."""
        if self.path is None:
            return None
        row = {**self._row("card_text", {"card_id": card_id, **fields}), "card_text": text}
        self._write(row)
        return row

    def card(self, name: str, surfaceable: Any, **fields: Any) -> Optional[dict[str, Any]]:
        """An event about one card: its id, kind and component, no content."""
        if surfaceable is None:
            return self.event(name, **fields)
        get = (lambda k: surfaceable.get(k)) if isinstance(surfaceable, dict) else (lambda k: getattr(surfaceable, k, None))
        return self.event(name, card_id=str(get("id") or ""), kind=get("kind"), component=get("component"), **fields)


def card_text_of(card: Any) -> str:
    """What a card says, as plain text (2026-10-20): a recall card's answer;
    an action card's fields (To, Subject, Title, ...) one per line, a list
    of objects one line per item under its field, then its body. Pure."""
    get = (lambda k: card.get(k)) if isinstance(card, dict) else (lambda k: getattr(card, k, None))
    text = get("text")
    if isinstance(text, str) and text.strip():
        return text
    content = get("content")
    if not isinstance(content, dict):
        return ""
    lines = []
    for key, value in content.items():
        if key == "body" or value in (None, "", [], {}):
            continue
        if is_nested(value):
            lines += [f"{key}:"] + [f"- {as_text(v)}" for v in (value if isinstance(value, list) else [value])]
            continue
        shown = ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)
        lines.append(f"{key}: {shown}")
    body = content.get("body")
    if isinstance(body, str) and body.strip():
        lines += ["", body]
    return "\n".join(lines)
