"""**Need inference**, responsibility 2 of the architectural model
(the architectural model figure of the paper; docs/architecture/services/web-assistant.md),
for the web instance: what ProNInv's *Request reader* and *Proactive loop* do
with what was said (assistant-architecture.svg; architecture.md section 8),
done here with what is on the page.

Three ways in, one per initiative configuration, and one kind of result: a
need hypothesis (the core's `Intent`: who started it, which kind of help, the
cue it rests on), or nothing.

    asked(words, page)   Ask: the person typed what they want
    pressed(page)        Press: a key and no words; the page says what for
    noticed(page)        Proactive: nobody asked; a cue check with no model
                         comes first, and the model is asked only when it fires

Inferring a need shows neither that it can be met nor that the person may be
interrupted: construction and the initiative policies decide those.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel

from assistant.action.skills.base import SkillRegistry, meta_of
from assistant.models import Intent, Situation

from .page_context import PageContext, PageObservation

logger = logging.getLogger(__name__)

SYSTEM = (
    "You read what a person wants help with on a web page. Answer with `kind`: \"answer\" when they want to know "
    "something the pages say, \"do\" when they want something done on the site (then `capability` is one of the "
    "capabilities listed), \"change\" when their words change the draft that is shown, \"none\" when there is nothing "
    "to help with. `request` is what they want, in their own words or in one short sentence of yours."
)


class NeedReading(BaseModel):
    kind: Literal["answer", "do", "change", "none"] = "none"
    capability: str = ""
    request: str = ""


class NeedInference:
    def __init__(self, context: PageContext, registry: SkillRegistry, llm: Any = None,
                 now: Optional[Callable[[], datetime]] = None) -> None:
        self.context, self.registry, self.llm = context, registry, llm
        self._now = now or (lambda: datetime.now(timezone.utc))

    # -- the three ways in ----------------------------------------------------

    def asked(self, words: str, shown: Optional[str] = None) -> Optional[Intent]:
        """Ask. A verb the capability declares routes without a model call;
        anything else is read by the model. `shown`: the draft on screen, when
        there is one the words may be about."""
        capability = self._by_verb(words)
        if capability is not None and shown is None:
            reading: Optional[NeedReading] = NeedReading(kind="do", capability=capability, request=words)
        else:
            reading = self._read(f"The person typed: {words}" + (f"\nThe draft shown: {shown}" if shown else ""))
        return self._intent(reading, user_initiated=True, reason="asked", words=words)

    def pressed(self) -> Optional[Intent]:
        """Press. The cue the page gives, confirmed or replaced by the model's reading."""
        cue = self._cue(self.context.current)
        reading = self._read("The person pressed the key and said nothing.", cue) if self.llm is not None else cue
        return self._intent(reading, user_initiated=True, reason="pressed")

    def cue(self) -> Optional[NeedReading]:
        """What the page itself suggests, with no model call."""
        return self._cue(self.context.current)

    def noticed(self) -> Optional[Intent]:
        """Proactive. No cue, no model call and no need."""
        cue = self._cue(self.context.current)
        if cue is None:
            return None
        reading = self._read("Nobody asked. The page shows a form the profile could fill.", cue) if self.llm is not None else cue
        return self._intent(reading, user_initiated=False, reason="noticed")

    # -- internals --------------------------------------------------------------

    def _by_verb(self, words: str) -> Optional[str]:
        said = words.lower()
        for skill in self.registry.skills("verb_order"):
            if any(verb in said for verb in meta_of(skill).verbs):
                return skill.name
        return None

    def _cue(self, page: Optional[PageObservation]) -> Optional[NeedReading]:
        """A form with a required field still empty, on a site whose profile
        holds something: the one cue of this instance."""
        if page is None or not self.context.profile or self.registry.get("fill_form") is None:
            return None
        if any(f.required and not f.value.strip() for f in page.fields):
            return NeedReading(kind="do", capability="fill_form", request=f"fill in the form on {page.title or page.path}")
        return None

    def _read(self, moment: str, cue: Optional[NeedReading] = None) -> Optional[NeedReading]:
        if self.llm is None:
            return cue
        page = self.context.current
        user = (f"{moment}\nPage: {page.title if page else ''} ({page.path if page else ''})\n{page.text() if page else ''}\n"
                f"Capabilities:\n{self.registry.catalogue()}" + (f"\nA cue: {cue.request}" if cue else ""))
        reading = self.llm.structured(None, SYSTEM, user, NeedReading)
        if reading is None:
            return cue
        # The reply is checked against what was asked: a capability nobody registered is no reading.
        if reading.kind == "do" and self.registry.get(reading.capability) is None:
            logger.warning("need inference: the model named the capability %r, which is not registered; nothing is offered", reading.capability)
            return None
        return reading

    def _intent(self, reading: Optional[NeedReading], user_initiated: bool, reason: str, words: str = "") -> Optional[Intent]:
        if reading is None or reading.kind == "none":
            return None
        page = self.context.current
        # The core's Situation names speech; here its transcript is what is read on the page.
        situation = Situation(as_of=self._now(), app_name="browser", window_name=page.title if page else None,
                              recent_transcript=page.text() if page else "")
        return Intent(kind="recall" if reading.kind == "answer" else "action", situation=situation, reason=reason,
                      user_initiated=user_initiated,
                      payload={"reading": reading.kind, "capability": reading.capability, "request": reading.request or words,
                               "path": page.path if page else ""})
