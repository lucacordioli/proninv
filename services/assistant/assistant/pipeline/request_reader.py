"""The **Request reader** box (press-flow, both heads; architecture.md
section 9, "the explicit trigger"): what the person asked for, read from
the WHOLE minute before the press.

Until 2026-09-28 the press decided "something to do, or a question?" with
a keyword test on ONE line -- the person's latest line that looked like a
request. Speech recognition cuts audio into 10 s chunks, so one sentence
arrives as several lines, and at 20:01 the request "… to selman.kara at
acmetech.com.tr and it is about Heron deployment to / the nord bank so
create it" was judged on its second half alone: no cue word, recall,
"nothing in memory matched". Requirement: "decide with the last 1m".

So one model call reads every line of the minute, in order, labelled by
who said it (`you:` the person's microphone, `heard:` everything else), and
returns what the person wants now and the request as one sentence in their
own words. The labels are what keep a lecturer's "I'll email you the
slides" from becoming a draft -- not a one-line cut.

Checked against what was asked (AGENTS.md): a reading whose request shares
too few words with the minute is taken as invented and refused, and the
caller falls back (see `app._route_by_words`).
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import re
import time
import unicodedata
from typing import Literal, Optional

from pydantic import BaseModel, create_model

from ..action.skills import BUILTIN
from ..action.skills.base import SkillRegistry, meta_of
from .llm_tiers import LLMTiers

logger = logging.getLogger(__name__)

# `{asked}` and `{skills}` are filled from the registry (`reader_prompt`): each
# skill says how it is asked for and what its name means.
READER_PROMPT_TEMPLATE = """You read the last minute of speech around a person who just pressed their \
assistant's button, and say what they want from the assistant now.

Lines starting "you:" are the person's own microphone. Lines starting "heard:" are other \
audio (a lecturer, a call, a video) and are never the person's request, though they can \
give it context. Other labels are speakers the recognizer could not place. Speech \
recognition cuts speech into lines at arbitrary points and mishears words: read the \
person's lines together as one continuous stream of speech.

kind:
- "do": they want something made or sent -- {asked}. An email address or a person named together with \
create / send / invite / make / set up / write counts.
- "summary": they want a summary of their own activity over a span of time (today, \
yesterday, this morning, last week, ...).
- "change": they want the thing the assistant just showed changed (correct, shorten, \
add, remove, replace).
- "ask": they ask a question, or want to know or be reminded of something said, seen \
or learned.
- "nothing": their lines ask for nothing (only fillers, or only other people talking).

When a card is on screen (given before the minute), the words are said to it. Words that \
change what it holds are "change" -- "add one more bullet and write 32 in it", "make it 12 \
pm", "the address is wrong, it is A L T U N E N" -- including an instruction for an email \
or an event on screen that contains a question or a message for someone ("ask her if the lecture is \
recorded", "mention I can meet on friday", "tell him the room moved", "add that I need \
them by thursday"). A request for a different kind of thing than the card (a calendar \
event when the card is an email, an email when it is an answer) is "do". A question about \
something new is "ask".

The person may speak Turkish, Italian or another language, or mix them. Write the request \
in English, translating what they asked, and keep every name, address, number and date \
exactly as said. Speech recognition invents fluent English out of noise or of speech in \
another language ("make a video of the video", "I'm sorry. I'm sorry.", "thanks for \
watching") -- a line that makes no sense next to the rest is noise, never the request. \
Letters spoken one by one are never noise: they spell a word the person is correcting -- \
write that word out in the request.

skill: for "do", the kind of thing to make -- {skills}. A different kind than the card on \
screen is still named here ("also put it in my calendar" said to an email is "calendar"). \
Empty for the other kinds.

request: ONE complete sentence in the person's own words, joining their lines and \
keeping every detail they gave -- names, email addresses, dates, times, topics. An \
email address said aloud arrives as "name at domain.com": write that one with its @. \
When the "at" is run into the name or lost ("altunanetacmetech.com.tr", \
"serdar.aydemir.com.tr"), copy it exactly as heard -- the draft is written with memory \
and rebuilds it there. "9 30" is 9:30. When they asked more than one thing, the latest request wins. Never \
add anything they did not say, and never copy the card's fields into it -- "it ends at four" \
stays "it ends at four". Empty when kind is "nothing"."""


def reader_prompt(registry: SkillRegistry) -> str:
    """The reader's prompt for the skills registered: what a person asks to
    have made (in the order a sentence lists them), and each `skill` value
    with what it means (in the order registered)."""
    metas = [meta_of(skill) for skill in registry.skills("list_order")]
    asked = ", ".join(m.asked_as or m.noun for m in metas if m.asked_as or m.noun)
    skills = ", ".join(f'"{s.name}" ({meta_of(s).reader_gloss})' if meta_of(s).reader_gloss else f'"{s.name}"' for s in registry.skills())
    return READER_PROMPT_TEMPLATE.replace("{asked}", asked).replace("{skills}", skills)


@functools.lru_cache(maxsize=None)
def reading_model(names: tuple[str, ...]) -> type[BaseModel]:
    """The reader's reply, its `skill` one of the registered names, in the
    order registered (the schema is sent to the model and its name is part
    of the cache key, so the class is always called RequestReading). Cached:
    the same names give the same class object, which is what lets a test
    script it by class."""
    return create_model("RequestReading", kind=(Literal["do", "summary", "change", "ask", "nothing"], "nothing"),
                        skill=(Literal[("", *names)], ""), request=(str, ""))


# With the four built-in skills: what a reader built without a registry uses.
READER_PROMPT = reader_prompt(BUILTIN)
RequestReading = reading_model(BUILTIN.order())


@dataclasses.dataclass
class Reading:
    """The reader's verdict, or why there is none (`kind` is None)."""

    kind: Optional[str]
    request: str
    reason: str
    elapsed_ms: float
    # For "do": which kind of draft the model heard asked for ("" when none).
    skill: str = ""


_WORD = re.compile(r"[^\W_]+", re.UNICODE)

# Words a sentence may add when it joins and repairs the person's lines.
_GLUE = frozenset(
    "a an the to and of for with about at in on is it its this that me my i please "
    "create send make set up write email mail invite calendar event note message reminder "
    "remind summary summarise summarize what did do give".split()
)


_ECHO = re.compile(r"\b(the card on screen|the minute, oldest first|oldest first:|a draft \w+ \(\w+\):)", re.IGNORECASE)


def _flat(text: str) -> str:
    """Letters and digits, lowercased, "ç" read as "c": how an address is compared."""
    text = (text or "").replace("ı", "i").replace("İ", "I")
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", plain.lower())


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


# The letters are matched case-sensitively: under IGNORECASE Python folds the
# dotless ı to i, so every English minute read as foreign and the check below
# fell back to names and numbers alone (found 2026-10-15: "Something nobody
# said in the call at all" passed as the person's words).
_FOREIGN = re.compile(r"(?-i:[ğüşıöçİĞÜŞÖÇàèéìòùäß])|\b(ve|bir|ben|sen|bu|ne|neler|dün|yarın|bugün|için|che|non|sono|della|und|der|die)\b", re.IGNORECASE)
# What a translation must carry over unchanged: names, numbers, addresses.
_KEPT = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\b\d[\d:.,]*\b|(?<=[a-z,;] )[A-ZÇĞİÖŞÜ][\wçğıöşü'’-]+")


def invented(request: str, minute: str) -> Optional[str]:
    """Why a request is not the person's words, or None. Most of its words
    must be in the minute; a joined, repaired sentence adds only glue. A
    minute in another language is translated (READER_PROMPT), so there only
    the names, numbers and addresses must come from it (2026-09-29)."""
    said = set(_words(minute))
    if _FOREIGN.search(minute or ""):
        kept = [k for k in _KEPT.findall(request or "") if k.lower().rstrip(".,") not in {"i", "english"}]
        low = (minute or "").lower()
        flat = _flat(low)
        digits = re.sub(r"\D", "", low)

        def heard(k: str) -> bool:
            if "@" in k:   # whisper writes "name at domain", the "at" run in or lost
                local, _, domain = k.lower().partition("@")
                sq = _flat
                return re.search(rf"{re.escape(sq(local))}[a-z0-9]{{0,4}}{re.escape(sq(domain))}", flat) is not None
            if k[:1].isdigit():
                return re.sub(r"\D", "", k) in digits
            return k.lower().split("'")[0].split("’")[0].rstrip(".,") in low
        novel = [k for k in kept if not heard(k)]
        return f"{', '.join(novel[:5])} not in the minute" if novel else None
    # An address rebuilt from its spoken form ("altunanetacmetech.com.tr" ->
    # altunan@acmetech.com.tr) is the person's, whatever its pieces look like.
    flat_minute = _flat(minute)
    for address in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", request or ""):
        local, _, domain = address.lower().partition("@")
        sq = _flat
        if re.search(rf"{re.escape(sq(local))}[a-z0-9]{{0,4}}{re.escape(sq(domain))}", flat_minute):
            request = request.replace(address, " ")
    words = [w for w in _words(request) if w not in _GLUE]
    if not words:
        return None
    novel = [w for w in words if w not in said]
    if len(novel) > max(2, len(words) // 3):
        return f"{len(novel)} of {len(words)} words are not in the minute ({', '.join(novel[:5])})"
    return None


class RequestReader:
    def __init__(self, llm: Optional[LLMTiers], reasoning_effort: Optional[str] = None,
                 registry: Optional[SkillRegistry] = None) -> None:
        self.llm = llm
        self.reasoning_effort = reasoning_effort
        registry = BUILTIN if registry is None else registry
        self.prompt = reader_prompt(registry)
        self.schema = reading_model(registry.order())

    def _tier(self):
        tier = self.llm.t1
        if self.reasoning_effort and dataclasses.is_dataclass(tier):
            return dataclasses.replace(tier, reasoning_effort=self.reasoning_effort)
        return tier

    def __call__(self, minute: str, card: Optional[str] = None) -> Reading:
        started = time.monotonic()
        elapsed = lambda: round((time.monotonic() - started) * 1000, 1)  # noqa: E731
        if not (minute or "").strip():
            return Reading("nothing", "", "nothing was said", 0.0)
        if self.llm is None:
            return Reading(None, "", "no model", 0.0)
        shown = f"The card on screen: {card.strip()}\n\n" if card and card.strip() else ""
        reply = self.llm.structured(self._tier(), self.prompt, f"{shown}The minute, oldest first:\n{minute.strip()}", self.schema)
        if reply is None:
            logger.warning("RequestReader: no reply for a %d-char minute", len(minute))
            return Reading(None, "", "no reply", elapsed())
        request = " ".join(reply.request.split())
        if reply.kind != "nothing" and not request:
            return Reading(None, "", f"kind {reply.kind!r} with no request", elapsed())
        if reply.kind == "nothing":
            return Reading("nothing", "", "nothing asked", elapsed())
        if _ECHO.search(request):
            # "The card on screen: an answer: 32 action units in total, the
            # minute, oldest first: …" came back as the request (2026-09-29).
            logger.warning("RequestReader: refused %r: it repeats the prompt", request[:80])
            return Reading(None, "", "echoed the prompt", elapsed())
        # The card's words count as said: "add that to my calendar" rightly
        # becomes "add the report due on November 14 to my calendar". What a
        # rewrite from the card's fields could hide -- another kind of draft --
        # is decided on the person's own words in app._next_press.
        why = invented(request, f"{minute}\n{card or ''}")
        if why is not None:
            logger.warning("RequestReader: refused %r: %s", request[:80], why)
            return Reading(None, "", f"invented: {why}", elapsed())
        skill = reply.skill if reply.kind == "do" else ""
        logger.info("RequestReader: %s%s: %r", reply.kind, f" ({skill})" if skill else "", request[:120])
        return Reading(reply.kind, request, "read the minute", elapsed(), skill=skill)
