"""The **Card reviser** box -- beside the Recall queue / Proposal queue on
both diagrams (not yet drawn; the spec is in SERVICES.md, "Diagram changes
needed"), architecture.md section 8.

A Regenerate with words said to the card. 2026-09-27: a card read
"There are 32 Action Units in total and five intensity levels"; he said
"remove 32 and write 48" and pressed Regenerate; the card came back as the
same sentence with "; change 32 to 48 in the notes." appended. The spine
could not do better: the words went in as a new question, the answer
prompt forbids the conversation as a source of fact, and the card itself
never reached any model.

This box is the other reading, and the one he asked for: "regenerate the
message again with prioritizing the things we said inside the 1m
interval, in case it is related to the message you have generated before
in some way". One T2 call sees the card as shown, the minute it answered,
and the words said to it, and answers two things: are the words about
this card, and if so, the same card written again with them applied. Not
about the card -- a new question, "not that one" -- and the ordinary
spine takes it, exactly as before.

What the model says is checked against what was asked (the AGENTS rule):
a revision that is empty, unchanged, or the old card with the words
appended is refused, and so is one that drops a number the person said.
A refused reply is no verdict: the press falls open to the spine, which
is the behaviour the app had before this box existed.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel, Field, create_model

from ..action.skills import BUILTIN
from ..action.skills.base import SkillRegistry, as_text, is_nested, meta_of
from ..models import Surfaceable
from .llm_tiers import LLMTiers

logger = logging.getLogger(__name__)

# `{drafts}` and `{also}` are filled from the registry (`revise_prompt`).
REVISE_PROMPT_TEMPLATE = """You revise a small card an assistant showed someone, using what they said to it.

You are given the card as it was shown (its text, or a draft's fields), the conversation the card answered, everything said to the card afterwards, and on its own line ("Request:") EVERY word the person said to the card, in order -- all of it is the instruction, apply all of it; lines from other people ("heard:") are only context. When the person spelled a word letter by letter, the Request line ends with "(spelled: …)": use exactly that spelling in the field it corrects (a name, an address); when there is no such note, nothing was spelled. First decide whether those words are about this card.

An instruction about the card itself is about the card: add a point or a bullet ("add one more bullet and write 32 in it" adds a point that holds 32), remove one, shorten, lengthen, reword, translate, put something in or take it out. Do what it says.

Words that name a number, a name or a phrase that is on the card are about the card, even when they say nothing else: "change 32 to 48" said to a card that holds 32 means the number becomes 48. "Shared with the card" below lists what the words and the card have in common; when it is not empty, the words are about the card.

If they are not about the card -- a new question, a different subject, "not that one", asking for another answer -- set related=false and leave everything else empty. Do not guess.

If they are, write the card again with what was said applied:
- What was said wins over the card wherever they conflict: "remove 32 and write 48" makes the number 48; "add Mirna as well" adds Mirna to the recipients; "shorter" cuts; "in Italian" translates.
- Keep everything else exactly as it was: the same facts, names, numbers and wording where they were not touched.
- Never add a fact, a name, a number or a date that neither the card nor the words said hold.
- Apply the words, never quote them: a card that ends with "change 32 to 48" has not been revised, and a draft whose body now holds the person's own sentence of correction has not been either -- the field it is about must change.
- Do not say what you changed inside the card; say it in `note`, in one short line.
- Never write a source line ("Source: …", a page name, a date) into the card: the source is shown separately.
- For a draft, return every field, changed or not, in the same shape.
- A draft ({drafts}) is about its fields: words that give a time, a day, a place, a recipient, an attendee, a subject or a title are about the draft{also}. "Change the time to 16.15" moves the start to 16:15 on the same day and the end with it, keeping the length; a time said with a dot (16.15) is 16:15. The change goes into the field it is about and nowhere else -- never into the notes or the body as "time changed" or "as requested".
- When the card is shown as points, return the points one per line, in order, with any new point on its own line -- no bullet characters.
- Return only the card's content: never the labels "title:" or "points", never the title itself as a line.
- The words come from speech recognition, and you write every field, so rebuild what was meant: an email address said aloud arrives as "name at domain.com", with the "at" run into the name ("korukanetbrimtech.com.tr" is korukan@brimtech.com.tr) or lost ("levent.bilgen.com.tr"). Write it as a real address with @ in the field it belongs to; a name spelled letter by letter is spelled that way. "9 30" is 9:30.
- The remembered claims, when given, are what memory holds about the card: use them for what the words leave open (a colleague's address at the same company, the room of a meeting), never against what was said."""


def revise_prompt(registry: SkillRegistry) -> str:
    """The reviser's prompt for the skills registered: the kinds of draft,
    as a sentence lists them, and what else a skill says counts as words
    about its draft."""
    metas = [meta_of(skill) for skill in registry.skills("list_order")]
    return (REVISE_PROMPT_TEMPLATE.replace("{drafts}", ", ".join(m.noun for m in metas if m.noun))
            .replace("{also}", "".join(m.revise_hint for m in metas)))


def prose_fields(registry: SkillRegistry) -> tuple[str, ...]:
    """The fields a person's own sentence can be pasted into, of every skill."""
    return tuple(dict.fromkeys(f for skill in registry.skills() for f in meta_of(skill).prose_fields))


# With the four built-in skills: what a reviser built without a registry uses.
REVISE_PROMPT = revise_prompt(BUILTIN)
_PROSE_FIELDS = prose_fields(BUILTIN)


def _field_text(value: Any) -> str:
    """A field's value as the checks read it: a list of objects by what its
    items say, anything else as before."""
    return as_text(value) if is_nested(value) else str(value)


class RecallRevision(BaseModel):
    """The reviser's answer for a recall card."""

    related: bool
    text: str = ""
    note: str = ""


class PointsRevision(BaseModel):
    """The reviser's answer for a card shown as points: the whole list again
    (2026-09-28: asked for free text, the small model echoed the card's
    labels or said "not about this card"; asked for a list, it kept every
    point and added the new one five times in five)."""

    related: bool
    points: list[str] = Field(default_factory=list, max_length=10)
    note: str = ""


POINTS_REVISE_PROMPT = """You revise a short list of points an assistant showed someone, using what they said to it. The words are a speech transcript and may be misheard ("ballot" is usually "bullet").

If the request is about the list -- add, remove, change or reword a point, or put something into it -- set related=true and return the whole list again as `points`, one point per item, with the request applied. "Add one more bullet and write 32 in it" returns every old point unchanged plus a new last point that contains 32. Keep untouched points exactly as they were. Write the new content itself, never the request ("Add one more bullet…" is not a point). Never add a fact that neither the list nor the request holds.

The title is not a point; never return it in `points`.

If the request is not about the list (a new question, another subject), set related=false and nothing else."""


@functools.lru_cache(maxsize=None)
def proposal_revision(schema: type[BaseModel]) -> type[BaseModel]:
    """The reviser's answer for one skill's draft: the draft's own schema
    nested whole, so a revised proposal passes the same boundary slot
    filling does (a hallucinated field fails validation). Cached so every
    call returns the same class object -- which is what lets a test script
    it by class, the way every other stage is scripted."""
    return create_model(
        f"{schema.__name__}Revision",
        related=(bool, ...),
        content=(Optional[schema], None),
        note=(str, ""),
    )


@dataclass
class Revision:
    """What the box decided. `related is None` means no verdict -- the
    call failed or its reply was refused -- and the caller falls open to
    the spine."""

    related: Optional[bool] = None
    text: str = ""
    filled: Optional[BaseModel] = None
    note: str = ""
    reason: str = ""
    elapsed_ms: float = 0.0


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# An answer card that now says it did something (2026-09-29: "The project
# report is due on November 14. Added to calendar.") -- nothing was done.
_CLAIMS_DONE = re.compile(r"\b(added to (the |your |my )?calendar|(event|invite|reminder) (was |has been )?(created|added|scheduled)|(email|message|note) (was |has been )?(sent|drafted|created)|i (have |'ve )?(added|sent|scheduled|created))\b", re.I)


def has_number(n: str, text: str) -> bool:
    """Whether a number said is in a text, a time written either way: the
    person says "16.15" and the event reads 16:15 (2026-09-28: a correct
    revision was refused for it, and the fallback wrote the request into
    the event's notes)."""
    if n in text:
        return True
    parts = re.split(r"[.,]", n)
    if len(parts) == 2:
        return re.search(rf"(?<!\d){parts[0]}\s*[.:,h]\s*{parts[1]}(?!\d)", text) is not None
    return False
_SPEAKER = re.compile(r"(?im)^\s*speaker\s+\d+\s*:\s*")
_WORD = re.compile(r"[a-zA-Z][a-zA-Z'-]{3,}")
_STOP = frozenset("""this that with from into then than have been were what when where which about
would could should there their they them these those also just like make made write remove change
please thank thanks card said says say the and for not but yes okay""".split())


_EDIT = re.compile(
    r"\b(add|remove|delete|drop|replace|insert|include|put|write|rewrite|reword|rephrase|shorten|expand|translate|split|merge)\b"
    r"|\b(one|two|another) more\b|\bmake it (shorter|longer|simpler|clearer)\b|\b(shorter|longer)\b",
    re.IGNORECASE,
)


def edits_the_card(said: str) -> bool:
    """Whether the request is an instruction about the card itself ("add one
    more bullet and write inside 32", "make it shorter") -- about the card
    though it shares no word with it (2026-09-28: the model answered "not
    about this card" and a fresh question replaced the card). Pure; reads
    the last line, the request."""
    lines = [l for l in _SPEAKER.sub("", said or "").splitlines() if l.strip()]
    return bool(lines) and bool(_EDIT.search(lines[-1]))


def shared_with_card(card: Surfaceable, said: str) -> list[str]:
    """What the words said and the card have in common: the numbers said
    that are on the card, and the content words. Pure. When it is not
    empty the words are about the card whatever a model samples -- the
    first live Regenerate with words (2026-09-27, "Change 32 to 48." to a card
    holding 32) came back "not about this card" from the model."""
    data = card.model_dump(mode="json")
    if data.get("kind") == "action_proposal":
        text = " ".join(_field_text(v) for v in (data.get("content") or {}).values())
    else:
        text = str(data.get("text", ""))
    spoken = _SPEAKER.sub("", said or "")
    low = text.lower()
    shared: list[str] = []
    for n in _NUMBER.findall(spoken):
        if has_number(n, text) and n not in shared:
            shared.append(n)
    stem = lambda w: w.lower().rstrip("s")  # noqa: E731  -- "actions" and "Action" are one word here
    card_words = {stem(w) for w in _WORD.findall(text)}
    for w in _WORD.findall(spoken):
        if stem(w) in card_words and w.lower() not in _STOP and stem(w) not in shared:
            shared.append(stem(w))
    return shared
_PROMPT_ECHOES = ("what was said wins", "as it was shown", "the last line is the request")
_SOURCE_TAIL = re.compile(r"\s*(?:\(|\[)?\bsource\s*:.*$", re.IGNORECASE | re.DOTALL)


_FORMAT_LINE = re.compile(r"^\s*(title\s*:.*|points(\s*\(one per line\))?\s*:?\s*)$", re.IGNORECASE)


def strip_format(text: str) -> str:
    """The labels of the "card as shown" block, echoed into a reply
    (2026-09-28 replay: "title: Action Units and intensity levels / points
    (one per line): 32 action units."). Those lines are not content."""
    # The labels run together on one line first, then label-only lines.
    text = re.sub(r"^\s*title\s*:[^\n]*?points(\s*\(one per line\))?\s*:\s*", "", text or "", flags=re.IGNORECASE)
    lines = [l for l in text.splitlines() if not _FORMAT_LINE.match(l)]
    return "\n".join(lines).strip()


def strip_source(text: str) -> str:
    """A revision that ends in "Source: facial action coding system ·
    2026-03-03" (seen live, 2026-09-27): the source is the card's own
    field and is never part of its text."""
    return _SOURCE_TAIL.sub("", text).rstrip()


def _norm(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def _describe(card: Surfaceable, moment: str, said: str, shared: Optional[list[str]] = None, insist: bool = False,
              shown: Optional[dict[str, Any]] = None, edits: bool = False, request: Optional[str] = None,
              claims: Optional[list[str]] = None) -> str:
    """The user text: the card first (a stable prefix across calls), the
    words last (the request), and what they share with the card. `shown`
    is the layout the person sees (title and points), when there is one:
    "add one more bullet" is about the points on screen, not the prose
    behind them."""
    data: dict[str, Any] = card.model_dump(mode="json")
    lines = ["Card as shown:"]
    points = [c for b in (shown or {}).get("blocks", []) if b.get("type") == "bullets" for c in b.get("content", [])]
    if data.get("kind") != "action_proposal" and points:
        if (shown or {}).get("title"):
            lines.append(f"title: {shown['title']}")
        lines.append("points (one per line):")
        lines += points
    elif data.get("kind") == "action_proposal":
        lines.append(f"draft: {data.get('component') or data.get('skill')}")
        for key, value in (data.get("content") or {}).items():
            # a list of objects keeps its shape: the model returns it in the same one
            shown = json.dumps(value, ensure_ascii=False) if is_nested(value) else ", ".join(str(v) for v in value) if isinstance(value, list) else value
            lines.append(f"{key}: {shown}")
    else:
        lines.append(str(data.get("text", "")))
    if claims:
        # What memory held for the card (2026-09-29: every press is
        # answered "within the supervise of whisper data and the memory").
        lines += ["", "Remembered claims the card was made from:"] + [f"- {c}" for c in claims[:12]]
    lines += [f"Source: {data.get('source_summary') or 'unknown'}", "", "Conversation the card answered:", (moment or "").strip() or "(nothing)",
              "", "Said to the card:", (said or "").strip(),
              "", f"Request: {(request or '').strip() or '(the last line said)'}",
              "", f"Shared with the card: {', '.join(shared) if shared else '(nothing)'}"]
    if insist:
        why = "they are an instruction about the card" if edits and not shared else "they share the above with it"
        lines += ["", f"These words are about this card: {why}. Write the card again with them applied."]
    return "\n".join(lines)


_SPELLED = re.compile(r"\b(?:[A-Za-zÇĞİÖŞÜçğıöşü][ .-]){3,}[A-Za-zÇĞİÖŞÜçğıöşü]\b")


def spelled_words(text: str) -> list[str]:
    """Words spelled letter by letter ("K O R U K E N" -> "Koruken")."""
    out = []
    for m in _SPELLED.finditer(text or ""):
        letters = re.sub(r"[ .-]", "", m.group(0))
        if len(letters) >= 4:
            out.append(letters[:1].upper() + letters[1:].lower())
    return out


def with_spellings(words: str) -> str:
    """The person's words with what they spelled written out beside them, so
    a spelling is never read as noise (2026-09-29: "K O R U K E N Please
    change it" was dropped and the address kept its misheard name)."""
    found = spelled_words(words)
    return f"{words} (spelled: {', '.join(found)})" if found else words


def check_revision(old: Surfaceable, new_text: str, new_content: Optional[dict[str, Any]], said: str,
                   prose: tuple[str, ...] = _PROSE_FIELDS) -> Optional[str]:
    """Why a reply that claims to be a revision is not one; None when it
    passes. Pure, so the failure of 2026-09-27 can be pinned in a test."""
    data = old.model_dump(mode="json")
    if data.get("kind") == "action_proposal":
        if not new_content:
            return "related but empty"
        if new_content == (data.get("content") or {}):
            return "the reply is the old card unchanged"
        haystack = " ".join(_field_text(v) for v in new_content.values())
        old_content = data.get("content") or {}
        # The person's sentence pasted into the draft instead of applied
        # (2026-09-29: "2 section is not correct because it was tunçdat
        # koruken" appended to the body, the address unchanged).
        tokens = lambda t: re.findall(r"\w+", t.lower())  # noqa: E731 -- every word, short ones too
        spoken_words = tokens(re.sub(r"\(spelled:[^)]*\)", "", _SPEAKER.sub("", said or "")))
        # "add that I need them before Thursday", "mention I can meet on
        # Friday": there the person's words ARE the content.
        if re.search(r"\b(add|mention|tell|say|ask|include|write|note|put)\b", _SPEAKER.sub("", said or ""), re.I):
            spoken_words = []
        for key, value in new_content.items():
            before, after = str(old_content.get(key) or "").lower(), str(value or "").lower()
            if key in prose and len(after) > len(before):
                for i in range(len(spoken_words) - 4):
                    run = " ".join(spoken_words[i:i + 5])
                    if run in " ".join(tokens(after)) and run not in " ".join(tokens(before)):
                        return "the words were pasted into the draft, not applied"
        for spelled in spelled_words(said):
            if spelled.lower() not in haystack.lower():
                return f"the spelled name ({spelled}) is not in the revision"
    else:
        if not new_text.strip():
            return "related but empty"
        old_text = str(data.get("text", ""))
        if _norm(new_text) == _norm(old_text):
            return "the reply is the old card unchanged"
        if _norm(old_text) and _norm(old_text) in _norm(new_text) and len(_norm(new_text)) > len(_norm(old_text)):
            # Growing the card is fine when asked ("add one more bullet");
            # what is refused is the instruction pasted onto it.
            tail = _norm(new_text).replace(_norm(old_text), "", 1)
            tail_words = {w.lower() for w in _WORD.findall(tail)}
            said_words = {w.lower() for w in _WORD.findall(_SPEAKER.sub("", said or ""))}
            instruction = bool(_EDIT.search(tail)) or bool(re.search(r"\b(change|update|correct|fix)\b", tail))
            # "also add that there are five intensity levels": the fact itself,
            # appended, IS the revision -- its words are bound to be the words
            # said (2026-09-29 regression). Only the instruction pasted on is not.
            adding = bool(_ADDING.search(_SPEAKER.sub("", said or "")))
            if not tail_words or instruction or (not adding and len(tail_words & said_words) / len(tail_words) > 0.5):
                return "the words were appended, not applied"
        haystack = new_text
    low = haystack.lower()
    if data.get("kind") != "action_proposal" and _CLAIMS_DONE.search(haystack) and not _CLAIMS_DONE.search(str(data.get("text", ""))):
        return "an answer may not say an action was done"
    if any(echo in low for echo in _PROMPT_ECHOES):
        return "the reply echoes the prompt"
    # The same guards the points path has (2026-09-28 replay: "48 Action
    # Units. you: remove 32 and write 48").
    for line in re.split(r"[\n]", haystack):
        if _INPUT_ECHO.search(line):
            return "a line repeats the labels of the input"
    for gone in _REMOVED.findall(_SPEAKER.sub("", said or "")):
        if re.search(rf"(?<![\d.,]){re.escape(gone)}(?![\d])", haystack):
            return f"{gone} was to be removed but is still there"
    if data.get("kind") != "action_proposal" and _SHORTER.search(said or "") and len(new_text.strip()) >= len(str(data.get("text", "")).strip()):
        return "asked for shorter, and it is not"
    # The speaker labels a transcript carries ("speaker 1:") are not numbers said.
    spoken = _SPEAKER.sub("", said or "")
    spoken = re.sub(r"\b\d+\s*(?:st|nd|rd|th)?\s+(?:section|part|line|point|bullet|paragraph|one)\b", " ", spoken, flags=re.I)
    numbers = _NUMBER.findall(spoken)
    if numbers and not any(has_number(n, haystack) for n in numbers):
        return f"the number said ({', '.join(numbers)}) is not in the revision"
    return None


_BULLET = re.compile(r"^\s*[-•*·]\s*")
_QUESTION = re.compile(r"^\s*(what|how|who|when|where|which|why|is|are|do|does|did|can|could|would|should)\b", re.I)
_INSTRUCTION = re.compile(
    r"^\s*((please |okay |ok |so |right now )*(add|remove|delete|write|put|insert|include|change|replace|make)\b"
    r"|(you )?(added|wrote|put|inserted|included|asked|removed|changed)\b)", re.I)
_ADDING = re.compile(r"\b(add|one more|another|include|insert|append)\b", re.I)
_TAKING = re.compile(r"\b(remove|delete|drop|replace|change|instead|rather than|shorter|shorten|reword|rephrase|rewrite|merge|split)\b", re.I)
# The labels of the reviser's own input, echoed back as a point.
_INPUT_ECHO = re.compile(r"^\s*(request\s*:|other words said|points shown|you said\s*:|you\s*:|heard\s*:|said to the card|title\s*:)|\bwas: |(^|[.;]\s*)you: ", re.I)
# "remove 32", "change 32 to 48", "not 32": the number that must be gone.
_REMOVED = re.compile(r"\b(?:remove|delete|drop|replace|change|not)\s+(?:the\s+)?(\d+(?:[.,]\d+)?)", re.I)


_PAYLOAD = re.compile(
    r"\b(?:write|put|say|saying|include|with|add that|mention that|note that)\s+(?P<what>.+?)"
    r"(?:\s+(?:inside|in|into|on)\s+(?:it|this|that|the\s+(?:content|bullet|ballot|point|line|card|list|new one)))?\s*[.!?]?$",
    re.I,
)


def payload_of(asked: str) -> Optional[str]:
    """What an "add a point" request says to put in it: "add one more
    ballot and write 32 inside the content" -> "32". Pure; None when the
    request names no content."""
    m = _PAYLOAD.search(_SPEAKER.sub("", asked or "").strip())
    what = (m.group("what") if m else "").strip(" .,'\"")
    return what or None


def check_points(old: list[str], new: list[str], asked: str) -> Optional[str]:
    """Why a points reply is not a revision; None when it is. Pure."""
    if not new:
        return "related but empty"
    if [p.strip() for p in new] == [p.strip() for p in old]:
        return "the reply is the old list unchanged"
    # An addition keeps every old point as it was (2026-09-28 live suite:
    # "add one more bullet" dropped one and added one, same count).
    spoken_request = _SPEAKER.sub("", asked or "")
    if _ADDING.search(spoken_request) and not _TAKING.search(spoken_request):
        kept = [p.strip() for p in new]
        if any(o.strip() not in kept for o in old):
            return "asked to add, and an old point was changed or dropped"
    for p in new:
        if p in old:
            continue
        # The request pasted in reads as an instruction ("Add one more
        # ballot and write 32…") or narrates it ("You added one more…");
        # "32 inside the content" is content, odd as it is, because that is
        # what was asked.
        if _INSTRUCTION.match(p):
            return "a new point is the request, not its content"
        if _INPUT_ECHO.search(p):
            return "a point repeats the labels of the input"
        # The request copied in as a point ("what is the bandwidth of
        # speech" appended to a FACS card, 2026-09-28 live suite): three words
        # or more, nearly all of them the request's.
        # Only a QUESTION copied in: "add that there are five intensity
        # levels" rightly gives the point "There are five intensity levels",
        # made of the request's own words.
        words = [w.lower() for w in re.findall(r"[A-Za-z0-9']+", p)]
        asked_words = {w.lower() for w in re.findall(r"[A-Za-z0-9']+", _SPEAKER.sub("", asked or ""))}
        if (_QUESTION.match(p) or p.rstrip().endswith("?")) and len(words) >= 3 \
                and sum(w in asked_words for w in words) / len(words) >= 0.8:
            return "a new point is the request, not its content"
    # Nothing new that neither the card nor the request holds (2026-09-28:
    # asked "what is the bandwidth of speech", a point came back "roughly
    # 300 Hz to 3.4 kHz (narrowband telephony)" -- invented).
    known = {w.lower().rstrip("s") for w in _WORD.findall(" ".join(old) + " " + spoken_request)}
    for p in new:
        if p in old:
            continue
        novel = {w.lower().rstrip("s") for w in _WORD.findall(p)} - known - {"there", "that", "this", "with", "from", "have", "were", "also", "total"}
        if len(novel) > 2:
            return "a new point holds what neither the card nor the request says"
    spoken = _SPEAKER.sub("", asked or "")
    for gone in _REMOVED.findall(spoken):
        if re.search(rf"(?<![\d.,]){re.escape(gone)}(?![\d])", " ".join(new)):
            return f"{gone} was to be removed but is still there"
    numbers = _NUMBER.findall(_SPEAKER.sub("", asked or ""))
    if numbers and not any(has_number(n, " ".join(new)) for n in numbers):
        return f"the number said ({', '.join(numbers)}) is not in the revision"
    if _SHORTER.search(asked or "") and len(" ".join(new)) >= len(" ".join(old)):
        return "asked for shorter, and it is not"
    return None


_SHORTER = re.compile(r"\b(shorter|shorten|brief(er)?|more concise|in one (short )?sentence|less text)\b", re.I)


class CardReviser:
    def __init__(self, llm: Optional[LLMTiers] = None, reasoning_effort: Optional[str] = None,
                 registry: Optional[SkillRegistry] = None) -> None:
        self.llm = llm
        self.prompt = revise_prompt(BUILTIN if registry is None else registry)
        self.prose = prose_fields(BUILTIN if registry is None else registry)
        # The reviser thinks a little (2026-09-28, measured on the replay's
        # "add one more ballot and write 32": minimal effort 3/6 good
        # revisions, low 6/6, for ~1.5 s more). Everything else stays minimal.
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else os.environ.get("ASSISTANT_REVISER_REASONING_EFFORT", "low").strip()

    def _tier(self):
        tier = self.llm.t2
        if self.reasoning_effort and dataclasses.is_dataclass(tier):
            return dataclasses.replace(tier, reasoning_effort=self.reasoning_effort)
        return tier

    def _revise_points(self, old: list[str], title: str, said: str, asked: str, about: bool, started: float) -> Revision:
        def ask(extra: str = "") -> Optional[PointsRevision]:
            user = (f"Points shown{f' (title {title!r})' if title else ''}:\n" + "\n".join(f"- {p}" for p in old)
                    + f"\n\nRequest: {asked.strip()}\n\nOther words said to the card (context, may be noise):\n{(said or '').strip()}" + extra)
            return self.llm.structured(self._tier(), POINTS_REVISE_PROMPT, user, PointsRevision)

        reply = ask()
        if reply is not None and not reply.related and about:
            logger.info("CardReviser: points: 'not about this list' though it is an instruction about it -- asking again")
            reply = ask("\n\nThis request is about the list: apply it.")
        for attempt in range(2):
            if reply is None:
                return Revision(reason="no reply", elapsed_ms=round((time.monotonic() - started) * 1000, 1))
            if not reply.related:
                if about:
                    return Revision(reason="the model would not revise though the words are an instruction about it",
                                    elapsed_ms=round((time.monotonic() - started) * 1000, 1))
                return Revision(related=False, elapsed_ms=round((time.monotonic() - started) * 1000, 1))
            new = [_BULLET.sub("", strip_source(p)).strip() for p in reply.points if p and p.strip()]
            # The title is not a point (the replay's "Action Units and
            # intensity levels" came back as the first bullet).
            new = [p for p in new if p in old or not title or p.strip().lower() != title.strip().lower()]
            refused = check_points(old, new, asked)
            if not refused:
                elapsed = round((time.monotonic() - started) * 1000, 1)
                logger.info("CardReviser: points revised in %.0f ms (%d -> %d)", elapsed, len(old), len(new))
                return Revision(related=True, text="\n".join(new), note=str(reply.note or ""), elapsed_ms=elapsed)
            logger.info("CardReviser: points refused -- %s", refused)
            if attempt == 0:
                reply = ask(f"\n\nYour previous reply was refused: {refused}. The new point holds only what the request says to put in it.")
        # A pure addition whose new point came back as the request itself: the
        # request names the content ("…write 32 inside the content" -> "32"),
        # so the point is that content (2026-09-28 replay: twice in eight).
        payload = payload_of(asked)
        if (refused == "a new point is the request, not its content" and payload and reply is not None
                and [_BULLET.sub("", p).strip() for p in reply.points][: len(old)] == old
                and len(reply.points) == len(old) + 1):
            new = old + [payload]
            if check_points(old, new, asked) is None:
                elapsed = round((time.monotonic() - started) * 1000, 1)
                logger.info("CardReviser: points: the new point taken from the request (%r)", payload)
                return Revision(related=True, text="\n".join(new), note="new point from the request", elapsed_ms=elapsed)
        return Revision(reason=refused, elapsed_ms=round((time.monotonic() - started) * 1000, 1))

    def __call__(self, card: Surfaceable, moment: str, said: str,
                 schema: Optional[type[BaseModel]] = None, shown: Optional[dict[str, Any]] = None,
                 request: Optional[str] = None, about: Optional[bool] = None,
                 claims: Optional[list[str]] = None) -> Revision:
        """`about=True` when the Request reader already read the words as a
        change to the card on screen (2026-09-28): the model is then told so
        from the first ask, and its "not about this card" is no verdict."""
        if self.llm is None:
            return Revision(reason="no model")
        is_proposal = getattr(card, "kind", "") == "action_proposal"
        if is_proposal and schema is None:
            return Revision(reason="a draft needs its skill's schema")
        response_model = proposal_revision(schema) if is_proposal else RecallRevision
        # What the checks read is the request -- the person's words that ask
        # for the change -- not the whole span said to the card, where a
        # noise row ("23D content.") put a 23 into the numbers (2026-09-28).
        asked = request or said
        shared = shared_with_card(card, asked)
        edits = edits_the_card(asked)
        about = bool(shared) or edits or bool(about)
        started = time.monotonic()
        points = [c for b in (shown or {}).get("blocks", []) if b.get("type") == "bullets" for c in b.get("content", [])]
        if not is_proposal and points:
            return self._revise_points(points, str((shown or {}).get("title") or ""), said, asked, about, started)
        # An unrelated verdict is a sample, never a fact, so it is never
        # cached (the same argument as ComposedAnswer.found).
        keep = lambda r: bool(getattr(r, "related", False)) and bool(getattr(r, "text", "") or getattr(r, "content", None))  # noqa: E731
        reply = self.llm.structured(self._tier(), self.prompt, _describe(card, moment, said, shared, shown=shown, edits=edits, request=asked, claims=claims), response_model, cache_if=keep)
        if reply is not None and not reply.related and about:
            # The words share a number or a word with the card, or they are
            # an instruction about it: they are about it, whatever the model
            # sampled. Asked once more, told so.
            logger.info("CardReviser: said 'not about this card' though %s -- asking again", f"they share {shared}" if shared else "they edit it")
            reply = self.llm.structured(self._tier(), self.prompt, _describe(card, moment, said, shared, insist=True, shown=shown, edits=edits, request=asked, claims=claims), response_model, cache_if=keep)
        elapsed = round((time.monotonic() - started) * 1000, 1)
        if reply is None:
            logger.info("CardReviser: no reply")
            return Revision(reason="no reply", elapsed_ms=elapsed)
        if not reply.related:
            if about:
                logger.info("CardReviser: still 'not about this card' though %s", f"they share {shared}" if shared else "they edit it")
                return Revision(reason=("the model would not revise though the words " + (f"share {shared} with the card" if shared else "are an instruction about it")), elapsed_ms=elapsed)
            logger.info("CardReviser: not about this card")
            return Revision(related=False, elapsed_ms=elapsed)
        filled = getattr(reply, "content", None) if is_proposal else None
        text = "" if is_proposal else strip_source(strip_format(str(getattr(reply, "text", "") or "")))
        content = filled.model_dump(mode="json") if filled is not None else None
        refused = check_revision(card, text, content, asked, self.prose)
        if refused:
            # One more try, told what was wrong (2026-09-27, 23:04: the model
            # repeated the card and appended the words; falling open to a
            # fresh question only produced the same card again).
            logger.info("CardReviser: refused -- %s ('%s'); asking again", refused, (text or str(content))[:60])
            reply = self.llm.structured(
                self._tier(), self.prompt,
                _describe(card, moment, said, shared, insist=True, shown=shown, edits=edits, request=asked, claims=claims) + f"\nYour previous reply was refused: {refused}. Apply the words to the card; do not repeat the card and do not quote the words.",
                response_model, cache_if=keep,
            )
            elapsed = round((time.monotonic() - started) * 1000, 1)
            if reply is None or not reply.related:
                return Revision(reason=refused, elapsed_ms=elapsed)
            filled = getattr(reply, "content", None) if is_proposal else None
            text = "" if is_proposal else strip_source(strip_format(str(getattr(reply, "text", "") or "")))
            content = filled.model_dump(mode="json") if filled is not None else None
            refused = check_revision(card, text, content, asked, self.prose)
            if refused:
                logger.info("CardReviser: refused again -- %s", refused)
                return Revision(reason=refused, elapsed_ms=elapsed)
        logger.info("CardReviser: revised in %.0f ms -- %s", elapsed, (reply.note or "")[:80])
        return Revision(related=True, text=text, filled=filled, note=str(reply.note or ""), elapsed_ms=elapsed)
