"""The **Slot filling** box -- "T2: fill from claims".

The action path's composer, and the place the 08-27 decision actually
lands: "instead of generating only text, the LLM should return a
structured output that maps to predefined UI components/actions...
Keeping actions constrained to predefined components should reduce
hallucinations."

So the call is constrained to the routed skill's schema -- the same
schema the console's component is typed against. The model fills fields;
it cannot invent new ones, and a response that does not validate produces
no proposal rather than a malformed one.

That is the direct countermeasure to the 08-20 trial: an agent given
permission to send an email "altered what had actually been said and
added invented content", and "moving the same task into code produced
better results". Free text has nowhere to fail; a schema does.

The prompt carries the retrieved claims as the only source of fact, and
says so. It cannot make the model honest, which is why the confirm gate
is mandatory and editable -- but it removes the shape of the failure that
was actually observed.

Since 2026-09-23 it composes with no claims at all when the user asked:
the request and the conversation are enough for a draft, and a draft the
user edits beats the silence the course tour produced. What memory could
not fill arrives as a marked blank (PLACEHOLDERS) and is named in
`ActionProposal.placeholders`, so a stand-in is never mistaken for a
value -- least of all by the user glancing at the card before Confirm.
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Callable, Iterable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel

from ..models import Intent, RankedClaim, Surfaceable
from ..pipeline.llm_tiers import LLMTiers
from .action_proposal import ActionProposal
from .skills import BUILTIN
from .skills.base import CapabilityMeta, SkillRegistry, as_text, is_blank, is_nested, meta_of

logger = logging.getLogger(__name__)

# `{fields}` and `{every_field}` are filled from the registry (`system_prompt`):
# each skill's own sentence on which fields its draft has and how they are filled.
SYSTEM_PROMPT_TEMPLATE = """You fill in a draft action from what was actually established in \
past meetings and lectures.

Rules, in order of importance:
1. Every fact you put in the draft must come from the remembered claims, the request or \
   the conversation. Do not add detail from anywhere else.
2. The request decides the draft itself: who it is for, when, where and what it is \
   about. A time, a day, a person or an address the request gives always wins over a \
   claim -- claims only fill what the request leaves open (a claim that an earlier \
   invite was at 16:15 does not move a request for "tomorrow at 10"). Where a claim and \
   the request disagree about the subject matter, use the claim and keep close to it.
3. Fill every field the draft has that the claims, the request or the conversation \
   support -- a draft the person has to complete by hand is the failure here. {fields} For example: a request that says "before the next lecture" and a claim that says when \
   the next lecture is give the date; a claim that names the room gives the location; \
   the person the request is about goes into the notes or the body even when their \
   address is unknown. Times: resolve "tomorrow", "next Friday", "in two weeks" from \
   the current time you are given, in the user's time zone, and write ISO 8601 with \
   that offset. When only the day is known and the request names no hour, use 10:00 \
   that day and say in the notes that the hour is a guess; midnight is never a \
   working time. Leave a field empty when nothing supports it -- the app fills it with \
   a marked blank and the user edits it before Confirm. Never invent a date, an \
   address, a link or a name: an empty field is corrected in one second, an invented \
   one may not be noticed.
4. Write in the user's own voice, plainly. Do not add pleasantries they did not ask for.
5. You are writing the message the user sends, not a reply to the user. Never write a \
   template placeholder -- "[Your Name]", "[Date]", "[insert topic]" -- because the draft \
   is sent as it stands and a bracket reads like something real. Leave a sign-off out \
   entirely rather than standing one in.
6. Never say where the information came from, and never write ABOUT the record you are \
   reading from. "based on the material from your course", "a transcript exists for ...", \
   "the page now records", "the excerpt notes", "New:", "according to the notes", and the \
   names of recordings, meetings, pages or files are the system describing itself. The \
   recipient cannot see any of it and did not ask. Write the subject matter as a person \
   who was there would write it.
7. Do not offer to do more ("if you'd like, I can ..."). The message ends when the \
   content does.
8. **Keep it short: about 150 words, and at most six points.** A recap is what someone \
   would actually read, not everything remembered on the subject. Choose the few points \
   that carried the session and leave the rest out; never pad with material the request \
   did not ask for. A long answer is worse than a short one here -- it gets cut off \
   mid-sentence and sent that way.
9. Finish every sentence. Never stop in the middle of one to fit a limit -- write fewer \
   points instead.
10. Some remembered claims describe the user's own MACHINE rather than the subject: \
   notification centres, window titles, application logs, screen-capture events, \
   settings panes, file paths. That is this assistant's own activity, captured by \
   mistake and written into memory beside the real material. It is never part of a \
   lecture or a meeting -- leave it out entirely, even when a claim states it plainly.

11. The request is an instruction to you, never content. Do not write what the person \
   asked for, changed or corrected into any field -- "requested time change to 16:15", \
   "as requested", "updated per your request", a title ending "- time change", "confirm \
   details before sending", "ensure alignment" are you talking about the task. A change is \
   applied to the field it is about (a new time goes into start and end) and appears \
   nowhere else. Never describe the draft itself ("I'm drafting a note", "key points to \
   include") or leave the user instructions in it.

12. Use a claim only when it is about the same thing the request is about -- the same \
   project, course, event or person. A claim that merely shares a word ("deployment", \
   "thesis", "study", "slides") is about something else: leave it out. When no claim is \
   about it, write from the request and the conversation alone, briefly.
13. Never put the development of software into a draft -- branches, commits, builds, \
   version numbers, test runs, episodes, writers, logs -- unless the request asks for it.
14. An email states no date, time or time zone that the request, the conversation or a \
   claim does not give, never mentions a time zone, and writes dates the way people do \
   ("tomorrow", "Wednesday 30 September"), never as 2026-09-30.
15. The request and the conversation come from speech recognition, which writes what it \
   hears. You write every field, so rebuild what the person meant. An email address said \
   aloud arrives as "name at domain.com", "name dot surname at domain dot com", with the \
   "at" run into the name ("onuc.altunanetacmetech.com.tr" is onuc.altunan@acmetech.com.tr) \
   or with it lost ("serdar.aydemir.com.tr": the @ goes where the name ends and the \
   domain begins -- a domain the remembered claims hold for that person or their company \
   is the best evidence). Write it as a real address with @ in to, cc or attendees; keep \
   the letters of the name as heard, and when the person spelled a name letter by letter, \
   use that spelling. Times arrive as "9 30" (9:30), "16.15" (16:15), "half past two" \
   (14:30 in working hours). A name misheard in one place and heard right in another is \
   the same person.
16. Every field of the draft is yours, and every one is filled -- a draft with only a \
   title or a subject is the failure. {every_field} A deadline with no hour \
   said is all day, a weekday is the next one to come, and text has real line breaks, \
   never the characters \\n.

17. The person who asked for the task is not its recipient. "Confirm by email the thing \
   Giulia asked me to do" is written to whoever the task is for -- the one the remembered \
   claims or the conversation say is to receive it -- not to Giulia, unless the request \
   says to write to her. The asker may be mentioned in the body, never put in "to".
18. A note that updates a plan records the decision the request states -- what now \
   stands, with its dates, and what it replaces -- in a few lines, and nothing else: no \
   one's tasks or deadlines, no account of what happened, no figures the decision does not \
   rest on, and no "context", "notes", "actions" or "reasons" section drawn from the \
   remembered claims, however much they hold (the plan already has the rest). Three to \
   five lines is the whole body. A date or a person in it comes from the request or the \
   words said, never from a guess.
19. When the writer is named, the draft is that person's own words: "I", never their name \
   in the third person. Where the conversation or the claims say what that person has, \
   did or will do, the draft says "I have", "I did", "I will".

The draft is reviewed and edited before anything happens, so accuracy matters more than \
polish, and it is better to leave a field empty than to stand something in for it.
"""


def system_prompt(registry: SkillRegistry) -> str:
    """The filler's prompt for the skills registered: each one's sentence in
    rule 3 and in rule 16, in the skills' `verb_order`."""
    metas = [meta_of(skill) for skill in registry.skills("verb_order")]
    return (SYSTEM_PROMPT_TEMPLATE
            .replace("{fields}", " ".join(m.fill_fields for m in metas if m.fill_fields))
            .replace("{every_field}", " ".join(m.fill_every for m in metas if m.fill_every)))


# With the four built-in skills: what a filler built without a registry sends.
SYSTEM_PROMPT = system_prompt(BUILTIN)

DEFAULT_PROPOSAL_TTL_SECONDS = 300.0
# The hour a day-only event is placed at (a timed slot at 00:00 is never meant).
DEFAULT_HOUR = 10

# What a required text field is filled with when nothing at all supports it
# (2026-09-23: a user-initiated request always produces a draft, so a
# required field can now arrive blank where before the run simply stopped).
#
# A placeholder is a MARKED BLANK, never a plausible value -- a deliberate
# choice of parentheses, so that a stand-in is obvious at a glance on the
# card and in the outcome log rather than reading as something the model
# actually knew. Only prose the user rewrites in a second is stood in for.
# Dates, addresses (to/cc/bcc/attendees), links, folders and calendars are
# never placeheld: a wrong one is the failure the confirm gate cannot
# catch, because it looks like an answer. They stay empty and the card
# marks them as needed.
#
# Each skill declares its own (`CapabilityMeta.placeholders`); this is the
# built-in skills' table, by component.
PLACEHOLDERS: dict[str, dict[str, str]] = {skill.component: dict(meta_of(skill).placeholders) for skill in BUILTIN.skills()}


def _meta(filled: BaseModel, meta: Optional[CapabilityMeta] = None) -> CapabilityMeta:
    """What a draft's skill declares about it: the caller's (from its
    registry), else the built-in skill that fills this schema."""
    return meta or BUILTIN.of(filled) or CapabilityMeta()


def user_timezone() -> tzinfo:
    """ASSISTANT_TIMEZONE (an IANA name the app passes from the Mac), else
    the process's own local zone."""
    name = os.environ.get("ASSISTANT_TIMEZONE", "").strip()
    if name:
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            logger.warning("SlotFilling: unknown ASSISTANT_TIMEZONE %r; using the local zone", name)
    return datetime.now().astimezone().tzinfo or timezone.utc


def _zone_name(tz: tzinfo, when: datetime) -> str:
    return getattr(tz, "key", None) or when.tzname() or "UTC"


# Template placeholders a model reaches for when it does not know something
# ("[Your Name]", "[Date]", "[insert topic]"). Rule 5 of the prompt forbids
# them; this is the part that does not depend on the model obeying it.
#
# Why in code at all: the draft is sent AS IT STANDS once confirmed, and a
# bracket reads like something real -- it is exactly the "stand-in that reads
# like a value" the marked blanks elsewhere in this module guard against. But
# unlike a missing field there is nothing to mark, because the sentence around
# it is fine. So the placeholder is cut and the text closed up.
#
# Narrow on purpose: only a bracketed run of a few words, and only in prose
# fields. Brackets carrying real content -- "[sic]", "f(x) = a[i] + b" -- are
# left alone by the length and content limits.
_PLACEHOLDER_LINE = re.compile(
    r"[\[<]\s*(?:your|my|the|insert|add|enter|name|date|topic|recipient|sender|title|subject|link|url)\b[^\]>\n]{0,40}[\]>][\s.,;:!-]*",
    re.I,
)
_ORPHAN_SIGNOFF = re.compile(
    r"(?:best|kind|warm)\s+(?:regards|wishes)\s*,?|regards\s*,?|thanks(?:\s+again)?\s*,?|cheers\s*,?|sincerely(?:\s+yours)?\s*,?",
    re.I,
)
# Prose fields: the ones a sign-off or a "[insert here]" can land in. Each
# skill names its own (`CapabilityMeta.prose_fields`: body, notes, text).


# --- who a draft goes to is never invented (2026-09-28) ------------------------
# The policy above ("addresses are never placeheld") was only a comment: a
# live run drafted a calendar invite to selman.karayat@acmetech.com.tr AND
# "Claude@yourdomain.tld", an address nobody said. Confirm cannot catch
# that, because it looks like an answer. So every recipient is checked
# against what the draft rests on -- the request, the conversation, the
# remembered claims -- and one that none of them names is dropped.

# Each skill names its own (`CapabilityMeta.address_fields`); these are the built-in ones.
ADDRESS_FIELDS = tuple(dict.fromkeys(f for skill in BUILTIN.skills() for f in meta_of(skill).address_fields))
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_TEMPLATE_DOMAIN = re.compile(
    r"@(your|my|the|some)?(domain|company|email|mail|example|test|organi[sz]ation|org)\.|@example\.|\.(tld|invalid|example|test)$|@localhost",
    re.IGNORECASE,
)


def _squash(text: str) -> str:
    """Letters and digits only, lowercased, Turkish and accented letters read
    as their plain ones: an address has no "ç", and "Onuç" said is "onuc"."""
    text = (text or "").replace("ı", "i").replace("İ", "I")
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", plain.lower())


# At most this many letters between the name and the domain in speech: the
# "at" whisper writes ("altunan-et-acmetech"), "ad", a stray letter, or none.
_SPOKEN_AT_GAP = 4


def _verbatim(address: str, evidence: str) -> bool:
    """The address exactly as what was said or remembered holds it. A
    placeholder domain (example, test, yourdomain) is refused because the
    model invents them -- not when memory holds that very address, as the
    study's dummy mailboxes do (2026-10-12)."""
    return bool(address) and address.strip().lower() in (evidence or "").lower()


def _named(value: str, evidence: str, squashed: str) -> bool:
    """Whether an address or a name is supported by the evidence -- what was
    said and what memory holds. An address counts when its letters appear as
    speech recognition writes an address: whole, or the name and the domain
    with the spoken "at" between them, run in or dropped ("selman karayat
    acmetech.com.tr", "altunanetacmetech.com.tr", "serdar.aydemir.com.tr");
    or when its name was said and its domain is in the evidence (said, or
    remembered: a colleague's address at the same company). A name counts
    when one of its words (3+ letters) is a word there."""
    v = (value or "").strip()
    if not v:
        return False
    if _EMAIL.match(v):
        flat = _squash(v)
        if len(flat) < 8:
            return False
        if flat in squashed:
            return True
        local, _, domain = v.partition("@")
        local, domain = _squash(local), _squash(domain)
        if not local or not domain:
            return False
        if re.search(rf"{re.escape(local)}[a-z0-9]{{0,{_SPOKEN_AT_GAP}}}{re.escape(domain)}", squashed):
            return True
        # The name said, and the domain made of words said or remembered:
        # "about stockbrothers" gives serdar.aydemir@stockbrothers.com.tr
        # (2026-09-29 live: the model's right guess was refused for it).
        labels = [_squash(x) for x in v.partition("@")[2].split(".") if _squash(x)]
        return len(local) >= 5 and local in squashed and all(label in squashed for label in labels)
    words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", evidence)}
    return any(w.lower() in words for w in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", v))


_BROKEN_ADDRESS = re.compile(r"\.[a-z]{2,}$|\s+at\s+\S+\.\S+|\bdot\b", re.IGNORECASE)
_ANY_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _address_for(name: str, evidence: str) -> Optional[str]:
    """An address in the evidence whose name part holds this person's name."""
    words = [_squash(w) for w in re.findall(r"[^\W\d_]{3,}", name or "")]
    for address in _ANY_ADDRESS.findall(evidence or ""):
        local = _squash(address.split("@", 1)[0])
        if words and all(w in local for w in words):
            return address
    return None


def _sounds(name: str) -> str:
    """A name as speech recognition writes one it does not know, reduced to
    what survives the mishearing: letters only, q as k, doubled letters
    collapsed."""
    text = re.sub(r"[^a-z]", "", (name or "").lower()).replace("q", "k").replace("ck", "k").replace("ph", "f")
    return re.sub(r"(.)\1+", r"\1", text)


def address_like(name: str, addresses: Iterable[str], floor: float = 0.6, margin: float = 0.15) -> Optional[str]:
    """The one address whose name part sounds like this name ("Hakkinawstuk",
    "Haqqan Ashturk", "Hack and OSDirk" for hakan.ozturk@..., 2026-10-13: a
    recipient said aloud and misheard stayed a name in the draft, with the
    person's address a page away in memory). The closest local part at
    `floor` or better and `margin` ahead of the next; None when nothing is
    close or two are -- a wrong person is worse than a name left as said."""
    want = _sounds(name)
    if len(want) < 4:
        return None
    scored: list[tuple[float, str]] = []
    for address in dict.fromkeys(a for a in addresses if a and "@" in a):
        local = _sounds(address.split("@", 1)[0])
        if local:
            scored.append((difflib.SequenceMatcher(None, want, local).ratio(), address))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < floor:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < margin:
        return None
    return scored[0][1]


def display_name_for(address: str, evidence: str) -> str:
    """The name memory writes the address's owner by: a run of two or three
    capitalised words in the evidence whose letters are the address's name
    part ("Hakan Ozturk" for hakan.ozturk@...). "" when the evidence names
    nobody that way -- the greeting then stays as said."""
    local = _sounds(address.split("@", 1)[0])
    if len(local) < 4:
        return ""
    for m in re.finditer(r"\b([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){1,2})\b", evidence or ""):
        if _sounds(m.group(1)) == local:
            return m.group(1)
    return ""


def readings(heard: str) -> list[str]:
    """The ways an address as speech recognition wrote it can be read as a
    real one: the @ at each dot that leaves a domain with its own name
    ("serdar.aydemir.com.tr" -> serdar@aydemir.com.tr, never @com.tr), and a
    spoken "at"/"et" run into a part ("onuc.altunanetacmetech.com.tr" ->
    onuc.altunan@acmetech.com.tr). Offered to the model, which chooses. Pure."""
    text = _squash_keep_dots(heard.replace("@", ".")).strip(". ")
    labels = [x for x in re.split(r"[.\s]+", text) if x]
    if len(labels) < 3:
        return []
    ending = 1
    for k in (2, 1):
        if len(labels) > k and _SUFFIX_ONLY.match(".".join(labels[-k:])):
            ending = k
            break
    out: list[str] = []
    for i in range(1, len(labels) - ending):
        out.append(f"{'.'.join(labels[:i])}@{'.'.join(labels[i:])}")
    for i, label in enumerate(labels[:-ending]):
        if i and (m := _AT_IN_DOMAIN.match(label)):
            out.append(f"{'.'.join(labels[:i] + [m.group(1)])}@{'.'.join([m.group(3)] + labels[i + 1:])}")
    return list(dict.fromkeys(a for a in out if _EMAIL.match(a)))


def _readings_hint(value: str) -> str:
    found = readings(value)
    return f"; it reads as {' or '.join(found)}" if found else ""


def _domain_hint(value: str, evidence: str) -> str:
    """The domains in the evidence that end a broken address, said as a hint
    for the model: "acmetech.com.tr is a domain memory holds"."""
    flat = _squash(value)
    known = sorted({a.split("@", 1)[1].lower() for a in _ANY_ADDRESS.findall(evidence or "")
                    if flat.endswith(_squash(a.split("@", 1)[1]))}, key=len, reverse=True)
    if known:
        return f" ({known[0]} is a domain in what was said or remembered)"
    return ""


# A domain whose first part holds the spoken "at": "onuç@altunanetacmetech.com.tr"
# for onuc.altunan@acmetech.com.tr (2026-09-29 live).
_AT_IN_DOMAIN = re.compile(r"^([a-z]{3,}?)(at|et)([a-z]{4,})$", re.IGNORECASE)


def _named_domain(domain: str, evidence: str) -> bool:
    """A domain an address in the evidence already has."""
    return any(a.split("@", 1)[1].lower() == domain.lower() for a in _ANY_ADDRESS.findall(evidence or ""))


def _squash_keep_dots(local: str) -> str:
    text = (local or "").replace("ı", "i").replace("İ", "I")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


def _repeats_name(local: str, domain: str) -> bool:
    """"serdar.aydemir@serdar.aydemir.com.tr" (2026-09-29 live)."""
    parts = {_squash(p) for p in re.split(r"[._+-]", local) if len(_squash(p)) >= 3}
    first = _squash(domain.split(".", 1)[0])
    return bool(parts) and (first in parts or _squash(local) == first)


# An address as the person said it: with an @, "name at domain.tld", or with
# the "at" run in or lost ("serdar.aydemir.com.tr").
_ANY_SPOKEN_ADDRESS = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\b[\w.+-]+\s+at\s+[\w-]+(?:\.[\w-]+)+|\b[\w+-]+(?:\.[\w+-]+)*\.(?:com|org|net|edu|it|tr|de|fr|uk|io)\b(?:\.[a-z]{2})?",
    re.IGNORECASE)


# A domain that is only a public ending: "serdar.aydemir@com.tr" (2026-09-29 live).
_SUFFIX_ONLY = re.compile(r"^(?:(?:com|co|net|org|edu|gov|ac|gen|biz|info|k12|bel|av|web)\.)?[a-z]{2,3}$", re.IGNORECASE)


_CONTENT = re.compile(r"[^\W\d_]{4,}")
_NOT_TOPIC = frozenset("""please create make send email mail invite invitation calendar event meeting note
message remind reminder schedule write compose with about that this their them they there from into
also just want need related tomorrow today tonight week next monday tuesday wednesday thursday friday
saturday sunday morning afternoon evening time date new""".split())


def _topic_words(text: str) -> set[str]:
    return {w.lower().rstrip("s") for w in _CONTENT.findall(text or "") if w.lower() not in _NOT_TOPIC and "@" not in w}


def off_topic(filled: BaseModel, request: str) -> Optional[str]:
    """Why a draft is about something other than the request, or None: the
    request names a subject (two words or more) and the title or subject
    shares none of them. 2026-09-29 live: "a calendar invite ... a new
    project related to stocks" came back as "Haircut appointment", taken
    from an unrelated memory."""
    # Addresses and domains are who, not what: taken out before the words are read.
    asked = _topic_words(re.sub(r"\S+@\S+|\S+\.\S+", " ", request.split(" -- ", 1)[0]))
    head = str(getattr(filled, "title", None) or getattr(filled, "subject", None) or "")
    if len(asked) < 2 or not head:
        return None
    wrote = _topic_words(head) | _topic_words(str(getattr(filled, "notes", None) or getattr(filled, "body", None) or ""))
    # a draft whose content is a list of objects (a checklist's items) is about what they say
    wrote |= _topic_words(" ".join(as_text(v) for v in filled.model_dump().values() if is_nested(v)))
    if asked & wrote:
        return None
    return f"the draft is about «{_shown(head)}», and the request asks about {', '.join(sorted(asked)[:6])}"


def unsupported_recipients(filled: BaseModel, evidence: str, meta: Optional[CapabilityMeta] = None) -> list[tuple[str, str]]:
    """(field, value) for every recipient the evidence does not support: an
    address nothing said or remembered gives, a value that is an address as
    speech recognition wrote it ("serdar.aydemir.com.tr"), a name whose
    address the words or memory hold, and an attendee that is a bare name.
    A bare name in an email's To with no address anywhere is left alone --
    the card asks the person for it. Pure: it finds, it never writes
    (2026-09-29: "we do not fill, llm fills it")."""
    data = filled.model_dump()
    squashed = _squash(evidence)
    out: list[tuple[str, str]] = []
    for key in _meta(filled, meta).address_fields:
        value = data.get(key)
        if not value:
            continue
        for item in (value if isinstance(value, list) else [value]):
            text = str(item).strip()
            if not text:
                continue
            if _EMAIL.match(text):
                if (_TEMPLATE_DOMAIN.search(text) and not _verbatim(text, evidence)) or not _named(text, evidence, squashed):
                    out.append((key, text))
            elif _BROKEN_ADDRESS.search(text) or _address_for(text, evidence) or key == "attendees":
                out.append((key, text))
    return out


def ground_addresses(filled: BaseModel, evidence: str, meta: Optional[CapabilityMeta] = None) -> tuple[BaseModel, list[str]]:
    """The last guard after the model has had its chances (see
    `SlotFilling.supervise`): a recipient nothing said or remembered
    supports is taken out, never replaced -- the model writes every field,
    this only removes an address nobody gave (2026-09-28: "Claude@yourdomain.tld"
    on a live invite). A name without an address stays where the model put
    it unless the field needs an address."""
    data = filled.model_dump()
    squashed = _squash(evidence)
    dropped: list[str] = []
    changed = False
    for key in _meta(filled, meta).address_fields:
        if key not in data or not data[key]:
            continue
        value = data[key]
        items = value if isinstance(value, list) else [value]
        kept = []
        for item in items:
            text = str(item).strip()
            if (not _TEMPLATE_DOMAIN.search(text) or _verbatim(text, evidence)) and (not _EMAIL.match(text) or _named(text, evidence, squashed)):
                kept.append(item)
                continue
            dropped.append(text)
        if kept != items:
            changed = True
            data[key] = kept if isinstance(value, list) else (kept[0] if kept else "")
    if dropped:
        logger.warning("SlotFilling: dropped recipient(s) nothing said or remembered supports: %s", ", ".join(dropped))
    return (type(filled).model_validate(data) if changed else filled), dropped


# The labels of slot filling's own input, copied into a draft's prose
# (2026-09-28 live suite: a calendar invite's notes began "Request: Create a
# calendar invite to send it with …").
_INPUT_LABEL_LINE = re.compile(r"^\s*(request|conversation|remembered claims[^:]*|now|source)\s*:.*$", re.IGNORECASE)


# A sentence that talks about the task instead of being the draft
# (2026-09-28, the 16:15 Again: notes "Requested time change to 16:15. …
# Ensure alignment … and confirm details before sending."; an email body
# "I'm drafting a note about … Key points to include:"). Sentence starts
# only: "I requested the slides last week" in a body is content.
_NARRATION = re.compile(
    r"^\s*(requested\b|as requested\b|per (your|the) request\b|(the )?(time|date|start) (was |is |has been )?(changed?|adjusted|updated|moved|rescheduled)\b|time change\b"
    r"|(please )?(ensure|confirm (the )?details|double-check)\b|this (invite|invitation|event) is for (tomorrow|today|the|\d)|i['’]?m drafting\b|key points to include\b"
    r"|(if|let me know if) you (want|would like) me\b|note:\s*(the )?request"
    r"|original(ly)? (the )?(invite|invitation|event|meeting|schedule|scheduled|time|date|set)\b|this (invite|invitation|event|email|draft|message) (reflects|now|has been)\b"
    r"|(updated|revised|changed) (in|per) (the )?(records?|request)\b"
    r"|(the )?request\b|supported by\b|(the )?(time|date|hour) (was |is )?resolved\b"
    r"|no (further |other |more )?(details|information|room|location|place)\b)", re.IGNORECASE)
# The same, anywhere in a sentence: phrases no draft needs ("Meeting
# requested for tomorrow at 10", "User asked for a calendar invite",
# "Tomorrow's date based on request", "adjust accordingly").
_NARRATION_ANYWHERE = re.compile(
    r"\b(as requested|was requested|(meeting|invite|event|email|message|note) requested\b|requested for\b"
    r"|(the )?(user|person) (asked|requested|wants)\b|based on (the |your )?request\b"
    r"|per (the|your) request\b|adjust accordingly\b|if (a )?different (time|date|day|mode|location|place) is (preferred|needed|wanted)\b"
    r"|from (the )?(remembered )?claims\b|in (the )?claims\b"
    r"|originally (scheduled|set|planned|sent)\b|(time|date|start) was (changed|moved|updated)\b)", re.IGNORECASE)
# An event's notes are for the person who attends; an instruction there is
# the model talking to the user ("Confirm the deployment details and
# participants."). In an email it is content ("Please confirm the room").
_NOTES_INSTRUCTION = re.compile(
    r"^\s*((please )?(confirm|verify|double-check|check|make sure)\b"
    # another field's content, labelled, in the notes ("Location provided:
    # polyme.it. Subject: user study with Matthew.", 2026-09-29 dry run)
    r"|(location|subject|title|time|date|start|end|place|venue)\s*(provided|given|specified|set|requested)?\s*:"
    r"|(location|subject|title|time|date|place|venue|attendees?|invitees?) (was |is )?(provided|given|specified|not specified)\b"
    # the request itself, copied in ("Create a calendar event: tomorrow at 10
    # with …"), and the model's own assumptions ("End time assumed as one hour")
    r"|(please )?(create|make|set up|schedule|add) (a |an )?(calendar |new )?(event|invite|invitation|meeting|calendar)\b"
    r"|(the )?(end|start|finish)( time)? (is |was |has been )?(assumed|guessed|estimated|defaulted)\b"
    r"|remind(er)? me\b)", re.IGNORECASE)
# The schedule belongs in start and end: a notes sentence that restates a time,
# a day or a date goes stale the moment the event is moved (2026-09-29: the
# dentist moved to 10:00, its notes still said 09:30). Our own "(10:00) is a
# guess" flag is the one exception.
_NOTES_SCHEDULE = re.compile(
    r"\b(\d{1,2}[:.]\d{2}|\d{1,2}\s*(am|pm)\b|\d{1,2}\s*[–-]\s*\d{1,2}\s*(am|pm)|at \d{1,2}\b|ends? ~?\d"
    r"|monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today|tonight|\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_TITLE_NARRATION = re.compile(r"\s*[-–—(:]\s*(time change|updated|revised|changed|rescheduled|new time)\)?\s*$", re.IGNORECASE)


_INVENTED_PART = re.compile(r"^\s*(text|body|message|note|email)( for [^:]{1,40})?:\s*", re.IGNORECASE)


def strip_invented_parts(value: str) -> str:
    """A message the model split into parts it labelled itself ("Text for
    you: … / Body for the meeting note: …") keeps its first part only,
    without the label (2026-09-28 sessions)."""
    if not value or not _INVENTED_PART.match(value):
        return value
    first = re.split(r"\n\s*\n", value.strip())[0]
    return _INVENTED_PART.sub("", first, count=1).strip()


# A time zone in an email (rule 14) that the model wrote anyway ("at 3:00 PM
# Istanbul time", "(UTC+03:00)"), 2026-09-29 regression.
_ZONE = re.compile(
    r"\s*\((?:UTC|GMT)\s*[+−-]\s*\d{1,2}(?::\d{2})?\)"
    r"|(?:\s+in)?\s+\(?(?:(?:Europe|Asia|America)/)?(?:Istanbul|Rome|Milan|London|Paris|Berlin|CET|CEST|EET|EEST|UTC|GMT)(?:\s*[+−-]\s*\d{1,2}(?::\d{2})?)?\s+time\)?",
    re.IGNORECASE)


_ZONE_PAREN = re.compile(r"\s*\([^)]*\b(?:UTC|GMT|Europe/|Asia/|America/|time zone)[^)]*\)", re.IGNORECASE)
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


# The development of software, in an email that is not about it (rule 13,
# which the model breaks: "…the current rebuild and the report relaunch planned
# after finalizing changes on the thesis-action-and-recall branch", 2026-09-29).
_DEV_DETAIL = re.compile(
    r"\b(branch(es)?|commits?|rebuild|relaunch|pull request|repo(sitory)?|test runs?|end-to-end checks?|episodes? (were|was)"
    r"|the writer takes|heartbeat|log line|stack trace)\b|[+-]\d{1,3}[.,]\d{3}\b", re.IGNORECASE)


_ABOUT_OWN_WORK = re.compile(r"\b(summary|summari[sz]e|recap|what i (did|have done|worked on)|my (progress|work|day))\b", re.IGNORECASE)


def strip_dev_detail(value: str) -> str:
    if not value or not _DEV_DETAIL.search(value):
        return value
    out = []
    for line in value.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        kept = [x for x in parts if not _DEV_DETAIL.search(x)]
        if kept or not line.strip():
            out.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def strip_zone(value: str) -> str:
    """An email's dates the way people write them, with no time zone (rule 14,
    which the model breaks: "Thursday, 2026-10-01 at 15:00 (Europe/Istanbul,
    UTC+3)", 2026-09-29)."""
    if not value:
        return value
    value = _ZONE.sub("", _ZONE_PAREN.sub("", value))

    def human(m: re.Match) -> str:
        month = int(m.group(2))
        return f"{int(m.group(3))} {_MONTHS[month - 1]}" if 1 <= month <= 12 else m.group(0)
    value = _ISO_DATE.sub(human, value)
    return re.sub(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+(\d{1,2} [A-Z][a-z]+)", r"\1 \2", value)


# In a message, "as requested in the lecture" / "as you requested" is the
# recipient's request -- content (2026-10-05 live: a correct email was sent
# back twice for it). In an event's notes it is still the system narrating.
_AS_ASKED_OF_THEM = re.compile(r"\bas (you )?requested\b", re.IGNORECASE)


def strip_narration(value: str, title: bool = False, notes: bool = False) -> str:
    """Drop the sentences of a prose field that narrate the request or the
    drafting; a title loses a trailing "- time change". Keeps the rest."""
    if not value:
        return value
    if title:
        return _TITLE_NARRATION.sub("", value).strip() or value
    lines = []
    for line in value.splitlines():
        # Clauses end at ".", "!", "?" and ";" ("… for 16:15; time changed to 16:15.").
        parts = re.split(r"(?<=[.!?;])\s+", line)
        kept = [x for x in parts if not _NARRATION.match(x) and not _NARRATION_ANYWHERE.search(x if notes else _AS_ASKED_OF_THEM.sub(" ", x))
                and not (notes and _NOTES_INSTRUCTION.match(x))
                # "you asked" is the system talking to the person in an event's
                # notes; in an email it is the recipient ("As you asked in the
                # lecture, ..."), which the demo's email rightly says (2026-09-29).
                and not (notes and re.search(r"\byou asked\b", x, re.I))
                and not (notes and _NOTES_SCHEDULE.search(x) and not x.startswith("The hour ("))]
        if kept or not line.strip():
            joined = " ".join(kept).strip()
            lines.append(joined[:-1] + "." if joined.endswith(";") else joined)
    return "\n".join(lines).strip()


def strip_input_labels(value: str) -> str:
    """Drop the lines of a prose field that repeat the prompt's input
    labels; keep everything else as written."""
    if not value or ":" not in value:
        return value
    kept = [line for line in value.splitlines() if not _INPUT_LABEL_LINE.match(line)]
    return "\n".join(kept).strip()


def strip_placeholders(value: str) -> str:
    """Drop a line that is nothing but a template placeholder.

    WHOLE LINES ONLY, and that limit is the point. A sign-off of
    "[Your Name]" is pure template noise and nothing is lost by cutting it.
    A placeholder in the middle of a sentence is not: cutting "[Date]" out
    of "Meet on [Date] at the usual place" leaves a sentence that READS as
    complete while the date is gone, which is the invented-value failure
    this module exists to avoid. Mid-sentence brackets are left where the
    user can see them and fix them at the confirm gate.

    A salutation orphaned by the cut goes too -- "Best regards," with
    nothing under it is worse than no sign-off.
    """
    if not value or ("[" not in value and "<" not in value):
        return value
    lines = [line.rstrip() for line in value.splitlines()]
    kept = [line for line in lines if not _PLACEHOLDER_LINE.fullmatch(line.strip())]
    if kept == lines:
        return value
    while kept and not kept[-1].strip():
        kept.pop()
    if kept and _ORPHAN_SIGNOFF.fullmatch(kept[-1].strip()):
        kept.pop()
        while kept and not kept[-1].strip():
            kept.pop()
    return "\n".join(kept)


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def roll_past_weekday(filled: BaseModel, request: str, now: datetime) -> BaseModel:
    """An event on a weekday the request named, already over, is next
    week's (2026-09-28: "monday at eleven" said on a Monday evening came
    back as that morning). Only when the request names that weekday and
    does not say "today" -- a past "today at 11" is the person's own
    choice to make at the confirm gate."""
    start = getattr(filled, "start", None)
    if not isinstance(start, datetime) or start.tzinfo is None:
        return filled
    words = (request or "").lower()
    named = start.astimezone(now.tzinfo).strftime("%A").lower()
    if start >= now or named not in words or "today" in words or "this morning" in words:
        return filled
    shift = timedelta(days=7)
    while start + shift < now:
        shift += timedelta(days=7)
    data = filled.model_dump()
    data["start"] = start + shift
    if isinstance(data.get("end"), datetime):
        data["end"] = data["end"] + shift
    logger.info("slot filling: %s was already over; moved a week on", named)
    return type(filled).model_validate(data)


_RETIME = re.compile(
    r"^\s*(?:let'?s |lets |let us |okay |ok |so |and |please |now |no |actually |oh |sorry |wait )*"
    r"(?:(?:change|move|set|make|put|shift)\s+(?:the\s+)?(?:time|start|it|meeting|event)(?:\s+(?:to|at|for))?"
    r"|(?:it'?s|it is|it should be)\s+(?:at|for)?|at)"
    r"\s+(.+?)\s*(?:instead)?[.!]?\s*$", re.IGNORECASE)
_WORD_HOURS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
               "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "noon": 12, "midday": 12}
_WORD_MINUTES = {"fifteen": 15, "thirty": 30, "forty five": 45, "forty-five": 45, "o'clock": 0, "oclock": 0}


def parse_clock(text: str) -> Optional[tuple[int, int, Optional[str]]]:
    """(hour, minute, "am"/"pm"/None) for a time said on its own -- "14.30",
    "15 30", "9 pm", "half past two", "quarter to four", "two thirty",
    "noon". None for anything else ("30 minutes", "friday")."""
    t = " ".join((text or "").lower().replace("a.m.", "am").replace("p.m.", "pm").split())
    t = re.sub(r"\s*o'?clock$", "", t)
    ampm = None
    if m := re.search(r"\s*\b(am|pm)$", t):
        ampm, t = m.group(1), t[: m.start()].strip()
    hour_of = lambda w: int(w) if w.isdigit() else _WORD_HOURS.get(w)  # noqa: E731
    if t in ("noon", "midday"):
        return 12, 0, "pm"
    if m := re.fullmatch(r"(\d{1,2})(?:\s*[.:h ]\s*(\d{2}))?", t):
        return int(m.group(1)), int(m.group(2) or 0), ampm
    if m := re.fullmatch(r"(half|quarter) past (\w+)", t):
        h = hour_of(m.group(2))
        return (h, 30 if m.group(1) == "half" else 15, ampm) if h is not None else None
    if m := re.fullmatch(r"quarter to (\w+)", t):
        h = hour_of(m.group(1))
        return ((h - 1) % 24 or 12, 45, ampm) if h is not None else None
    if m := re.fullmatch(r"(\w+)(?: (fifteen|thirty|forty[ -]five))?", t):
        h = hour_of(m.group(1))
        if h is not None and not m.group(1).isdigit():
            return h, _WORD_MINUTES.get(m.group(2) or "o'clock", 0), ampm
    return None


_SPOKEN_ADDRESS = re.compile(r"(?<![\w@.])([A-Za-z][\w.+-]{1,40})(?:\s+at\s+|@)([a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,})\b", re.IGNORECASE)


def spoken_recipients(filled: BaseModel, request: str) -> BaseModel:
    """An invite or an email with nobody on it, whose request spoke an
    address ("… with Matthew at polyme.it …"): that address, as heard, so
    the person sees who it would go to and can correct it before confirming
    (2026-09-29 dry run: whisper made "mattias.grecchi at campus.example" into
    "Matthew at polyme.it", the draft filed polyme.it as the location and
    invited no one)."""
    field = "attendees" if "attendees" in type(filled).model_fields else "to" if "to" in type(filled).model_fields else None
    if field is None:
        return filled
    heard = [f"{m.group(1).lower()}@{m.group(2).lower()}" for m in _SPOKEN_ADDRESS.finditer(request or "")]
    # "selman karayat at acmetech.com.tr": whisper put a space in the local part
    for m in re.finditer(r"\b([A-Za-z]{2,})\s+([A-Za-z]{2,})\s+at\s+([a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,})\b", request or "", re.IGNORECASE):
        if m.group(1).lower() not in {"to", "email", "mail", "send", "with", "invite", "and", "cc"}:
            joined = f"{m.group(1).lower()}.{m.group(2).lower()}@{m.group(3).lower()}"
            heard = [h for h in heard if not joined.endswith(h)] + [joined]
    if not heard:
        return filled
    current = getattr(filled, field, None)
    if current:
        # A bare name standing where a heard address belongs ("Selman Karayat")
        # gives way to that address; anything else is kept.
        values = current if isinstance(current, list) else [current]
        squash = lambda x: re.sub(r"[^a-z0-9]", "", str(x).lower())  # noqa: E731
        swapped = [next((h for h in heard if "@" not in str(v) and squash(v) and squash(h.split("@")[0]) == squash(v)), v) for v in values]
        if swapped == values:
            return filled
        data = filled.model_dump()
        data[field] = swapped if isinstance(current, list) else swapped[0]
        logger.info("slot filling: %s name replaced by the address spoken for it", field)
        return type(filled).model_validate(data)
    data = filled.model_dump()
    data[field] = list(dict.fromkeys(heard)) if isinstance(data.get(field), list) or data.get(field) is None else heard[0]
    logger.info("slot filling: %s from the address spoken in the request: %s", field, heard)
    return type(filled).model_validate(data)


_SAID_TIME = re.compile(
    r"\b(?:at|by|from)\s+(\d{1,2})(?:(?:[.:]|\s)(\d{2})(?!\d))?\s*(am|pm|a\.m\.|p\.m\.)?(?!\s*(?:minutes?|mins?|hours?|%|[./]\d))\b"
    r"|\b(\d{1,2})[.:](\d{2})\b|\b(\d{1,2})\s*(am|pm)\b"
    r"|\bat\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midday)\b", re.IGNORECASE)
_RANGE = re.compile(r"\bfrom\s+(\w+(?:[.:]\d{2})?)\s+(?:to|till|until)\s+(\w+(?:[.:]\d{2})?)\b"
                    r"|\b(\d{1,2}[.:]\d{2})\s*[–—-]\s*(\d{1,2}[.:]\d{2})\b", re.IGNORECASE)


def _said_clock(request: str) -> Optional[tuple[int, int, Optional[str]]]:
    times = []
    for m in _SAID_TIME.finditer(request or ""):
        if m.group(1):
            times.append((int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(".", "").lower() or None))
        elif m.group(4):
            times.append((int(m.group(4)), int(m.group(5)), None))
        elif m.group(6):
            times.append((int(m.group(6)), 0, m.group(7).lower()))
        elif m.group(8):
            h = _WORD_HOURS[m.group(8).lower()]
            times.append((h, 0, "pm" if m.group(8).lower() in ("noon", "midday") else None))
    # "Thursday at 3 … 3:00 PM" is one time said twice: the same clock face.
    faces = {(h % 12, mi) for h, mi, _ in times}
    if len(faces) != 1:
        return None
    return next((t for t in times if t[2]), times[0])


def schedule_conflict(filled: BaseModel, request: str, now: datetime) -> Optional[str]:
    """Why an email's text disagrees with the day or the time the request
    said, or None (2026-09-29: "meet on thursday at three" was written as
    "tomorrow at 15:30", taken from an older meeting in memory)."""
    text = " ".join(str(getattr(filled, k, "") or "") for k in ("subject", "body"))
    if not text.strip() or "body" not in type(filled).model_fields:
        return None
    asked = (request or "").lower()
    said_days = {d for d in _WEEKDAYS if re.search(rf"\b{d}\b", asked)}
    low = text.lower()
    if len(said_days) == 1:
        day = next(iter(said_days))
        tomorrow = _WEEKDAYS[(now.weekday() + 1) % 7]
        other = {d for d in _WEEKDAYS if re.search(rf"\b{d}\b", low)} - {day}
        if other or ("tomorrow" in low and tomorrow != day and "tomorrow" not in asked):
            return f"the request says {day.capitalize()}, the draft says {', '.join(sorted(other)) or 'tomorrow'}"
    said = _said_clock(request)
    if said is not None:
        faces = {(h % 12, mi) for h, mi, _ in (_said_clock_all(text) or [])}
        if faces and (said[0] % 12, said[1]) not in faces:
            return f"the request says {said[0]}:{said[1]:02d}, the draft says another time"
    return None


def _said_clock_all(text: str) -> list[tuple[int, int, Optional[str]]]:
    out = []
    for m in _SAID_TIME.finditer(text or ""):
        if m.group(1):
            out.append((int(m.group(1)), int(m.group(2) or 0), None))
        elif m.group(4):
            out.append((int(m.group(4)), int(m.group(5)), None))
        elif m.group(6):
            out.append((int(m.group(6)), 0, None))
        elif m.group(8):
            out.append((_WORD_HOURS[m.group(8).lower()], 0, None))
    return out


def keep_said_day(filled: BaseModel, request: str, now: datetime) -> BaseModel:
    """The weekday the person said is the day of the event (2026-09-29
    regression: "meet on thursday at three" came back on Wednesday, from an
    older event in memory). One weekday named, and no "tomorrow", "today" or
    date beside it; the next such day after now."""
    start = getattr(filled, "start", None)
    if not isinstance(start, datetime):
        return filled
    words = (request or "").lower()
    named = {d for d in _WEEKDAYS if re.search(rf"\b{d}\b", words)}
    if len(named) != 1 or re.search(r"\b(tomorrow|today|tonight|\d{1,2}(st|nd|rd|th)?\s+(of\s+)?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|next week|this week)\b", words):
        return filled
    target = _WEEKDAYS.index(named.pop())
    local_start = start.astimezone(now.tzinfo) if now.tzinfo else start
    if local_start.weekday() == target and local_start > now:
        return filled
    local_now = now.astimezone(start.tzinfo) if start.tzinfo else now
    days = (target - local_now.weekday()) % 7 or 7
    day = (local_now + timedelta(days=days)).date()
    data = filled.model_dump()
    shift = start.replace(year=day.year, month=day.month, day=day.day) - start
    data["start"] = start + shift
    if isinstance(data.get("end"), datetime):
        data["end"] = data["end"] + shift
    logger.info("slot filling: the day said (%s) wins over the model's %s", _WEEKDAYS[target], start.strftime("%A"))
    return type(filled).model_validate(data)


def keep_said_time(filled: BaseModel, request: str) -> BaseModel:
    """The time the person said is the time of the event (2026-09-29
    regression: memory held an older "change the time to 14.30" and a request
    for "tomorrow at 10" came back at 14:30). When the model's hour agrees on
    the clock face its am/pm choice stands ("dinner at eight" is 20:00); when
    it does not, the said time wins. "from two to three" sets both ends. One
    time said, or a range; anything more is left to the model."""
    start = getattr(filled, "start", None)
    if not isinstance(start, datetime) or getattr(filled, "all_day", False):
        return filled
    data = filled.model_dump()
    end = data.get("end")
    length = (end - start) if isinstance(end, datetime) and end > start else None

    def fix(h: int, mi: int, ap: Optional[str], near: datetime) -> datetime:
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
        elif ap is None and h < 12 and near.hour % 12 == h % 12:
            h = near.hour
        elif ap is None and h < 12:
            h = h + 12 if h <= 7 else h
        return near.replace(hour=h % 24, minute=mi, second=0, microsecond=0)

    if r := _RANGE.search(request or ""):
        a, b = parse_clock(r.group(1) or r.group(3)), parse_clock(r.group(2) or r.group(4))
        if a and b:
            new_start = fix(*a, start)
            new_end = fix(*b, new_start)
            if new_end <= new_start:
                new_end = new_end.replace(hour=(new_end.hour + 12) % 24)
            if (new_start, new_end) != (start, end):
                data["start"], data["end"] = new_start, new_end if new_end > new_start else end
                logger.info("slot filling: the range said wins over the model's (%s)", r.group(0))
                return type(filled).model_validate(data)
        return filled
    said = _said_clock(request)
    if said is None:
        return filled
    new_start = fix(*said, start)
    if new_start == start:
        return filled
    data["start"] = new_start
    data["end"] = new_start + length if length else None
    logger.info("slot filling: the time said (%s) wins over the model's %s", said, start.strftime("%H:%M"))
    return type(filled).model_validate(data)


# A place said in the request, for an event whose location came back empty
# (2026-09-29: "… on monday at 10 in her office" lost its place in one run).
_SAID_PLACE = re.compile(
    r"\b(?:in|at)\s+((?:room|aula|building|lab|office|library|the library|the lab|(?:her|his|my|our|their|the) (?:office|lab|library|room))"
    r"(?:\s+[\w.]+){0,3})", re.IGNORECASE)


def said_place(filled: BaseModel, request: str) -> BaseModel:
    if "location" not in type(filled).model_fields or getattr(filled, "location", None):
        return filled
    m = _SAID_PLACE.search(request or "")
    if m is None:
        return filled
    place = re.split(r"\s+(?:on|at|tomorrow|today|with|about|for|and)\b", m.group(1), maxsplit=1)[0].strip(" .,")
    if not place:
        return filled
    data = filled.model_dump()
    data["location"] = place[:1].upper() + place[1:]
    logger.info("slot filling: the location from the request: %r", data["location"])
    return type(filled).model_validate(data)


_DEADLINE = re.compile(r"\b(deadline|due( date)?|submission|hand[- ]in)\b", re.IGNORECASE)
_SAID_CLOCK = re.compile(r"\b(\d{1,2}[:.]\d{2}|\d{1,2}\s*(am|pm)|at \d{1,2}|(half|quarter) (past|to)|noon|midday|o'?clock"
                         r"|at (one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve))\b", re.IGNORECASE)


def deadline_all_day(filled: BaseModel, request: str) -> BaseModel:
    """A deadline or a due date with no time said is a whole-day entry, not a
    10:00 slot (2026-09-29 daily cases: "put the project report deadline on
    november 14 in my calendar" came back 10:00-11:00)."""
    if "all_day" not in type(filled).model_fields or getattr(filled, "all_day", False):
        return filled
    start = getattr(filled, "start", None)
    if not isinstance(start, datetime) or not _DEADLINE.search(f"{getattr(filled, 'title', '')} {request}") or _SAID_CLOCK.search(request or ""):
        return filled
    data = filled.model_dump()
    data.update(all_day=True, start=start.replace(hour=0, minute=0, second=0, microsecond=0), end=None)
    notes = data.get("notes") or ""
    data["notes"] = re.sub(r"\s*The hour \(10:00\) is a guess: only the day was known\.?", "", notes).strip() or None
    logger.info("slot filling: a deadline with no time is a whole-day entry")
    return type(filled).model_validate(data)


_GREETING = re.compile(r"^(\s*(?:hi|hello|dear|hey|ciao|buongiorno|gentile|caro|cara|merhaba|sayın)\s+)([^\s,!]+)", re.IGNORECASE)


def first_name(recipient: str) -> str:
    local = recipient.split("@", 1)[0] if "@" in recipient else recipient
    word = re.split(r"[\s._-]+", local.strip())[0] if local.strip() else ""
    return word[:1].upper() + word[1:].lower() if word else ""


def follow_recipient(old: BaseModel, new: BaseModel) -> BaseModel:
    """The greeting follows the recipients (2026-09-29: "no, send it to
    marianella instead" left "Hi Mirna,"; "remove giulia" left "Hi Mirna
    and Giulia,"). Only a greeting that named exactly the old recipients by
    first name is rewritten, to the new ones."""
    if "to" not in type(new).model_fields or "body" not in type(new).model_fields:
        return new
    as_list = lambda v: (v if isinstance(v, list) else [v]) if v else []  # noqa: E731
    was = [first_name(str(r)) for r in as_list(getattr(old, "to", None))]
    now = [first_name(str(r)) for r in as_list(getattr(new, "to", None))]
    if not was or not now or [w.lower() for w in was] == [n.lower() for n in now]:
        return new
    body = getattr(new, "body", "") or ""
    m = re.match(r"^(\s*(?:hi|hello|dear|hey|ciao|buongiorno|gentile|caro|cara|merhaba)\s+)([^,\n!]+?)(\s*[,!\n])", body, re.IGNORECASE)
    if m is None:
        return new
    named = [x.strip().lower() for x in re.split(r"\s*(?:,|&|\band\b|\be\b)\s*", m.group(2)) if x.strip()]
    if sorted(named) != sorted(w.lower() for w in was):
        return new
    names = [n for n in now if n]
    joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    data = new.model_dump()
    data["body"] = body[: m.start(2)] + joined + body[m.end(2):]
    return type(new).model_validate(data)


def follow_attendees(old: BaseModel, new: BaseModel) -> BaseModel:
    """An event's title drops the name of an attendee who was taken off it
    ("Reading group with Mirna Sartori and Giulia Rossi" after "remove
    giulia", 2026-09-29 mixed chains)."""
    if "attendees" not in type(new).model_fields or "title" not in type(new).model_fields:
        return new
    gone = [a for a in (getattr(old, "attendees", None) or []) if a not in (getattr(new, "attendees", None) or [])]
    title = getattr(new, "title", "") or ""
    for address in gone:
        local = str(address).split("@", 1)[0]
        parts = [p for p in re.split(r"[._-]+", local) if p]
        for name in (" ".join(parts), parts[0] if parts else ""):
            if not name:
                continue
            n = re.escape(name)
            title = re.sub(rf"\s*(?:,|and|&)\s+{n}\b|\b{n}\s+(?:and|&)\s+|\b{n}\s*,\s*", " ", title, flags=re.IGNORECASE)
    title = " ".join(title.split())
    if title == (getattr(new, "title", "") or "") or not title:
        return new
    data = new.model_dump()
    data["title"] = title
    return type(new).model_validate(data)


_ORDINAL = {"first": 0, "1": 0, "1st": 0, "second": 1, "2": 1, "2nd": 1, "third": 2, "3": 2, "3rd": 2, "last": -1}


def respell(filled: BaseModel, asked: str) -> Optional[BaseModel]:
    """A recipient's address with one part replaced by a word the person
    spelled ("2 section is not correct because it was altunen / A L T U N E N"
    turns onuq.altdian@acmetech.com.tr into onuq.altunen@acmetech.com.tr).
    The part is the one named ("second section", "2 section", "last name"),
    else the one most like the spelled word. No model call (2026-09-29: the
    model put "Altunen" beside the old address, or instead of it, or left
    it). None when nothing was spelled or no address has that part."""
    import difflib
    from ..pipeline.card_reviser import spelled_words
    spelled = spelled_words(asked)
    if not spelled:
        return None
    word = spelled[-1].lower()
    named = re.search(r"\b(first|second|third|last|1st|2nd|3rd|1|2|3)\s+(?:section|part|name|one)\b", asked or "", re.IGNORECASE)
    if named is None and re.search(r"\b(surname|last name|family name)\b", asked or "", re.IGNORECASE):
        named_index: Optional[int] = -1
    else:
        named_index = _ORDINAL.get(named.group(1).lower()) if named else None
    data = filled.model_dump()
    changed = False
    for field in ("to", "cc", "bcc", "attendees"):
        values = data.get(field)
        if not isinstance(values, list):
            continue
        for i, value in enumerate(values):
            m = re.fullmatch(r"\s*([\w.+-]+)@([\w-]+(?:\.[\w-]+)+)\s*", str(value))
            if m is None:
                continue
            parts = m.group(1).split(".")
            if len(parts) < 2:
                continue
            if named_index is not None and -len(parts) <= named_index < len(parts):
                at = named_index % len(parts)
            else:
                scores = [difflib.SequenceMatcher(None, p.lower(), word).ratio() for p in parts]
                at = max(range(len(parts)), key=lambda k: scores[k])
                if scores[at] < 0.3:
                    continue
            if parts[at].lower() == word:
                continue
            parts[at] = word
            values[i] = ".".join(parts) + "@" + m.group(2)
            changed = True
    if not changed:
        return None
    return type(filled).model_validate(data)


def retime(filled: BaseModel, asked: str, now: Optional[datetime] = None) -> Optional[BaseModel]:
    """An event with only its time of day changed, when that is all the
    words ask ("change the time to 14.30", "let's make it 15 30", "no make
    it half past two", "actually it's at 10"): the same day, the same
    length. Without am/pm the hour closest to the event's own is meant
    (half past two on a 14:00 event is 14:30). None when the words ask
    anything else. No model call, so it cannot be refused (2026-09-28
    sessions: the reviser twice called a time change not about the invite)."""
    m = _RETIME.match(asked or "")
    start = getattr(filled, "start", None)
    if m is None or "start" not in type(filled).model_fields:
        return None
    if not isinstance(start, datetime):
        # An event with no time yet: the time said, at its next occurrence
        # (2026-09-29: "change the time to 16.15" on an undated invite was
        # refused and nothing changed).
        if now is None:
            return None
        start = now.replace(hour=12, minute=0, second=0, microsecond=0)
        timeless = True
    else:
        timeless = False
    clock = parse_clock(m.group(1))
    if clock is None:
        return None
    hour, minute, ampm = clock
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    elif ampm is None and hour < 12:
        hour = min((hour, hour + 12), key=lambda h: abs(h - start.hour))
    if hour > 23 or minute > 59:
        return None
    data = filled.model_dump()
    new_start = start.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if timeless:
        if new_start <= now:
            new_start += timedelta(days=1)
        data.update(start=new_start, end=new_start + timedelta(hours=1), all_day=False)
        return type(filled).model_validate(data)
    end = data.get("end")
    data["start"] = new_start
    if isinstance(end, datetime) and end > start:
        data["end"] = new_start + (end - start)
    return type(filled).model_validate(data)


_REEND = re.compile(
    r"^\s*(?:okay |ok |so |and |please |no |now |actually |oh |sorry |wait )*"
    r"(?:(?:it |the meeting |the event )?(?:ends?|finish(?:es)?|goes until|runs until|lasts until)|make it (?:end|finish) at|until|till)"
    r"\s+(?:at\s+)?(.+?)[.!]?\s*$", re.IGNORECASE)
_RELENGTH = re.compile(
    r"^\s*(?:okay |ok |so |and |please |no |now |actually |oh |sorry |wait )*(?:make it|it (?:is|takes|lasts)|make the meeting|change it to)\s+"
    r"(an hour and a half|one and a half hours?|half an hour|an hour|one hour|two hours|(\d+(?:[.,]\d+)?)\s*(minutes?|mins?|hours?|h))"
    r"(?:\s+long)?[.!]?\s*$", re.IGNORECASE)


def reend(filled: BaseModel, asked: str) -> Optional[BaseModel]:
    """An event with only its end or its length changed ("it ends at four",
    "make it 30 minutes", "make it an hour and a half"), the start kept. No
    model call (2026-09-29 daily cases: the reviser refused "it ends at four")."""
    start = getattr(filled, "start", None)
    if not isinstance(start, datetime):
        return None
    new_end = None
    if m := _RELENGTH.match(asked or ""):
        phrase = m.group(1).lower()
        minutes = {"an hour and a half": 90, "one and a half hour": 90, "one and a half hours": 90, "half an hour": 30,
                   "an hour": 60, "one hour": 60, "two hours": 120}.get(phrase)
        if minutes is None and m.group(2):
            value = float(m.group(2).replace(",", "."))
            minutes = round(value * (60 if m.group(3).lower().startswith("h") else 1))
        if minutes and 0 < minutes <= 24 * 60:
            new_end = start + timedelta(minutes=minutes)
    elif m := _REEND.match(asked or ""):
        clock = parse_clock(m.group(1))
        if clock is not None:
            hour, minute, ampm = clock
            if ampm == "pm" and hour < 12:
                hour += 12
            elif ampm is None and hour < 12 and start.replace(hour=hour, minute=minute) <= start:
                hour += 12
            candidate = start.replace(hour=hour % 24, minute=minute, second=0, microsecond=0)
            if candidate > start:
                new_end = candidate
    if new_end is None:
        return None
    data = filled.model_dump()
    data["end"] = new_end
    return type(filled).model_validate(data)


_REDAY = re.compile(
    r"^\s*(?:let'?s |lets |let us |okay |ok |so |and |please |no |now |actually )*(?:make|move|change|put|set|shift)\s+(?:it|the meeting|the event|the day|the date)\s+"
    r"(?:to\s+|on\s+|for\s+)?(?:next\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"(?:\s+instead)?(?:,?\s+(?:at\s+)?the\s+same\s+time|\s+same\s+time)?(?:\s+instead)?[.!]?\s*$", re.IGNORECASE)


def reday(filled: BaseModel, asked: str, now: datetime) -> Optional[BaseModel]:
    """An event moved to a named weekday, same time and length, when that is
    all the words ask ("make it friday instead same time"): the next such day
    after now. No model call (2026-09-28 sessions: the reviser put
    "friday" on a Saturday)."""
    m = _REDAY.match(asked or "")
    start = getattr(filled, "start", None)
    if m is None or not isinstance(start, datetime):
        return None
    target = _WEEKDAYS.index(m.group(1).lower())
    local_now = now.astimezone(start.tzinfo) if start.tzinfo else now
    days = (target - local_now.weekday()) % 7 or 7
    day = (local_now + timedelta(days=days)).date()
    data = filled.model_dump()
    new_start = start.replace(year=day.year, month=day.month, day=day.day)
    end = data.get("end")
    data["start"] = new_start
    if isinstance(end, datetime) and end > start:
        data["end"] = new_start + (end - start)
    return type(filled).model_validate(data)


# A location that is only a web domain ("campus.example") or carries an aside that
# nothing was said ("(teleconference request not specified)") is no place.
_UNSAID_ASIDE = re.compile(r"\s*\([^)]*\b(?:not specified|unspecified|not stated|not given|unknown)\b[^)]*\)", re.IGNORECASE)
_BARE_DOMAIN = re.compile(r"^[\w-]+(?:\.[\w-]+)+$")


def clean_location(value: Optional[str]) -> Optional[str]:
    if not value:
        return value
    v = _UNSAID_ASIDE.sub("", value).strip()
    return None if not v or _BARE_DOMAIN.match(v) else v


def complete(filled: BaseModel, tz: tzinfo, meta: Optional[CapabilityMeta] = None) -> tuple[BaseModel, list[str]]:
    """The draft made well-formed, never written: a naive time is read in the
    user's zone, blank strings are empty fields, recipients are unique, and a
    required text field the model left empty gets its marked blank
    (PLACEHOLDERS) -- a blank the person sees as one, not a value.

    Until 2026-09-29 this also wrote content: an hour for an event without
    one, an end an hour after the start, sentences cut out of the notes. The
    model writes every field now ("we do not fill, llm fills it");
    those rules are checks in `problems`, and the model fixes what they find.

    Returns the draft and the names of the fields that are marked blanks.
    """
    data = filled.model_dump()
    changed = False

    def aware(value):
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=tz)
        return value

    for key in ("start", "end"):
        if key in data and data[key] is not None:
            fixed = aware(data[key])
            if fixed is not data[key]:
                data[key] = fixed
                changed = True

    for key, value in list(data.items()):
        if isinstance(value, str) and not value.strip() and type(filled).model_fields[key].default is None:
            data[key] = None
            changed = True
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            seen: list[str] = []
            for x in value:
                if x.strip() and x.strip().lower() not in {y.lower() for y in seen}:
                    seen.append(x.strip())
            if seen != value:
                data[key] = seen
                changed = True

    # "Required" is how "the component cannot render without this" is
    # already written down in the schema -- a required field has no
    # default, which is what `is_required()` reads -- so there is no
    # second list of mandatory fields to drift out of step with it.
    marked = _meta(filled, meta).placeholders
    placeholders: list[str] = []
    for key, field in type(filled).model_fields.items():
        value = data.get(key)
        if not field.is_required() or not isinstance(value, str) or value.strip():
            continue
        if key in marked:
            data[key] = marked[key]
            placeholders.append(key)
            changed = True
    return (type(filled).model_validate(data) if changed else filled), placeholders


# --- the supervisor: code finds, the model fixes (2026-09-29) -----------------
# Requirement: "every column has to be filled by the llm within the supervise of
# whisper data and the memory we have". Every rule that used to rewrite a
# draft after the model (keep the time said, the address spoken, the room
# named, cut a narrated sentence ...) now only FINDS: it is run on the draft,
# and where it would have written something else, that difference goes back
# to the model as a problem to fix. The model writes the whole draft again.

_SHOWN = 240


def _shown(value) -> str:
    if isinstance(value, datetime):
        return value.isoformat(timespec="minutes")
    if isinstance(value, list):
        return "[" + ", ".join(as_text(v) for v in value) + "]"
    text = " ".join((as_text(value) if value is not None else "(empty)").split())
    return text if len(text) <= _SHOWN else text[:_SHOWN] + "…"


def _described(have: BaseModel, want: Optional[BaseModel], why: str) -> list[str]:
    """What one check found: per field it would set differently, what the
    words or memory give and what the draft has. Text that would only be
    taken out is named as such."""
    if want is None:
        return []
    a, b = have.model_dump(), want.model_dump()
    out = []
    for key in a:
        if a.get(key) == b.get(key):
            continue
        old, new = a.get(key), b.get(key)
        if isinstance(old, str) and isinstance(new, str) and new and len(new) < len(old):
            gone = [old[i1:i2].strip() for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
                    if tag in ("delete", "replace") and old[i1:i2].strip()]
            if gone and all(len(g) > 2 for g in gone):
                out.append(f"`{key}`: {why}; take out: " + " | ".join(f"«{_shown(g)}»" for g in gone))
                continue
        out.append(f"`{key}`: {why} -- that gives {_shown(new)}; the draft has {_shown(old)}")
    return out


_LITERAL_BREAK = re.compile(r"\\n|\\t")


def _on_clock(filled: BaseModel, now: datetime) -> BaseModel:
    """The draft with its start and end on `now`'s clock (the user's zone)."""
    if now.tzinfo is None:
        return filled
    update = {}
    for key in ("start", "end"):
        value = getattr(filled, key, None)
        if isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() != now.utcoffset():
            update[key] = value.astimezone(now.tzinfo)
    return filled.model_copy(update=update) if update else filled


_PLAN_REQUEST = re.compile(r"\b(?:update|updating) the (?:project )?plan\b|\bin(?:to)? the plan\b", re.IGNORECASE)
_TASK_LINE = re.compile(r"\b(?:I will|I'll|I am going to|will (?:send|update|write|draw|work|answer|pass|prepare|finali[sz]e|forward|deliver)|to send\b)"
                        r"|\bby (?:" + "|".join(_WEEKDAYS) + r"|tomorrow|end of (?:the )?day)\b", re.IGNORECASE)


def _contained(a: str, b: str, floor: float) -> bool:
    """Whether `floor` of a's words are in b (one-sided)."""
    wa = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    wb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    return bool(wa) and len(wa & wb) / len(wa) >= floor


def plan_note_tasks(filled: BaseModel, request: str) -> list[str]:
    """The lines of a plan note that are a task or a commitment rather than
    the decision (rule 18): a first-person promise, someone's errand with a
    deadline, a "send ... by Thursday", unless the request itself states it
    (then it is the decision's own wording). 2026-10-19, every proactive run
    of the day at low and at medium effort: the model kept adding "I will
    send the draft to Francesca by Thursday" under the decision. Pure."""
    if type(filled).__name__ != "Note" or not _PLAN_REQUEST.search(request or ""):
        return []
    out: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(getattr(filled, "body", "") or "")):
        s = sentence.strip(" \t-•*")
        if len(s.split()) < 4 or not _TASK_LINE.search(s) or _contained(s, request, 0.5):
            continue
        out.append(f"`body`: «{s[:120]}» is a task or a commitment, not the decision: a plan note holds only what was "
                   f"decided, its dates and what it replaces (rule 18). Leave this line out")
    return out


def problems(filled: BaseModel, *, request: str, said: str, evidence: str, now: datetime,
             before: Optional[BaseModel] = None, spoken: str = "", meta: Optional[CapabilityMeta] = None) -> list[str]:
    """Everything the draft gets wrong against what was said and what memory
    holds, as lines the model can act on; [] when nothing. Pure: it never
    changes the draft. `said` is the person's own words, `evidence` is
    everything the draft may rest on (words, conversation, remembered
    claims, the card it revises). On an Again, `before` is the card on screen
    and `spoken` every word said to it."""
    found: list[str] = []
    meta = _meta(filled, meta)
    for key in meta.address_fields:
        for item in (getattr(filled, key, None) or []) if key in type(filled).model_fields else []:
            text = str(item).strip()
            if not _EMAIL.match(text):
                continue
            local, _, domain = text.partition("@")
            if _SUFFIX_ONLY.match(domain):
                found.append(f"`{key}`: {text} has no domain name, only a country ending ({domain}): "
                             f"the @ goes before the domain's own name{_readings_hint(text)}, or a domain memory holds")
            if _repeats_name(local, domain):
                found.append(f"`{key}`: {text} repeats the name in the domain: the domain is the company's "
                             f"(the words said with it, or a domain memory holds), not the person's name again")
            if not text.isascii():
                found.append(f"`{key}`: {text} has letters no address has: write them plainly "
                             f"({_squash_keep_dots(local)}@{domain.lower()} for {text})")
            if (m := _AT_IN_DOMAIN.match(domain.split(".", 1)[0])) and not _named_domain(domain, evidence):
                found.append(f"`{key}`: the domain «{domain}» reads like «{m.group(1)}» + the spoken \"{m.group(2)}\" + "
                             f"«{m.group(3)}»: the name may end in {m.group(1)} and the domain be "
                             f"{m.group(3)}.{domain.split('.', 1)[1]} -- decide from the words and memory")
    for key, value in unsupported_recipients(filled, evidence, meta):
        if _EMAIL.match(value):
            found.append(f"`{key}`: {value} is not what was said or remembered. Rebuild the address from the words "
                         f"as speech recognition wrote them, or from an address memory holds; or leave it out")
        elif (known := _address_for(value, evidence)) is not None:
            found.append(f"`{key}`: {value!r} is a name, and {known} is that person's address in what was said or remembered")
        elif _BROKEN_ADDRESS.search(value):
            found.append(f"`{key}`: {value!r} is an email address as speech recognition wrote it -- the spoken "
                         f"\"at\" is run into the name or lost. Write it as the address it is, with the @ where the "
                         f"name ends and the domain begins{_domain_hint(value, evidence)}{_readings_hint(value)}. "
                         f"It belongs in `{key}`, not in the text")
        else:
            found.append(f"`{key}`: {value!r} is not an email address; a person with no address goes "
                         f"{'into the body' if 'body' in type(filled).model_fields else 'into the notes'}, not here")
    # A fresh draft only: on an Again the words are a correction ("add mirna
    # as well"), not the subject.
    if before is None and (wrong := off_topic(filled, request)) is not None:
        found.append(f"`title`/`subject`: {wrong}. Write the draft about what the request says; a remembered "
                     f"claim about something else does not belong in it")
    if (conflict := schedule_conflict(filled, request, now)) is not None:
        found.append(f"the email's day or time: {conflict}")
    words = "\n".join(x for x in (request, said) if x)
    # The time checks read the draft on the person's clock: "make it 12 pm"
    # written as 12:00Z is 15:00 in Istanbul (2026-09-29 live), and read in the
    # draft's own zone it looked right.
    filled = _on_clock(filled, now)
    found += _described(filled, roll_past_weekday(filled, request, now), "that weekday is already over this week; the next one is meant")
    found += _described(filled, keep_said_day(filled, request, now), "the person said this day")
    found += _described(filled, keep_said_time(filled, request), "the person said this time")
    found += _described(filled, spoken_recipients(filled, words), "the person said this address aloud")
    found += _described(filled, said_place(filled, request), "the person named this place")
    found += _described(filled, deadline_all_day(filled, request), "a deadline with no hour said is a whole-day entry")
    found += plan_note_tasks(filled, request)
    data = filled.model_dump()
    fields = type(filled).model_fields
    cleaned = dict(data)
    for key in meta.prose_fields:
        value = data.get(key)
        if isinstance(value, str) and value:
            v = strip_narration(strip_invented_parts(strip_placeholders(strip_input_labels(value))), notes=key == "notes")
            if key in ("body", "notes"):
                v = strip_zone(v)
                if not _ABOUT_OWN_WORK.search(request or ""):
                    v = strip_dev_detail(v)
            cleaned[key] = v
    for key in ("title", "subject"):
        value = data.get(key)
        if isinstance(value, str) and value:
            cleaned[key] = strip_narration(strip_zone(value) if key == "subject" else value, title=True)
    if isinstance(data.get("location"), str) and data["location"]:
        cleaned["location"] = clean_location(data["location"])
    if cleaned != data:
        found += _described(filled, type(filled).model_validate(cleaned),
                            "this is the system talking about the task (a request narrated, a label, a placeholder, a time zone, "
                            "software detail, a place that is no place), not the draft")
    for key, value in data.items():
        if isinstance(value, str) and _LITERAL_BREAK.search(value):
            found.append(f"`{key}` holds the characters \\n where a line break belongs: write real line breaks")
    # Every field filled (rule 16): an event without a start, place, people or
    # notes, an email without a body, goes back. Which fields, and what to
    # say, is the skill's own (`CapabilityMeta.when_empty`).
    for key, what in meta.when_empty.items():
        if key in fields and is_blank(data.get(key)):
            found.append(f"`{key}` is empty: {what}")
    for key in ("attendees", "to"):
        if key in fields and not data.get(key) and _ANY_SPOKEN_ADDRESS.search(said or request or ""):
            found.append(f"`{key}` is empty, and the person gave an address: "
                         f"«{_ANY_SPOKEN_ADDRESS.search(said or request or '').group(0)}» -- write it there, rebuilt with its @")
    if "start" in fields and isinstance(data.get("start"), datetime) and not data.get("all_day"):
        start, end = data["start"], data.get("end")
        if start.hour == 0 and start.minute == 0:
            found.append("`start` is at midnight: when only the day is known, use 10:00 and say in the notes that the hour is a guess")
        if not isinstance(end, datetime) or end <= start:
            found.append("`end` is missing or not after the start: an event ends -- the length said, else one hour after the start")
    if before is not None and spoken:
        # What the words make of the card ON SCREEN, compared on the fields
        # they are about: "it ends at four" keeps the start the card had
        # (2026-09-29 live: the revision moved the whole event to 16-18, and
        # the end, computed on the revision itself, looked right).
        shown = _on_clock(before, now)
        for want, why, keys in ((retime(shown, spoken, now), "the person said this time", ("start", "end")),
                                (reend(shown, spoken), "the person said this end or length", ("start", "end")),
                                (reday(shown, spoken, now), "the person said this day", ("start", "end")),
                                (respell(shown, spoken), "the person spelled this name", ADDRESS_FIELDS)):
            if want is not None:
                target = filled.model_copy(update={k: getattr(want, k) for k in keys if k in type(filled).model_fields})
                found += _described(filled, target, why)
        found += _described(filled, follow_recipient(before, filled), "the greeting names who the message is for")
        found += _described(filled, follow_attendees(before, filled), "the title names only who still attends")
    return list(dict.fromkeys(found))


_TLD = frozenset("com org net edu gov it tr de fr uk io co www mail email gmail".split())


def lookup_words(text: str) -> list[str]:
    """The name words to ask memory about: the pieces of every address the
    person gave, as said ("serdar.aydemir.com.tr" -> serdar, aydemir;
    "onuç.altunanetacmetech.com.tr" -> onuç, altunanetacmetech), without the
    endings. Pure."""
    out: list[str] = []
    for m in _ANY_SPOKEN_ADDRESS.finditer(text or ""):
        for piece in re.split(r"[^\w]+|\s+at\s+|_", m.group(0)):
            piece = piece.strip().lower()
            if len(piece) >= 3 and piece not in _TLD and not piece.isdigit() and piece not in out:
                out.append(piece)
    return out


def _person_words(transcript: str) -> str:
    """The person's own lines ("you: ..."), without the label."""
    out = []
    for line in (transcript or "").splitlines():
        head, sep, tail = line.partition(": ")
        if sep and head.strip().lower() == "you":
            out.append(tail.strip())
    return "\n".join(out)


class SlotFilling:
    def __init__(
        self,
        registry: SkillRegistry,
        llm: Optional[LLMTiers] = None,
        gate: Optional[object] = None,
        ttl_seconds: float = DEFAULT_PROPOSAL_TTL_SECONDS,
        tz: Optional[tzinfo] = None,
        reasoning_effort: Optional[str] = None,
        lookup: Optional[Callable[[str], list[str]]] = None,
        user_name: str = "",
    ) -> None:
        self.registry = registry
        self.prompt = system_prompt(registry)
        self.llm = llm
        # The person the draft is written as (the study's persona,
        # `ASSISTANT_USER_NAME`): named to the model, so "Leonardo has the
        # signed copy" in the call becomes "I have" in the email, not a
        # third party (2026-10-19, e2e32/e2e34).
        self.user_name = user_name.strip()
        # Addresses memory holds for the people a request names (2026-09-29:
        # "in case memory holds, then no problem"): `lookup(words)` returns
        # the lines of memory that carry one. The topic search alone rarely
        # brought them.
        self.lookup = lookup
        # The draft's own effort (2026-09-28 sessions: at minimal, nano wrote
        # the request into the notes in a new wording every run).
        self.reasoning_effort = reasoning_effort
        # The user's zone: "Now" is given to the model in it (a UTC "Now"
        # made nano invent "Europe Time" on a +03:00 Mac, 2026-09-21) and
        # a naive time it returns is read in it.
        self.tz = tz or user_timezone()
        # The gate carries what memory contributed, so the proposal can
        # show it -- section 9: show the proposal with the units it was
        # drawn from.
        self.gate = gate
        self.ttl_seconds = ttl_seconds

    # The spine asks this, it does not ask which head it is running
    # (pipeline/orchestrator.py). A draft can be written from the request
    # and the conversation alone; a recall card with no claim is nothing,
    # so its composer does not set this.
    composes_without_memory = True

    # How many times a draft goes back to the model with what the checks
    # found. Each round is one T2 call; most drafts need none or one.
    supervise_rounds = 2

    def tier(self, skill=None):
        """The draft's tier. A plan note is written at "medium" effort
        whatever the default: at "low", gpt-5-mini kept listing other
        people's tasks under the decision in every proactive run of
        2026-10-19 (rule 18), and the whole-call reader already reads at
        medium for the same reason."""
        effort = self.reasoning_effort
        if skill is not None and meta_of(skill).draft_effort and effort in (None, "low", "minimal"):
            effort = meta_of(skill).draft_effort
        return (dataclasses.replace(self.llm.t2, reasoning_effort=effort)
                if effort and dataclasses.is_dataclass(self.llm.t2) else self.llm.t2)

    def supervise(self, filled: BaseModel, schema: type[BaseModel], context: str, *, request: str, said: str,
                  evidence: str, now: datetime, before: Optional[BaseModel] = None, spoken: str = "") -> BaseModel:
        """The draft checked against what was said and what memory holds
        (`problems`), and handed back to the model with what is wrong until
        nothing is, or `supervise_rounds` are spent. The model writes every
        field; this only tells it where the words disagree (2026-09-29).
        `context` is what the model was given to write the draft."""
        if self.llm is None:
            return filled
        meta = self.registry.of(schema)
        for round_ in range(self.supervise_rounds):
            found = problems(filled, request=request, said=said, evidence=evidence, now=now, before=before, spoken=spoken, meta=meta)
            if not found:
                return filled
            logger.info("SlotFilling: round %d, %d problem(s): %s", round_ + 1, len(found), " || ".join(found)[:400])
            shown = filled.model_dump_json(indent=None)
            again = self.llm.structured(
                self.tier(), self.prompt,
                f"{context}\n\nYour draft:\n{shown}\n\nIt was checked against what the person said (speech "
                f"recognition's text) and what memory holds, and these are wrong:\n"
                + "\n".join(f"- {p}" for p in found)
                + "\n\nWrite the whole draft again with these fixed and everything else kept as it was.",
                schema,
            )
            if again is None:
                logger.warning("SlotFilling: no reply to the fixes -- keeping the draft")
                return filled
            filled = again
        left = problems(filled, request=request, said=said, evidence=evidence, now=now, before=before, spoken=spoken, meta=meta)
        if left:
            logger.warning("SlotFilling: still after %d rounds: %s", self.supervise_rounds, " || ".join(left)[:400])
        return filled

    def resolve_names(self, filled: BaseModel, evidence: str) -> BaseModel:
        """A recipient given as a name becomes the address memory holds for
        that person: the exact one when a word of the name is in its name
        part (`_address_for`), else the one that sounds like it among the
        addresses in the evidence and the ones memory holds for the name
        (`address_like`, `addresses_for`). A name nothing matches stays as
        said (2026-10-13: "Hakkinawstuk" for Hakan Ozturk)."""
        data = filled.model_dump()
        changed = False
        renamed: list[tuple[str, str]] = []
        address_fields = _meta(filled, self.registry.of(filled)).address_fields
        for key in address_fields:
            value = data.get(key)
            if not value:
                continue
            items = value if isinstance(value, list) else [value]
            out = []
            for item in items:
                text = str(item).strip()
                if not text or "@" in text:
                    out.append(item)
                    continue
                name = re.split(r"\s+(?:at|from|of|in)\s+", text, 1)[0]   # "Haqqan Ashturk at Meridian Freight"
                found = _address_for(name, evidence)
                if not found:
                    # the lookup answers with addresses or with memory lines holding them
                    pool = list(dict.fromkeys(_ANY_ADDRESS.findall(evidence or "") + _ANY_ADDRESS.findall(" ".join(self.addresses_for(name)))))
                    found = address_like(name, pool)
                if found:
                    logger.info("SlotFilling: recipient %r read as %s (the address memory holds for the name)", text, found)
                    out.append(found)
                    changed = True
                    renamed.append((name, display_name_for(found, evidence + "\n" + "\n".join(self.addresses_for(name)))))
                else:
                    out.append(item)
            if changed:
                data[key] = out if isinstance(value, list) else out[0]
        # The misheard name in the body follows the recipient ("Hi Hakkinawstuk,"
        # becomes "Hi Hakan Ozturk," when memory names the address's owner).
        for misheard, display in renamed:
            if not display:
                continue
            for key, value in data.items():
                if key not in address_fields and isinstance(value, str) and misheard in value:
                    data[key] = value.replace(misheard, display)
                    changed = True
        return type(filled).model_validate(data) if changed else filled

    def addresses_for(self, words: str) -> list[str]:
        """The memory lines that hold an address for someone the words name;
        [] with no lookup or nothing found. Never raises into a draft."""
        if self.lookup is None or not (words or "").strip():
            return []
        try:
            return list(self.lookup(words))[:8]
        except Exception:
            logger.warning("SlotFilling: the address lookup failed", exc_info=True)
            return []

    def rewrite(self, content: dict, schema: type[BaseModel], context: str) -> Optional[BaseModel]:
        """The draft on screen written again by the model from `context`
        (the draft, every word said to it, memory), or None. Used when the
        card reviser gives no verdict on a change the reader heard."""
        if self.llm is None:
            return None
        return self.llm.structured(self.tier(), self.prompt,
                                   f"{context}\n\nWrite the whole draft again with every word the person said applied.",
                                   schema)

    def __call__(self, intent: Intent, ranked: list[RankedClaim]) -> Optional[Surfaceable]:
        """The draft, or None. A skill whose own code raises while its draft
        is made (its schema, a validator) ends that request with no proposal
        and an error in the log; the next request, of any skill, is unaffected."""
        try:
            return self._compose(intent, ranked)
        except Exception:
            logger.exception("SlotFilling: %r failed while its draft was made -- no proposal", intent.payload.get("skill"))
            return None

    def _compose(self, intent: Intent, ranked: list[RankedClaim]) -> Optional[Surfaceable]:
        skill = self.registry.get(str(intent.payload.get("skill", "")))
        if skill is None or self.llm is None:
            return None

        request = str(intent.payload.get("request", ""))
        # No claims is not a reason to stay silent when the user asked
        # (2026-09-23) -- the request and the conversation are enough, and
        # the proposal then says memory added nothing rather than nothing
        # at all appearing.
        claims = "\n".join(f"- {candidate.text}" for candidate in ranked) or "(nothing remembered bears on this request)"
        known = self.addresses_for(f"{request}\n{_person_words(intent.situation.recent_transcript)}")
        if known:
            claims += "\n\nAddresses memory holds for people and companies the request names:\n" + "\n".join(f"- {k}" for k in known)
        now_local = intent.situation.as_of.astimezone(self.tz)

        tier = self.tier(skill)
        # `Now:` last, deliberately: it changes on every call, and a prefix
        # cache only pays for what is identical from the first token (2026-09-23).
        writer = f"Writer: {self.user_name} (the person sending this; write as them, in the first person).\n\n" if self.user_name else ""
        prompt = (f"{writer}Request:\n{request}"
                  f"\n\nRemembered claims (the only source of fact):\n{claims}"
                  f"\n\nConversation:\n{intent.situation.recent_transcript}"
                  f"\n\nNow: {now_local.isoformat(timespec='minutes')} ({now_local.strftime('%A')}, time zone {_zone_name(self.tz, now_local)})")
        filled = self.llm.structured(tier, self.prompt, prompt, skill.schema)
        if filled is None:
            # Did not validate against the schema. No proposal at all --
            # a draft that is wrong in one detail is worse than none,
            # because a user who confirms quickly will send it.
            logger.warning("SlotFilling: response did not fit %s -- no proposal", skill.component)
            return None
        said = _person_words(intent.situation.recent_transcript)
        evidence = "\n".join([request, intent.situation.recent_transcript, claims])
        filled = self.supervise(filled, skill.schema, prompt, request=request, said=said, evidence=evidence, now=now_local)
        filled, _ = ground_addresses(filled, evidence, meta_of(skill))
        filled = self.resolve_names(filled, evidence)
        filled, placeholders = complete(filled, self.tz, meta_of(skill))

        return ActionProposal(
            intent_id=intent.id,
            expires_at=Surfaceable.expiry(self.ttl_seconds),
            skill=skill.name,
            component=skill.component,
            content=filled.model_dump(mode="json"),
            rationale=request,
            memory_uplift=getattr(self.gate, "last_uplift", "") or "",
            source_claim_ids=[candidate.claim_id for candidate in ranked],
            placeholders=placeholders,
        )
