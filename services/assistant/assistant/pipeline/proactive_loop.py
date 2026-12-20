"""The **Proactive loop** box (study mode, condition "proactive";
architecture.md section 8, "when to surface", and section 12; not drawn on
the recall or action diagram).

The third tool of the October 2026 study: the same help as a press, offered
without one. Until now every card began with the key (09-10: "the button
press is what makes the delivery wanted"), and the two boxes that would
decide on their own -- the Commitment detector and the cue Recall trigger
-- were stubs. This module is what drives them: every few seconds it reads
what was just said, and when something there is worth a card it runs the
ordinary spine with an intent the user did NOT initiate.

Not invasive is the other half, and most of it already exists downstream
for exactly this intent: the Pause gate holds the card until people stop
talking, the Blank-reminder gate drops a draft memory adds nothing to (and
fails closed), the Novelty gate drops what was just said or just shown, a
card expires on its own, and one card is up at a time. What this box adds
is restraint about asking at all:

  - nothing new said, nothing read;
  - a cheap cue test before any model call (`worth_reading`);
  - ONE small model call per new stretch of speech (`ProactiveReader`),
    whose request is checked against the words (AGENTS: every reply is
    checked against what was asked) -- an invented request is no offer;
  - never while a card is up or a press is in flight;
  - at most one offer per `min_gap_seconds`, a cool-down after a card is
    closed, and never the same request twice.

Capture runs in batch mode, so the loop pays for its own slice of
transcription the way a press does (`cover`: flush the open audio segment,
transcribe the chunks behind it).

A **hold** (2026-10-11, the study's phase 2): while the scripted call plays
the participant must get no card. Since 2026-10-14 the loop keeps reading
and *makes* the cards during the call; they go into the queue, where the
held pause gate keeps them unseen, and come out in order the moment the call
ends (the study runner holds while it plays the clip). In the remote setup
(`pipeline/voice_map.py`) the proactive block then reads nothing more
(`finished`): capture stops after the call.

The loop only exists when the assistant is started with
`ASSISTANT_STUDY_CONDITION=proactive`; otherwise no thread is created.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, create_model

from ..action.skills import BUILTIN
from ..action.skills.base import SkillRegistry, meta_of
from ..models import Situation
from .llm_tiers import LLMTiers
from .preparation import PreparationChain, PreparationContext
from .press_window import _dt, _has_words, _line
from .request_reader import invented

logger = logging.getLogger(__name__)

# `{skills}` is filled from the registry (`proactive_prompt`).
PROACTIVE_PROMPT_TEMPLATE = """You watch the last minute of speech around a person at their computer and \
decide whether their assistant should offer help now, without being asked. Offering when it \
is not wanted is an interruption, so the default answer is "nothing".

Lines starting "you:" are the person's own microphone. Lines starting "heard:" are other \
audio (a meeting, a lecturer, a call). Speech recognition cuts speech into lines at \
arbitrary points and mishears words: read the lines together.

kind:
- "offer_action": something concrete was just agreed, promised or asked that an email, a \
calendar event, a message or a note would settle -- "send me the diagram before we meet", \
"let's meet Thursday at three", "I'll write to the professor", "remind everyone about the \
deadline". It must be for the person to do (they said it, or it was asked of them or of \
their group), and specific enough to draft: who or what, and about what.
- "offer_recall": the person is trying to remember something said or seen before and has \
not got it -- "what was the deadline again", "which room did she say", "I don't remember \
the figure".
- "nothing": everything else -- talk, opinions, plans with no concrete step, something \
already done, a question someone just answered, noise, and a request withdrawn in the next \
breath ("Leonardo, can you... no, wait, Leonardo already has it. Marco, you do it": nothing \
for Leonardo). A phone call someone mentions having had is not a call to make.

skill: for "offer_action", the kind of thing to make: {skills}. Empty otherwise.

When the speech is given in two parts, "Already considered" was judged before (an offer \
may already have been made for it): it is context only. Offer only for something said in \
"New"; if "New" adds nothing to offer, the answer is "nothing". When "New" holds more than \
one thing to offer, give the latest as kind, skill and request, and each other one (at most \
two) in "others" with its own kind, skill, request and for_whom -- never two things in one \
request.

Something the person is to send or deliver later ("please send Anna the slides by Friday") is \
offered as an email to its recipient confirming it -- "Email Anna confirming that I will send \
the slides by Friday" -- with every detail said about it: a date it must state, what it must \
include. A decision someone asks to be put in a shared document ("put the seventh in the plan", \
"add it to the minutes") is "offer_action" with skill "notes", its request saying what to write \
with the dates as said: "Update the plan: the release is on the seventh, not the thirtieth".

Lines starting "seen:" are text that appeared on the person's screen -- a chat message, an \
email, a document (the app in brackets). The streams rank: the person's own words ("you:") \
come first and on their own decide what they want; "heard:" counts when someone addresses the \
person or their group; "seen:" counts only when a line is addressed to the person or asks \
something of them (a chat message with their name, a request in a message to them). \
Everything else on screen is context -- which document is open, what the names and dates \
are -- never a reason to offer, and the person's own typing is never a cue.

request: for an offer, ONE sentence in the speakers' own words saying what to draft or what \
is being recalled, keeping every name, address, date and time exactly as said. Never add \
anything that was not said. Empty for "nothing"."""

# Added when the person's name is known (the study's participant plays a
# named team member, 2026-10-12): every voice on a call is "heard:", so
# without it the reader cannot tell whose "I will" it was, and offered
# Leonardo a draft for the pricing table Marco had promised.
NAMED_PERSON = """

The person this assistant works for is called {name}. A task that someone else takes \
("I will finalise the pricing table") or that is given to someone else by name ("Marco, the \
pricing table by Wednesday") is not for {name}: answer "nothing" for it. Offer only what \
{name} said they would do, or what was asked of {name} by name or of the whole group.

for_whom: for an offer, who is to do it as the speech says: "me" when it is {name} or the \
whole group, otherwise the name said ("Daniela"). A shared document the team keeps (the plan, \
the minutes) is the group's: "me", unless someone else said they would change it. Empty for \
"nothing".

A "seen:" line addressed to {name} by name is a cue: a chat message "{name}, how many open \
tickets did I say we had?" is "offer_recall" with that question as the request."""


# The study's proactive block reads its call once, when it ends (2026-10-15,
# Requirement: "you have to show the cards after the call exactly as needed"): read a
# minute at a time, the call gave a different set of cards every run -- a note
# for "put the crash number in the update", the plan decision missed, the email
# split in two.
DIGEST_LEAD = """You read the whole transcript of a call that {name} has just attended. Lines \
starting "heard:" are the call; {name} said nothing in it. Speech recognition mishears words \
and names and cuts sentences across lines: read the lines together. Keep every name, date and \
number as said; never add anything that was not said.

The lines marked ">>" are the only ones that give you an item; every other line is context \
for an item's details (a date it must state, what it must include, the recipient's full name \
said elsewhere). Put the first item in kind "offer_action", skill "{skill}", request, for_whom \
("me") and said -- the marked line it rests on, copied -- and each other one in "others" the \
same way, in the order said. With no item, the answer is kind "nothing".

"""

# The two questions of the whole-call reading, each on the lines code marked
# (2026-10-15: asked to find the items itself, the model listed every "I
# will" as a plan note and found "that goes in the plan, not a freeze" on
# one run in five).
DIGEST_PROMPTS = {
    "email": DIGEST_LEAD + """Each marked line gives {name} something to send or deliver to someone later. Make one \
email per recipient, however many lines say it: "Email <recipient's full name> confirming \
that I will send <what> by <when>", with every detail said about it anywhere in the call.""",
    "notes": DIGEST_LEAD + """The marked lines state, and restate, ONE decision that goes in the project plan. Make \
one note for it, from all of them together: "Update the project plan: <the decision as said, \
with its dates> instead of <the proposal it replaces>". Nothing for anyone's task or deadline, \
and never a second note.""",
}

MAX_DIGEST = 4

# What gives the whole-call reading an item (2026-10-15, the bench on call D:
# asked to find the items itself, the model listed every "I will" as a plan
# note and found the decision on one run in five): a plan decision, and a
# line that gives the person something to send to a named someone.
# "decision", not "decide": "twelve minutes to notice, and the rest decide and
# roll back" (call D) is the incident's timeline, not a decision for the plan.
# Not "the plan is": "the simplified one can wait until the plan is fixed"
# (call F, 2026-10-19, e2e33) is a remark about the plan, not a decision for
# it, and it made a second note every run.
# "in the plan" without a word boundary after it: whisper wrote "Put it in the
# plan: two waves" as "in the Planity Waves", "Planety", "planet two waves",
# "Planar II" (call F, five of nine real runs, 2026-10-19), and in e2e42 it
# also dropped "the decision" at a line break, so no cue fired and the call
# got no note.
_PLAN_CUE = re.compile(r"\b(decision\b|in(to)?\s+the\s+plan|the\s+plan\s+(says|stays)\b)", re.IGNORECASE)
# The template words every item of a kind shares, taken off before two items
# are compared for the same matter (2026-10-15: "Update the project plan:"
# alone made two notes "the same matter").
_TEMPLATE = re.compile(r"^(?:update the (?:project )?plan:?|email .{1,60}? confirming that i will)\s*", re.IGNORECASE)
_SEND_CUE = re.compile(r"\b(send(s|ing)?|e-?mails?|mails?|forwards?|delivers?|shares?)\b", re.IGNORECASE)
_LABEL = re.compile(r"^(?:heard|you|seen(?:\s*\([^)]*\))?):\s*")


def cue_lines(transcript: str, name: Optional[str]) -> tuple[list[str], list[int], list[int]]:
    """The call's lines without their labels, and which of them give the
    whole-call reading an item: a plan decision (`_PLAN_CUE`), and something
    for the person to send to a named someone -- a line with a send verb and
    a name that is not the person's, the person named on it or the line
    before (whisper cuts "Leonardo, please send Andrea Moretti." / "Incident
    summary by Tuesday." across lines). Pure."""
    lines = [_LABEL.sub("", l).strip() for l in (transcript or "").splitlines() if l.strip()]
    first = (name or "").split()[0].lower() if (name or "").strip() else ""
    plan = [i for i, l in enumerate(lines) if _PLAN_CUE.search(l)]
    email: list[int] = []
    for i, l in enumerate(lines):
        # The send verb may sit at the end of the line before (e2e38, call F:
        # "Leonardo, then I send my..." / "the signed DPA to Matteo Colombo"),
        # and it must lead to the recipient -- "send Francesca ...", "to Matteo
        # ..." -- or "that is what the email says" marks the distractor.
        around = " ".join(lines[max(0, i - 1):i + 1])
        if not _sent_to_someone(around, _names_in(l) - {first}):
            continue
        if not first or _named_like(first, around):
            email.append(i)
    return lines, plan, email


_SEND_TO = re.compile(r"\b(?:send(?:s|ing)?|e-?mails?|mails?|forwards?|delivers?|shares?)\s+(?:(?:him|her|them|me|us|it|the|a|an|my|our|your|that|this)\s+)?([A-Z][a-z]{2,})"
                      r"|\bto\s+([A-Z][a-z]{2,})")


def _sent_to_someone(text: str, recipients: set[str]) -> bool:
    """Whether the text gives someone something to send to one of
    `recipients` (the names on the line itself, the person's excluded): a
    send verb (`_SEND_CUE`) somewhere in it, and after a send verb or "to"
    one of those names. Pure."""
    if not recipients or not _SEND_CUE.search(text):
        return False
    return any((m.group(1) or m.group(2)).lower() in recipients for m in _SEND_TO.finditer(text))


def _named_like(first: str, text: str) -> bool:
    """Whether the person's first name is in the text, as whisper may have
    written it: exact, or a word of four letters or more that sounds like
    it -- three in five letters shared (the ratio slot filling uses for a
    misheard recipient) or the same last four letters, the stressed ending
    whisper keeps (2026-10-19, e2e32: "So, Giannardo." for "So, Leonardo").
    Pure."""
    import difflib
    if re.search(rf"\b{re.escape(first)}\b", text, re.IGNORECASE):
        return True
    f = first.lower()
    return any(difflib.SequenceMatcher(None, f, w).ratio() >= 0.6 or (len(f) >= 4 and w.endswith(f[-4:]))
               for w in re.findall(r"[a-z]{4,}", text.lower()))


def clusters(marks: list[int], gap: int = 3) -> list[list[int]]:
    """Marked lines near each other are one item said in several breaths: a
    decision announced, then restated two lines on ("here is the decision ...
    second reviewer" / "no Fridays. That goes in the plan", call D; "the
    release is on the seventh" / "put the seventh in the plan", call E)."""
    out: list[list[int]] = []
    for i in sorted(marks):
        if out and i - out[-1][-1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def marked(lines: list[str], marks: list[int]) -> str:
    return "\n".join((">> " if i in marks else "   ") + l for i, l in enumerate(lines))


def _quotes(said: str, line: str, floor: float = 0.6) -> bool:
    """Whether `said` quotes `line`, whole or in part: six in ten of the
    quote's words are the line's, one-sided, so a long whisper line quoted
    in part still counts (a quote of under four words does not). Pure."""
    ws = set(re.findall(r"[a-z0-9]+", (said or "").lower()))
    wl = set(re.findall(r"[a-z0-9]+", (line or "").lower()))
    return len(ws) >= 4 and len(ws & wl) / len(ws) >= floor


def grounded(skill: str, request: str, said: str, marked_lines: list[str], name: Optional[str]) -> Optional[str]:
    """Why an offer of the whole-call reading does not rest on a marked line,
    or None: `said` must quote one of them -- half the words of both
    (`same_words`), or six in ten of the quote's own words found in one
    line or in two adjacent ones (2026-10-19, e2e24: the email to Matteo
    was refused because the model quoted part of a long whisper line) --
    and an email's request must name a recipient who is not the person."""
    from .raw_memory import same_words
    said = " ".join((said or "").split())
    if not said:
        return "no line of the call given"
    pairs = [f"{a} {b}" for a, b in zip(marked_lines, marked_lines[1:])]
    if not any(same_words(said, line, 0.5) or _quotes(said, line) for line in marked_lines) \
            and not any(_quotes(said, pair) for pair in pairs):
        return "the line is not one marked"
    if skill == "email":
        first = (name or "").split()[0].lower() if (name or "").strip() else ""
        if not (_names_in(request) - {first}):
            return "no recipient named"
    return None


def proactive_prompt(registry: SkillRegistry) -> str:
    """The proactive reader's prompt for the skills registered: each `skill`
    value, with what it means where the skill says so."""
    skills = ", ".join(f'"{s.name}" ({meta_of(s).proactive_gloss})' if meta_of(s).proactive_gloss else f'"{s.name}"' for s in registry.skills())
    return PROACTIVE_PROMPT_TEMPLATE.replace("{skills}", skills)


@functools.lru_cache(maxsize=None)
def offer_models(names: tuple[str, ...]) -> tuple[type[BaseModel], type[BaseModel]]:
    """(ProactiveOffer, ProactiveReading) with `skill` one of the registered
    names, in the order registered. The class names never change: they are
    part of the cache key of a model call. Cached, so the same names give the
    same class objects."""
    offer = create_model(
        "ProactiveOffer",
        kind=(Literal["offer_action", "offer_recall", "nothing"], "nothing"),
        # The line of the call the offer rests on, copied (the whole-call
        # reading, 2026-10-15): code checks it is one of the lines it marked.
        said=(str, ""),
        skill=(Literal[("", *names)], ""),
        request=(str, ""),
        # Who is to do it, as the speech says: "me" for the person themselves or
        # their group, else the name said. The prompt asks for it when the person
        # is named (NAMED_PERSON); code refuses another's task on it (2026-10-13:
        # "Daniela to add alert thresholds by Wednesday" was offered to Leonardo
        # with the rule in the prompt alone).
        for_whom=(str, ""),
    )
    reading = create_model(
        "ProactiveReading", __base__=offer,
        __doc__="""The latest offer, and the others the same new speech held (2026-10-15:
    "the release notes draft should say the seventh. Put the seventh in the
    plan" was one stretch; offering the latest only lost the plan update).""",
        others=(list[offer], []),
    )
    return offer, reading


# With the four built-in skills: what a reader built without a registry uses.
PROACTIVE_PROMPT = proactive_prompt(BUILTIN)
ProactiveOffer, ProactiveReading = offer_models(BUILTIN.order())


MAX_OTHERS = 2


# Words that make a stretch of speech worth one model call: something to do,
# a time or a person to do it with, or someone searching their memory.
_CUE = re.compile(
    r"\b(send|email|e-mail|mail|write to|reply|forward|invite|schedule|book|meet|meeting|call|remind|reminder|deadline|due|"
    r"submit|deliver|hand in|note|let's|i'll|i will|we'll|we will|we should|we need to|you should|can you|could you|"
    r"put|in the plan|the minutes|update|"
    r"tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|next week|"
    r"what was|what did|which|when is|when was|who said|remember|recall|again|forgot|forget)\b",
    re.IGNORECASE,
)


_OWN = frozenset({"", "me", "i", "myself", "us", "we", "our", "group", "the group", "everyone", "all", "team", "the team", "the whole group"})


_FIRST_PERSON = re.compile(r"^\s*(?:i|i'll|i will|i am|i'm|i can|i've|i'd|let me|i would)\b", re.IGNORECASE)
_FIRST_PERSON_WORDS = re.compile(r"\b(?:i|i'll|i'm|i've|i'd|me|my|mine)\b", re.IGNORECASE)

_DOER_FIRST = re.compile(r"^\s*([A-Z][a-z]+)(?:\s+[A-Z][a-z]+)?\s+(?:to\s+\w+|adds?|will|should|is\s+to|has\s+to|must|sends?|writes?|prepares?|finali[sz]es?)\b")


def someone_else(for_whom: str, name: str, request: str = "") -> bool:
    """Whether the task is another person's: `for_whom` names someone who is
    not the person (by first name); or, with `for_whom` left empty, the
    request itself opens with another person as the doer ("Daniela to add
    the alert thresholds by Wednesday", 2026-10-13: the reader left for_whom
    empty and the card came). "me" and the group are the person's own."""
    first = (name or "").split()[0].lower() if (name or "").strip() else ""
    if not first:
        return False
    who = " ".join((for_whom or "").lower().split())
    if who and who not in _OWN:
        return first not in who
    if who in _OWN and who:
        return False
    m = _DOER_FIRST.match(request or "")
    return bool(m) and m.group(1).lower() != first and m.group(1).lower() not in _NOT_NAMES


def _names_in(text: str) -> set[str]:
    """Capitalised words after the first word of each sentence, lower-cased:
    the people and products a request is about."""
    out: set[str] = set()
    for sentence in re.split(r"[.!?]\s+", text or ""):
        words = sentence.split()
        for w in words[1:]:
            bare = w.strip("\",.;:()'")
            if bare[:1].isupper() and bare.isalpha() and len(bare) > 2 and bare.lower() not in _NOT_NAMES:
                out.add(bare.lower())
    return out


_MATTER_STOP = frozenset({"about", "after", "before", "with", "that", "this", "from", "into", "than", "then", "them", "they",
                          "their", "there", "what", "when", "where", "which", "will", "would", "should", "could", "please",
                          "send", "email", "mail", "write", "confirm", "tell", "ask", "him", "her", "the", "and", "for"})


def _matter_of(text: str) -> set[str]:
    """The content words of a request minus its names and the words every
    request has, stemmed to five letters so "releases" meets "release"."""
    names = _names_in(text)
    out: set[str] = set()
    for w in re.findall(r"[a-zA-Z][a-zA-Z'-]*", (text or "").lower()):
        w = w.strip("'-")
        if len(w) > 3 and w not in _MATTER_STOP and w not in _NOT_NAMES and w not in names:
            out.add(w[:5])
    return out


def _same_matter(a: str, b: str, floor: float = 0.3) -> bool:
    """Two requests about the same thing: of the content words the two have
    between them, at least three in ten are shared (Jaccard). Requests with
    no content words beyond their names are judged by the names alone."""
    wa, wb = _matter_of(a), _matter_of(b)
    if not wa or not wb:
        return True
    return len(wa & wb) / len(wa | wb) >= floor


_NOT_NAMES = frozenset({"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
                        "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"})


_DELIVER_FIRST = re.compile(r"^\s*(?:send|deliver|share|forward|pass|get|e-?mail)\b", re.IGNORECASE)
_LEAD_IN = re.compile(r"^\s*(?:(?:then|so|and|ok|okay|yes|please|now|right)\b,?\s*|[A-Z][a-z]+,\s*)+", re.IGNORECASE)


def as_confirmation(request: str) -> str:
    """An email offer for something the person is to send later, as an email
    confirming it (2026-10-15: "Send Francesca the release notes draft this
    week" was drafted as the release notes themselves, then as a plan update;
    the task is to confirm the draft comes by Thursday). Unchanged when it
    already confirms or is not a deliverable."""
    text = _LEAD_IN.sub("", " ".join((request or "").split()))
    if not text or not _DELIVER_FIRST.match(text) or "confirm" in text.lower():
        return request
    text = re.sub(r"^\s*e-?mail\b", "send", text, flags=re.IGNORECASE)
    return "Confirm by email that I will " + text[0].lower() + text[1:]


def worth_reading(text: str, name: Optional[str] = None) -> bool:
    """Whether new speech or screen text holds any cue at all: a cue word,
    or the person's own name (a line addressed to them). Pure; no model."""
    if _CUE.search(text or ""):
        return True
    first = (name or "").split()[0] if (name or "").strip() else ""
    return bool(first) and re.search(rf"\b{re.escape(first)}\b", text or "", re.IGNORECASE) is not None


SCREEN_MIN_WORDS = 4      # shorter lines are menus, labels and buttons
SCREEN_MEMORY = 400       # lines remembered as already seen
SCREEN_MAX_NEW = 30       # new lines one reading is given, the ones with the person's name first


# Windows never read as screen text: the assistant's own (its cards would read
# as cues for themselves) and the player of the study's scripted call (its
# frames are the meeting window's names and title, noise; 2026-10-13:
# "we do not want noise at that time").
IGNORED_APPS = ("proninv", "quicktime player")


def screen_lines(frames: list[dict[str, Any]], *, own_app: str = "proninv", name: Optional[str] = None,
                 min_words: int = SCREEN_MIN_WORDS) -> list[tuple[str, str, str]]:
    """The lines of text on the screen as (time, app, line), oldest first:
    the frames' text split into lines, whitespace folded, lines shorter than
    `min_words` dropped unless they carry the person's name, and the
    assistant's own window left out altogether (its cards would read as
    cues for themselves). Pure."""
    first = (name or "").split()[0].lower() if (name or "").strip() else ""
    out: list[tuple[str, str, str]] = []
    for frame in sorted(frames, key=lambda f: str(f.get("start_time") or "")):
        app = str(frame.get("app_name") or "").strip()
        where = (app + " " + str(frame.get("window_name") or "")).lower()
        if any(ignored in where for ignored in (own_app.lower(), *IGNORED_APPS) if ignored):
            continue
        for raw in str(frame.get("text") or "").splitlines():
            line = " ".join(raw.split())
            if not line:
                continue
            words = re.findall(r"[^\W\d_]{2,}", line)
            if len(words) < min_words and not (first and first in line.lower()):
                continue
            out.append((str(frame.get("start_time") or ""), app, line))
    return out


LEAK_SECONDS = 20.0   # a line on the microphone within this of the same line on the speakers


def without_leakage(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The turns with the speakers' leakage taken off the microphone: a
    microphone line that says what a speaker line says within LEAK_SECONDS
    came out of the laptop's speakers and into its microphone, not from
    the person (2026-10-13: the call's "I will add the alert thresholds" read
    as the person's own promise). Such a line is relabelled as heard."""
    from .raw_memory import same_words
    outputs = [t for t in turns if str(t.get("device_type") or "").lower() != "input"]
    out: list[dict[str, Any]] = []
    for t in turns:
        if str(t.get("device_type") or "").lower() == "input":
            at = _dt(t["start_time"])
            text = str(t.get("text") or "")
            if any(abs((at - _dt(o["start_time"])).total_seconds()) <= LEAK_SECONDS and same_words(text, str(o.get("text") or ""), 0.5)
                   for o in outputs):
                t = {**t, "device_type": "output", "leaked": True}
        out.append(t)
    return out


def _card_summary(card: Any) -> Optional[dict[str, Any]]:
    """The card an offer made, as the experimenter's view shows it: its id,
    kind, component and a title or first line. None for no card."""
    if card is None:
        return None
    get = (lambda k: card.get(k)) if isinstance(card, dict) else (lambda k: getattr(card, k, None))
    content = get("content") or {}
    if hasattr(content, "model_dump"):
        content = content.model_dump()
    title = ""
    if isinstance(content, dict):
        title = str(content.get("title") or content.get("subject") or "")
        if not title and content.get("to"):
            title = "to " + ", ".join(str(t) for t in (content.get("to") or []))
    text = str(get("text") or "")
    return {"id": str(get("id") or "")[:8] or None, "kind": get("kind"), "component": get("component"),
            "title": (title or text)[:140] or None}


def _card_field(card: Any, key: str) -> Any:
    if card is None:
        return None
    return card.get(key) if isinstance(card, dict) else getattr(card, key, None)


def _card_id(card: Any) -> str:
    return str(_card_field(card, "id") or "")


def _target(card: Any) -> str:
    """Whom or what a proposal is for: its component and recipients, or its
    component and title when it has none (a note, an event). "" when the
    card says neither."""
    component = str(_card_field(card, "component") or "")
    content = _card_field(card, "content") or {}
    if hasattr(content, "model_dump"):
        content = content.model_dump()
    if not component or not isinstance(content, dict):
        return ""
    to = sorted(" ".join(str(t).lower().split()) for t in (content.get("to") or []) if str(t).strip())
    if to:
        return f"{component}:{','.join(to)}"
    title = " ".join(str(content.get("title") or "").lower().split())
    return f"{component}:{title}" if title else ""


def _screen_line(item: dict[str, Any]) -> str:
    app = str(item.get("app_name") or "").strip()
    return f"seen ({app}): {item['text']}" if app else f"seen: {item['text']}"


class ProactiveReader:
    """One T1 call on a window of speech. The last window's reading is kept,
    so the two triggers that share it cost one call between them."""

    def __init__(self, llm: Optional[LLMTiers], reasoning_effort: Optional[str] = "low", model: Optional[str] = None,
                 name: Optional[str] = None, registry: Optional[SkillRegistry] = None) -> None:
        self.llm = llm
        self.reasoning_effort = reasoning_effort
        self.name = (name or "").strip() or None
        registry = BUILTIN if registry is None else registry
        self.prompt = proactive_prompt(registry) + (NAMED_PERSON.format(name=self.name) if self.name else "")
        self.schema = offer_models(registry.order())[1]
        # Its own model chain when set (2026-10-06: gpt-5-nano reads the
        # room, five times cheaper than the mini that writes the card); else
        # the T1 model like every other reading.
        self.model = (model or "").strip() or None
        self._last: tuple[str, ProactiveReading, str] = ("", ProactiveReading(), "nothing read yet")
        self.refused: list[tuple[str, str, str]] = []

    def _tier(self):
        tier = self.llm.t1
        if dataclasses.is_dataclass(tier):
            changes = {}
            if self.reasoning_effort:
                changes["reasoning_effort"] = self.reasoning_effort
            if self.model:
                changes["model"] = self.model
            if changes:
                return dataclasses.replace(tier, **changes)
        return tier

    def __call__(self, window: str) -> ProactiveReading:
        return self.read(window)[0]

    def digest(self, transcript: str) -> tuple[ProactiveReading, str]:
        """(reading, why) for a whole call that has just ended. Code marks the
        lines that give an item (`cue_lines`); one question per kind, on the
        call with its marks, the two in parallel; every item checked
        (`invented`, `grounded`), one email per recipient, one note per
        matter; the first offer, the rest in `others`."""
        import concurrent.futures
        transcript = (transcript or "").strip()
        self.refused = []   # (skill, request, why) of this reading, for the bench
        if not transcript or self.llm is None:
            return ProactiveReading(), ("nothing said" if not transcript else "no model")
        lines, plan, email = cue_lines(transcript, self.name)
        # one question for the emails; one per decision (a cluster of marked
        # lines), each answered with one note
        asks = ([("email", email)] if email else []) + [("notes", c) for c in clusters(plan)]
        if not asks:
            return ProactiveReading(), "no line gives the person anything to send or a decision for the plan"
        tier = self._tier()
        if dataclasses.is_dataclass(tier) and getattr(tier, "reasoning_effort", None) in (None, "low", "minimal"):
            tier = dataclasses.replace(tier, reasoning_effort="medium")   # a whole call, read once

        def ask(skill: str, marks: list[int]):
            prompt = DIGEST_PROMPTS[skill].format(name=self.name or "the person", skill=skill)
            return self.llm.structured(tier, prompt, f"The whole call, oldest first:\n{marked(lines, marks)}", ProactiveReading)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(asks))) as pool:
            replies = list(pool.map(lambda a: ask(*a), asks))
        kept: list[ProactiveOffer] = []
        first = (self.name or "").split()[0].lower() if (self.name or "").strip() else ""
        for (skill, marks), reply in zip(asks, replies):
            if reply is None:
                continue
            # the line quoted may be a marked line or its neighbour: whisper cuts a
            # sentence across lines, and the decision's words sat on the line next
            # to "put the seventh in the plan" (e2e20, 2026-10-15)
            near = sorted({j for i in marks for j in (i - 1, i, i + 1) if 0 <= j < len(lines)})
            marked_lines = [lines[j] for j in near]
            for o in [reply, *(reply.others or [])]:
                request = " ".join((o.request or "").split())
                if o.kind != "offer_action" or not request or (o.skill and o.skill != skill):
                    continue
                why = invented(request, transcript) or grounded(skill, request, o.said, marked_lines, self.name)
                if why is None and skill == "email" and any(k.skill == "email" and (_names_in(k.request) - {first}) & (_names_in(request) - {first}) for k in kept):
                    why = "a second email to the same person"
                if why is None and skill == "notes" and any(k.skill == "notes" and _same_matter(_TEMPLATE.sub("", k.request), _TEMPLATE.sub("", request)) for k in kept):
                    why = "a second note on the same matter"
                if why is not None:
                    logger.warning("ProactiveReader: refused %r from the call: %s", request[:80], why)
                    self.refused.append((skill, request, why))
                    continue
                # for_whom is "me" by the question asked (the person's own emails,
                # the group's plan); the reader once put the recipient there and
                # the right email was refused as "Andrea's task" (e2e17).
                kept.append(ProactiveOffer(kind="offer_action", skill=skill, request=request, for_whom="me", said=o.said))
                if skill == "notes" or len(kept) >= MAX_DIGEST:
                    break   # one note per decision
        if not kept:
            return ProactiveReading(), "nothing to offer"
        return ProactiveReading(**kept[0].model_dump(), others=kept[1:]), "read the call"

    def read(self, window: str, fresh: Optional[str] = None) -> tuple[ProactiveReading, str]:
        """(reading, why). A reading that fails its checks is "nothing".
        `fresh` is the part of the window not judged before; given, the model
        is shown the two parts apart and may only offer for the new one
        (2026-10-05 live: after a cool-down it offered the old request again)."""
        window = (window or "").strip()
        fresh = (fresh or "").strip()
        if window == self._last[0]:
            return self._last[1], self._last[2]
        nothing = ProactiveReading()
        if not window or self.llm is None:
            out = (nothing, "nothing said" if not window else "no model")
        else:
            earlier = window[: -len(fresh)].strip() if fresh and fresh != window and window.endswith(fresh) else ""
            shown = (f"Already considered (context only):\n{earlier}\n\nNew:\n{fresh}" if earlier
                     else f"The last minute, oldest first:\n{window}")
            reply = self.llm.structured(self._tier(), self.prompt, shown, self.schema)
            request = " ".join((reply.request if reply is not None else "").split())
            if reply is None:
                out = (nothing, "no reply")
            elif reply.kind == "nothing":
                out = (nothing, "nothing to offer")
            elif not request:
                out = (nothing, f"kind {reply.kind!r} with no request")
            elif (why := invented(request, window)) is not None:
                logger.warning("ProactiveReader: refused %r: %s", request[:80], why)
                out = (nothing, f"invented: {why}")
            else:
                out = (type(reply)(kind=reply.kind, skill=reply.skill if reply.kind == "offer_action" else "", request=request,
                                        for_whom=" ".join((reply.for_whom or "").split()),
                                        others=self._others(reply, window, request)), "read the window")
        self._last = (window, out[0], out[1])
        return out

    @staticmethod
    def _others(reply: ProactiveReading, window: str, main: str) -> list[ProactiveOffer]:
        """The other offers of a reading, each checked as the main one is: an
        empty, repeated or invented request is dropped."""
        kept: list[ProactiveOffer] = []
        seen = {" ".join(main.lower().split())}
        for o in (reply.others or [])[:MAX_OTHERS]:
            request = " ".join((o.request or "").split())
            key = request.lower()
            if o.kind == "nothing" or not request or key in seen:
                continue
            if (why := invented(request, window)) is not None:
                logger.warning("ProactiveReader: refused another offer %r: %s", request[:80], why)
                continue
            seen.add(key)
            kept.append(type(o)(kind=o.kind, skill=o.skill if o.kind == "offer_action" else "", request=request,
                                       for_whom=" ".join((o.for_whom or "").split())))
        return kept


class ProactiveLoop:
    """`tick()` is the whole behaviour and is what the tests drive; `start()`
    only calls it on a timer in a daemon thread.

    `read(start, end)` returns turns ({start_time, end_time, text,
    device_type, ...}), `cover(start, end)` makes sure that stretch is
    transcribed, `busy()` says a card is up or a press is running, and
    `offer(reading, situation)` runs the spine and returns the card that
    went to the queue, or None.
    """

    def __init__(
        self,
        read: Callable[[datetime, datetime], list[dict[str, Any]]],
        reader: ProactiveReader,
        offer: Callable[[ProactiveReading, Situation], Any],
        busy: Callable[[], bool],
        cover: Optional[Callable[[datetime, datetime], Any]] = None,
        observe: Optional[Callable[[Situation], None]] = None,
        see: Optional[Callable[[datetime, datetime], list[dict[str, Any]]]] = None,
        withdraw: Optional[Callable[[str], Any]] = None,
        own_app: str = "proninv",
        every_seconds: float = 15.0,
        window_seconds: float = 60.0,
        min_gap_seconds: float = 60.0,
        cooldown_seconds: float = 120.0,
        catch_up_seconds: float = 300.0,
        settle_seconds: float = 6.0,
        max_wait_seconds: float = 45.0,
        now: Optional[Callable[[], datetime]] = None,
        log: Optional[Callable[..., Any]] = None,
        preparation: Optional[PreparationChain] = None,
    ) -> None:
        self.read, self.reader, self.offer, self.busy = read, reader, offer, busy
        # When unasked assistance may start being prepared (preparation.py,
        # architecture v2): asked once per round after the minimum gap and the
        # cool-down, before reading. None or empty: every round reads, as in v1.
        self.preparation = preparation
        self._readings: list[datetime] = []     # when each reading was made, for the policies
        self.cover, self.observe = cover, observe
        # The screen (2026-10-13): `see(start, end)` returns frames; a line
        # is read once (`_seen`), and the last few stay in the window as
        # context (`_seen_recent`). The assistant's own window is never read.
        self.see, self.own_app = see, own_app
        self._seen: dict[str, bool] = {}
        self._seen_recent: list[dict[str, Any]] = []
        self._screen_had_lines = False
        # Lines put on the screen by the study runner (the participant page's
        # team chat, POST /study/seen): read once, even after the call, when
        # capture is stopped (2026-10-15).
        self._posted: list[dict[str, Any]] = []
        # A round or the call's reading under way: a key-only press in the
        # press condition waits for what it is making (2026-10-19).
        self.working = False
        # Cards made while held, (offer, card id, target): a later card for the
        # same recipient or document replaces them with one merged card
        # (2026-10-15: the email to Francesca came twice, "by Thursday" and
        # "say the seventh"). `withdraw(card_id)` takes a waiting card back.
        self.withdraw = withdraw
        # The study's proactive block (remote voice, 2026-10-15): while the call
        # plays nothing is offered; when it ends the whole call is read once
        # (`digest`) and its cards come out in order. Set by the app.
        self.digest_calls = False
        self._held_cards: list[tuple[ProactiveOffer, str, str]] = []
        self._made_card: Any = None
        self.every_seconds = every_seconds
        self.window_seconds = window_seconds
        self.min_gap_seconds = min_gap_seconds
        self.cooldown_seconds = cooldown_seconds
        # How far back the loop reaches for speech it has not judged yet: what
        # was said while a card was up or during a hold is read afterwards
        # (2026-10-05 live: "let's meet Thursday at three", said during the
        # cool-down, was otherwise never offered).
        self.catch_up_seconds = catch_up_seconds
        # Speech is judged at a pause, not mid-sentence: while the newest words
        # are younger than `settle_seconds` the loop waits (2026-10-05 live: it
        # read "each group has to send the arc to Professor Marini before the"
        # and the rest of the sentence was merged into the next offer). Someone
        # who never pauses is read anyway after `max_wait_seconds`.
        self.settle_seconds = settle_seconds
        self.max_wait_seconds = max_wait_seconds
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._log = log or (lambda *a, **k: None)
        self._read_until: Optional[datetime] = None     # speech up to here has been judged
        self._last_offer: Optional[datetime] = None
        self._closed_at: Optional[datetime] = None
        self._offered: set[str] = set()
        # (when, request) of the offers made: a second request about the same
        # person minutes later is a repeat (2026-10-12 dry run: the email to
        # Nadia was followed by a note "tell Nadia the release dates").
        self._recent_offers: list[tuple[datetime, str, str]] = []
        self.same_person_minutes = 5.0
        self.held = False
        self.finished = False   # the study's proactive block after its call: read nothing more
        # What would have been offered during a hold: (reading, situation),
        # oldest first, never the same request twice.
        self._deferred: list[tuple[ProactiveReading, Situation, Optional[datetime]]] = []
        # When the words behind the offer in flight were heard (the end of
        # the newest line the reader judged), for the study's latency
        # (spoken sentence -> card, 2026-10-12). Read by the app's `offer`.
        self.last_heard_at: Optional[datetime] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last: str = "not run yet"
        # What the loop decided, for the experimenter's live view (2026-10-14,
        # Requirement: "we have to be able to see whether the system is producing
        # something or not and it is shown or not"). In memory only: the
        # request text is content, so it never reaches the study log.
        self.trace: collections.deque = collections.deque(maxlen=40)
        self._tick_reading: Optional[ProactiveReading] = None
        self._tick_card: Optional[dict[str, Any]] = None

    # -- what the app tells the loop ----------------------------------

    def note_closed(self) -> None:
        """A card was closed or rejected: stay quiet for the cool-down."""
        self._closed_at = self._now()

    def hold(self, on: bool) -> None:
        """Offer nothing while on; on release, offer what was set aside."""
        if on != self.held:
            self._log("proactive_hold", on=on, deferred=len(self._deferred))
        self.held = on

    @property
    def deferred(self) -> int:
        return len(self._deferred)

    def post_seen(self, app: str, text: str) -> None:
        """A line the study runner put on the participant's screen (the team
        chat). Capture reads no screen in a study session, so the runner is
        the screen for its own page; the line is read at the next round."""
        text = " ".join((text or "").split())
        if text:
            at = self._now().isoformat()
            self._posted.append({"start_time": at, "end_time": at, "text": text, "device_type": "screen",
                                 "app_name": (app or "").strip()})

    def _take_posted(self) -> list[dict[str, Any]]:
        posted, self._posted = self._posted, []
        if posted:
            self._seen_recent = self._seen_recent + posted
        return posted

    # -- one round -------------------------------------------------------

    _QUIET = ("nothing said", "nothing new", "no cue", "listening: speech is still arriving", "held: the call is read when it ends",
              "after the call: nothing is read")   # the quiet rounds after a call once pushed the call's own reading out of the trace

    @property
    def has_posted(self) -> bool:
        """A line on the screen not read yet (it is read at the next round)."""
        return bool(self._posted)

    def tick(self) -> str:
        self._tick_reading, self._tick_card = None, None
        self.working = True
        try:
            self.last = self._tick()
        finally:
            self.working = False
        if self.last not in self._QUIET or self._tick_reading is not None:
            r = self._tick_reading
            self.trace.append({
                "at": self._now().isoformat(timespec="seconds"), "verdict": self.last,
                "kind": r.kind if r else None, "skill": r.skill if r else None, "for_whom": r.for_whom if r else None,
                "request": r.request if r else None, "card": self._tick_card, "held": self.held, "deferred": len(self._deferred),
            })
        return self.last

    def _tick(self) -> str:
        now = self._now()
        if self.finished and not self._posted:
            # The study's proactive block after its call (2026-10-14): nothing is
            # captured any more; the cards were made during the call. Only a line
            # the runner puts on the screen (the chat) is still read.
            return "after the call: nothing is read"
        # A press under way: the person's own words are its request, never a cue.
        # A card on screen no longer stops the reading: a new offer waits in the
        # queue behind it (2026-10-14; `busy` is the press alone since then).
        if self.busy():
            return "busy: a press is running"
        if self._last_offer is not None and (now - self._last_offer).total_seconds() < self.min_gap_seconds:
            return "held: an offer was made a moment ago"
        if self._closed_at is not None and (now - self._closed_at).total_seconds() < self.cooldown_seconds:
            return "held: a card was just closed"
        reach = self.window_seconds
        if self._read_until is not None:
            reach = max(reach, min((now - self._read_until).total_seconds() + 10.0, self.catch_up_seconds))
        start = now - timedelta(seconds=reach)
        if self.held and self.digest_calls:
            # Transcribe as the call goes, so its end is read at once; judge
            # nothing until it ends.
            if self.cover is not None:
                try:
                    self.cover(start, now)
                except Exception as exc:
                    logger.info("ProactiveLoop: transcription call failed: %s", exc)
            return "held: the call is read when it ends"
        turns: list[dict[str, Any]] = []
        if not self.finished:
            if self.cover is not None:
                try:
                    self.cover(start, now)
                except Exception as exc:  # the words then arrive with the background sweep
                    logger.info("ProactiveLoop: transcription call failed: %s", exc)
            try:
                turns = [t for t in self.read(start, now) if _has_words(t)]
            except Exception as exc:
                logger.info("ProactiveLoop: could not read what was said: %s", exc)
                return "unreadable"
            turns.sort(key=lambda t: _dt(t["start_time"]))
            turns = without_leakage(turns)
        deferred = self._deferred_by_policy(turns, now)
        if deferred is not None:
            return deferred
        # While the cards are held the scripted call is playing full screen:
        # nothing on the screen is for the person then, and the frames are
        # the meeting window. The screen is read again once the hold ends.
        seen_new = self._new_on_screen(start, now) if not self.held and not self.finished else []
        if not self.held:
            seen_new = seen_new + self._take_posted()
        if not turns and not seen_new:
            return "nothing new" if self._screen_had_lines else "nothing said"
        fresh = [t for t in turns if self._read_until is None or _dt(t.get("end_time") or t["start_time"]) > self._read_until]
        window = "\n".join([_line(t) for t in turns] + [_screen_line(x) for x in self._seen_recent])
        situation = Situation(as_of=now, recent_transcript=window)
        if self.observe is not None and turns:
            self.observe(situation)   # the Pause gate's clock: speech is still arriving
        if not fresh and not seen_new:
            return "nothing new"
        if fresh:
            latest = max(_dt(t.get("end_time") or t["start_time"]) for t in turns)
            unread_for = (now - min(_dt(t["start_time"]) for t in fresh)).total_seconds()
            if (now - latest).total_seconds() < self.settle_seconds and unread_for < self.max_wait_seconds:
                return "listening: speech is still arriving"
            self._read_until = latest
        else:
            latest = max(_dt(x["start_time"]) for x in seen_new)
        fresh_text = "\n".join([str(t.get("text", "")) for t in fresh] + [x["text"] for x in seen_new])
        if not worth_reading(fresh_text, self.reader.name):
            return "no cue"
        self._readings.append(now)
        reading, why = self.reader.read(window, fresh="\n".join([_line(t) for t in fresh] + [_screen_line(x) for x in seen_new]))
        if reading.kind == "nothing":
            return f"nothing: {why}"
        self._tick_reading = reading
        verdicts = [self._consider(o, fresh, seen_new, situation, latest, now)
                    for o in [reading, *reading.others]]
        return "; ".join(verdicts)

    def _deferred_by_policy(self, turns: list[dict[str, Any]], now: datetime) -> Optional[str]:
        """The preparation policies' answer for this round: None to go on, or
        the round's verdict when one defers it. Asked only when a policy is
        registered and something was said that is not read yet; the speech
        stays unread (`_read_until` is not moved) and a later round reads it.
        The Pause gate still hears it: the initiative policies' clock must
        not stop because preparation waits."""
        if self.preparation is None or not self.preparation.names() or not turns:
            return None
        unread = [t for t in turns if self._read_until is None or _dt(t.get("end_time") or t["start_time"]) > self._read_until]
        if not unread:
            return None
        window = "\n".join([_line(t) for t in turns] + [_screen_line(x) for x in self._seen_recent])
        situation = Situation(as_of=now, recent_transcript=window)
        if self.observe is not None:
            self.observe(situation)
        ctx = PreparationContext(
            now=now, situation=situation,
            unread_since=min(_dt(t["start_time"]) for t in unread),
            last_heard=max(_dt(t.get("end_time") or t["start_time"]) for t in turns),
            readings=tuple(self._readings),
            signals=getattr(self.preparation.signals, "view", lambda: self.preparation.signals)(),
        )
        decision = self.preparation.decide(ctx)
        if decision.skips:
            return f"deferred by {decision.policy}: {decision.reason}"
        return None

    def _consider(self, reading: ProactiveOffer, fresh: list[dict[str, Any]], seen_new: list[dict[str, Any]],
                  situation: Situation, latest: datetime, now: datetime) -> str:
        """One offer of a reading through the checks, then made (or not)."""
        logger.info("ProactiveLoop: read %s skill=%r for_whom=%r request=%r", reading.kind, reading.skill, reading.for_whom, reading.request[:120])
        if self.reader.name and someone_else(reading.for_whom, self.reader.name, reading.request):
            self._log("proactive_skipped", offer=reading.kind, why=f"someone else's task ({reading.for_whom.strip()})")
            return f"nothing: {reading.for_whom.strip()}'s task, not {self.reader.name}'s"
        if not fresh and seen_new and self.reader.name:
            first = self.reader.name.split()[0].lower()
            if not any(first in x["text"].lower() for x in seen_new):
                # The screen alone is a cue only when it names the person
                # (2026-10-13: the participant page's own instruction, "write
                # the weekly update while the tasks come in", came as a card).
                self._log("proactive_skipped", offer=reading.kind, why="screen lines not addressed to the person")
                return "nothing: on screen, but not addressed to the person"
        if reading.kind == "offer_action" and _FIRST_PERSON.match(reading.request) and not any(
                t.get("device_type") == "input" and _FIRST_PERSON_WORDS.search(str(t.get("text") or "")) for t in fresh):
            # "I will add the alert thresholds by Wednesday" came over the
            # speakers: the person's own voice is the microphone, so a
            # first-person promise nobody said into it is someone else's
            # (2026-10-13, the calibration run: the reader called it "me").
            self._log("proactive_skipped", offer=reading.kind, why="a first-person commitment heard on the speakers")
            return "nothing: a promise someone else made on the speakers"
        if reading.kind == "offer_action" and reading.skill == "email":
            reading = reading.model_copy(update={"request": as_confirmation(reading.request)})
        key = " ".join(reading.request.lower().split())
        if key in self._offered:
            return "held: already offered"
        merging = self.held and reading.kind == "offer_action" and self.withdraw is not None
        earlier = self._repeat_of(reading.request, now)
        if earlier is not None and not (merging and earlier[2] == reading.skill):
            # While held, a second request about the same thing in the same form
            # is merged into the waiting card instead (below): its details count.
            # The same thing in another form (a note about the email just
            # offered, 2026-10-15) is a repeat.
            self._offered.add(key)
            return "held: about the same person as a recent offer"
        if self.held:
            # The call is playing: the card is made now, from the window just read,
            # and waits unseen in the queue until the call ends (the pause gate is
            # held). 2026-10-14: before, the reading was set aside and rebuilt at
            # the end, one a round, and the third card of a call never showed.
            self._offered.add(key)
            self._log("proactive_held_offer", offer=reading.kind)
            verdict = self._make_offer(reading, situation, heard_at=latest)
            if merging:
                verdict = self._merge_held(reading, situation, latest, verdict)
            return verdict + " (held until the call ends)"
        if self.busy():
            return "busy: a card came up meanwhile"
        self._offered.add(key)
        return self._make_offer(reading, situation, heard_at=latest)

    def call_transcript(self, start: datetime, end: datetime) -> str:
        """The call of [start, end] as the whole-call reading sees it: the
        rows in order, the speakers' leakage off the microphone, one line
        each ("heard: ..."). Also what `GET /study/transcript` returns, so a
        call heard once can be replayed to the reading without the speakers
        (2026-10-15: test on the whisper memory, not the call)."""
        try:
            turns = sorted((t for t in self.read(start, end) if _has_words(t)), key=lambda t: _dt(t["start_time"]))
        except Exception as exc:
            logger.warning("ProactiveLoop: could not read the call: %s", exc)
            turns = []
        return "\n".join(_line(t) for t in without_leakage(turns))

    def digest(self, start: datetime, end: datetime) -> str:
        """The call that played in [start, end], read once now that it has
        ended: an email per recipient and a plan note per decision, offered in
        the order said (the queue shows them one by one)."""
        self._tick_reading, self._tick_card = None, None
        self.working = True
        try:
            return self._digest(start, end)
        finally:
            self.working = False

    def _digest(self, start: datetime, end: datetime) -> str:
        transcript = self.call_transcript(start, end)
        reading, why = self.reader.digest(transcript)
        if reading.kind == "nothing":
            verdict = f"the call: nothing: {why}"
        else:
            self._tick_reading = reading
            now = self._now()
            situation = Situation(as_of=now, recent_transcript=transcript)
            verdicts = []
            for o in [reading, *reading.others]:
                if self.reader.name and someone_else(o.for_whom, self.reader.name, o.request):
                    verdicts.append(f"nothing: {o.for_whom}'s task")
                    continue
                if o.skill == "email":
                    o = o.model_copy(update={"request": as_confirmation(o.request)})
                key = " ".join(o.request.lower().split())
                if key in self._offered or self._repeat_of(o.request, now) is not None:
                    verdicts.append("held: a repeat")
                    continue
                self._offered.add(key)
                verdicts.append(self._make_offer(o, situation, heard_at=end))
            verdict = "the call: " + "; ".join(verdicts)
        self._log("proactive_digest", offers=len([reading, *reading.others]) if reading.kind != "nothing" else 0)
        self.trace.append({"at": self._now().isoformat(timespec="seconds"), "verdict": verdict,
                           "kind": reading.kind, "skill": reading.skill, "for_whom": reading.for_whom,
                           "request": " | ".join(o.request for o in [reading, *reading.others]) if reading.kind != "nothing" else None,
                           "card": self._tick_card, "held": self.held, "deferred": 0})
        self.last = verdict
        return verdict

    def _merge_held(self, reading: ProactiveOffer, situation: Situation, latest: datetime, verdict: str) -> str:
        """A card made while held for the same recipient or document as a card
        already waiting: both are taken back and one card is made from the two
        requests together, in the order they were said (2026-10-15: the email
        to Francesca came twice, "by Thursday" and "say the seventh", and the
        participant would have had to send two)."""
        card_id, target = _card_id(self._made_card), _target(self._made_card)
        if not card_id or not target:
            return verdict
        earlier = next((h for h in self._held_cards if h[2] == target), None)
        if earlier is None:
            self._held_cards.append((reading, card_id, target))
            return verdict
        first, first_id, _ = earlier
        for cid in (first_id, card_id):
            try:
                self.withdraw(cid)
            except Exception:  # a card that cannot be taken back stays; the merge still shows
                logger.warning("ProactiveLoop: could not take back card %s", cid, exc_info=True)
        self._held_cards.remove(earlier)
        merged = ProactiveOffer(kind=reading.kind, skill=first.skill or reading.skill, for_whom=first.for_whom or reading.for_whom,
                                request=f"{first.request.rstrip('. ')}. {reading.request}")
        self._log("proactive_merged", offer=reading.kind)
        out = self._make_offer(merged, situation, heard_at=latest)
        merged_id, merged_target = _card_id(self._made_card), _target(self._made_card)
        if merged_id and merged_target:
            self._held_cards.append((merged, merged_id, merged_target))
        return out + " (merged with the earlier card)"

    def _new_on_screen(self, start: datetime, now: datetime) -> list[dict[str, Any]]:
        """The lines that appeared on the screen in [start, now] and were not
        read before, as turn-like rows ({start_time, text, device_type:
        "screen", app_name}); they also join `_seen_recent`, the context the
        next readings see. [] without a screen or when it cannot be read."""
        self._screen_had_lines = False
        if self.see is None:
            return []
        try:
            frames = self.see(start, now)
        except Exception as exc:
            logger.info("ProactiveLoop: could not read the screen: %s", exc)
            return []
        fresh: list[dict[str, Any]] = []
        lines = screen_lines(frames, own_app=self.own_app, name=self.reader.name)
        self._screen_had_lines = bool(lines)
        for ts, app, line in lines:
            key = line.lower()
            if key in self._seen:
                continue
            self._seen[key] = True
            while len(self._seen) > SCREEN_MEMORY:
                self._seen.pop(next(iter(self._seen)))
            fresh.append({"start_time": ts, "end_time": ts, "text": line, "device_type": "screen", "app_name": app})
        # A full window is hundreds of lines (2026-10-13: 201 distinct lines of
        # one window buried the one chat question, and the reader said
        # "nothing"). The lines that name the person come first, and one
        # reading is given at most SCREEN_MAX_NEW; the rest are counted as
        # seen, context the person's own screen already holds.
        first = (self.reader.name or "").split()[0].lower() if (self.reader.name or "").strip() else ""
        fresh.sort(key=lambda r: 0 if first and first in r["text"].lower() else 1)
        fresh = fresh[:SCREEN_MAX_NEW]
        # the context the reading sees: up to twelve older lines, then every new one
        self._seen_recent = self._seen_recent[-12:] + fresh
        return fresh

    def _about_a_recent_person(self, request: str, now: datetime) -> bool:
        return self._repeat_of(request, now) is not None

    def _repeat_of(self, request: str, now: datetime) -> Optional[tuple[datetime, str, str]]:
        """The offer (when, request, skill) this request repeats, or None: one
        made in the last
        `same_person_minutes`: it shares a name with it AND is about the same
        matter (2026-10-12: the same email to Nadia came twice because the
        second request also named her company, and "every name" was too
        strict; 2026-10-13: a name alone was too loose -- a scripted call has
        the same four people in every task, and the plan update after the
        email to Nadia was dropped as "the same person"). Names: capitalised
        words that are not sentence starts; a request with none is never a
        repeat. The matter: the content words beyond the names, three in
        ten of the two requests' shared (`_same_matter`)."""
        names = _names_in(request)
        if not names:
            return None
        self._recent_offers = [o for o in self._recent_offers
                               if (now - o[0]).total_seconds() <= self.same_person_minutes * 60]
        for offer in self._recent_offers:
            if names & _names_in(offer[1]) and _same_matter(request, offer[1]):
                return offer
        return None

    def _make_offer(self, reading: ProactiveOffer, situation: Situation, deferred: bool = False,
                    heard_at: Optional[datetime] = None) -> str:
        self._recent_offers.append((self._now(), reading.request, reading.skill))
        self.last_heard_at = heard_at
        if self._tick_reading is None:
            self._tick_reading = reading
        card = self.offer(reading, situation)
        self._made_card = card
        self._tick_card = _card_summary(card)
        if card is None:
            self._log("proactive_no_card", offer=reading.kind, deferred=deferred or None)
            return f"{reading.kind}: nothing to show"
        self._last_offer = self._now()
        return f"{reading.kind}: offered" + (" (deferred)" if deferred else "")

    # -- the timer ---------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return

        def run() -> None:
            while not self._stop.wait(self.every_seconds):
                try:
                    result = self.tick()
                    if result.endswith("offered") or result.startswith(("nothing:", "offer_")):
                        logger.info("ProactiveLoop: %s", result)
                except Exception:  # one bad round must not end the loop
                    logger.warning("ProactiveLoop: a round failed", exc_info=True)

        self._thread = threading.Thread(target=run, name="proactive-loop", daemon=True)
        self._thread.start()
        logger.info("ProactiveLoop: started (every %.0f s, window %.0f s)", self.every_seconds, self.window_seconds)

    def stop(self) -> None:
        self._stop.set()
