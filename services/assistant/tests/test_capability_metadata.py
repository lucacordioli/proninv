"""A capability carries its own knowledge (2026-11-15: step R1 of the
architectural validation; `CapabilityMeta` in action/skills/base.py, the
extension surface in assistant/extension_api.py).

Before this step a fifth skill had to edit thirteen existing files
(experiments/architectural-validation/baseline). Four things are pinned here:

(a) with the four built-in skills, every prompt and response schema that
    names the skills is byte for byte what it was -- the references below are
    copied from the code at the base commit, the prompts as their
    source text;
(b) a fifth skill defined in this file, with a list of objects in its schema,
    registered through `ExtensionAPI`, is named by the readers, routed, filled,
    revised, shown and logged with its items intact, with no pipeline code
    patched;
(c) a capability that collides with a registered one, and an extension that
    is broken, are refused with an error that says which;
(d) `ASSISTANT_EXTENSIONS` loads a module from outside the package.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import uuid4

import pytest
from conftest import FakeLLM, FakeMemory, make_claim
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ValidationError
from test_press_routing import RoutingWindow

from assistant.action import slot_filling
from assistant.action.action_proposal import ActionProposal
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.commitment_detector import _ACTION_CUES, SpokenRequestTrigger, action_cues
from assistant.action.execution import DryRunExecutor
from assistant.action.skill_router import SkillChoice, SkillRouter
from assistant.action.skills import BUILTIN, CalendarEvent
from assistant.action.skills.base import as_text, is_blank, is_nested
from assistant.action.slot_filling import SlotFilling, complete, off_topic, problems
from assistant.app import create_app, default_registry
from assistant.extension_api import CapabilityMeta, ExtensionAPI, ExtensionError, SkillRegistry, load_extensions
from assistant.models import Intent
from assistant.pipeline import card_layout, card_reviser, proactive_loop, request_reader, study_log
from assistant.pipeline.card_reviser import CardReviser, check_revision, proposal_revision, shared_with_card
from assistant.pipeline.proactive_loop import NAMED_PERSON, ProactiveReader
from assistant.pipeline.request_reader import RequestReader
from assistant.pipeline.study_log import StudyLog
from assistant.pipeline.wizard import Wizard

# --- the reference: what the code held before the refactor ----------------------

OLD_READER_PROMPT = """You read the last minute of speech around a person who just pressed their \
assistant's button, and say what they want from the assistant now.

Lines starting "you:" are the person's own microphone. Lines starting "heard:" are other \
audio (a lecturer, a call, a video) and are never the person's request, though they can \
give it context. Other labels are speakers the recognizer could not place. Speech \
recognition cuts speech into lines at arbitrary points and mishears words: read the \
person's lines together as one continuous stream of speech.

kind:
- "do": they want something made or sent -- an email, a calendar event or invite, a \
reminder, a note, a message. An email address or a person named together with \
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

skill: for "do", the kind of thing to make -- "email" (an email), "calendar" (an event, an \
invite, a meeting, an appointment, a reminder at a time), "messaging" (a chat message: a \
text, WhatsApp, Slack), "notes" (a note to themselves). A different kind than the card on \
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

OLD_PROACTIVE_PROMPT = """You watch the last minute of speech around a person at their computer and \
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

skill: for "offer_action", the kind of thing to make: "email", "calendar" (an event, a \
meeting, a reminder at a time), "messaging", "notes". Empty otherwise.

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

OLD_SLOT_PROMPT = """You fill in a draft action from what was actually established in \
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
   support -- a draft the person has to complete by hand is the failure here. An event: \
   title, start, end, location, attendees, notes (what it is for, a few points), url. An \
   email: to, cc when someone is to be copied, subject, body. For example: a request that says "before the next lecture" and a claim that says when \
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
   title or a subject is the failure. An event: a title that says what it is about; a \
   start and an end (the day and time said or remembered; with no day said, the next \
   working day at 10:00, and the notes say it is a proposal; the length said, else one \
   hour); the location said or remembered, else "Online" for a meeting with someone \
   remote; every person named as an attendee, by address; notes with what it is for and \
   two or three points from the words and the claims. An email: to (every person named, \
   by address), a subject, and a body that greets the person it goes to and says what \
   the request asks, with what memory holds on the subject. A deadline with no hour \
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

OLD_REVISE_PROMPT = """You revise a small card an assistant showed someone, using what they said to it.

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
- A draft (an email, an event, a note, a message) is about its fields: words that give a time, a day, a place, a recipient, an attendee, a subject or a title are about the draft. "Change the time to 16.15" moves the start to 16:15 on the same day and the end with it, keeping the length; a time said with a dot (16.15) is 16:15. The change goes into the field it is about and nowhere else -- never into the notes or the body as "time changed" or "as requested".
- When the card is shown as points, return the points one per line, in order, with any new point on its own line -- no bullet characters.
- Return only the card's content: never the labels "title:" or "points", never the title itself as a line.
- The words come from speech recognition, and you write every field, so rebuild what was meant: an email address said aloud arrives as "name at domain.com", with the "at" run into the name ("altunanetacmetech.com.tr" is altunan@acmetech.com.tr) or lost ("serdar.aydemir.com.tr"). Write it as a real address with @ in the field it belongs to; a name spelled letter by letter is spelled that way. "9 30" is 9:30.
- The remembered claims, when given, are what memory holds about the card: use them for what the words leave open (a colleague's address at the same company, the room of a meeting), never against what was said."""


class RequestReading(BaseModel):
    kind: Literal["do", "summary", "change", "ask", "nothing"] = "nothing"
    skill: Literal["", "email", "calendar", "messaging", "notes"] = ""
    request: str = ""


class ProactiveOffer(BaseModel):
    kind: Literal["offer_action", "offer_recall", "nothing"] = "nothing"
    # The line of the call the offer rests on, copied (the whole-call
    # reading, 2026-10-15): code checks it is one of the lines it marked.
    said: str = ""
    skill: Literal["", "email", "calendar", "messaging", "notes"] = ""
    request: str = ""
    # Who is to do it, as the speech says: "me" for the person themselves or
    # their group, else the name said. The prompt asks for it when the person
    # is named (NAMED_PERSON); code refuses another's task on it (2026-10-13:
    # "Daniela to add alert thresholds by Wednesday" was offered to Leonardo
    # with the rule in the prompt alone).
    for_whom: str = ""


class ProactiveReading(ProactiveOffer):
    """The latest offer, and the others the same new speech held (2026-10-15:
    "the release notes draft should say the seventh. Put the seventh in the
    plan" was one stretch; offering the latest only lost the plan update)."""
    others: list[ProactiveOffer] = []


OLD_VERBS = (
    ("calendar", ("remind me to", "reminder", "schedule", "book a", "put in my calendar", "calendar", "invite ",
                  "invitation", "appointment", "meeting with", "set up a meeting")),
    ("email", ("email", "e-mail", "mail ")),
    ("messaging", ("message", "text ", "ping ", "slack", "whatsapp")),
    ("notes", ("note", "write down", "jot", "keep this", "remember that")),
)
OLD_ACTION_CUES = (
    "email", "e-mail", "send", "draft", "reply to", "write to", "forward",
    "schedule", "book a", "set up a meeting", "put in my calendar",
    "add to my calendar", "calendar invite", "invite",
    "remind me to", "make a note", "take a note", "note down",
    "write a note", "write down", "jot down", "note that", "save a note", "add a note",
    "to my calendar", "in my calendar", "on my calendar", "to the calendar",
    "message", "text ",
)
OLD_PLACEHOLDERS = {
    "CalendarEvent": {"title": "(untitled event)"},
    "EmailDraft": {"subject": "(no subject)", "body": "(nothing to say yet)"},
    "Note": {"title": "(untitled)", "body": "(empty note)"},
    "Message": {"text": "(nothing to say yet)"},
}
OLD_PROSE_FIELDS = ("body", "notes", "text")
OLD_ADDRESS_FIELDS = ("to", "cc", "bcc", "attendees")
OLD_CONTENT_KEYS = frozenset({"text", "transcript", "request", "message", "body", "subject", "title", "content", "corrected", "note", "said"})
OLD_CARD_LINE_FIELDS = ("to", "cc", "subject", "title", "start", "attendees", "location")
OLD_EMPTY_EVENT = [
    "`start` is empty: the day and time said or remembered, else propose the next working day "
    "at 10:00 and say in the notes it is a proposal",
    "`location` is empty: the place said or remembered, else \"Online\" for a meeting with someone remote",
    "`notes` is empty: what the event is for, and two or three points from the words and the claims",
]

NOW = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)   # a Monday
TOKEN = "abc123"


def names(registry) -> tuple[str, ...]:
    return registry.order()


def swap(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


# --- (a) with the four built-in skills nothing a model is sent has changed ------


def test_the_prompts_that_name_the_skills_are_the_old_ones_byte_for_byte() -> None:
    for registry in (BUILTIN, default_registry()):
        assert request_reader.reader_prompt(registry) == OLD_READER_PROMPT
        assert proactive_loop.proactive_prompt(registry) == OLD_PROACTIVE_PROMPT
        assert slot_filling.system_prompt(registry) == OLD_SLOT_PROMPT
        assert card_reviser.revise_prompt(registry) == OLD_REVISE_PROMPT
    # the names tests and scripts import are the same text
    assert request_reader.READER_PROMPT == OLD_READER_PROMPT and proactive_loop.PROACTIVE_PROMPT == OLD_PROACTIVE_PROMPT
    assert slot_filling.SYSTEM_PROMPT == OLD_SLOT_PROMPT and card_reviser.REVISE_PROMPT == OLD_REVISE_PROMPT
    # and so is what each stage sends, built on the daemon's registry or on none
    for registry in (None, default_registry()):
        assert RequestReader(None, registry=registry).prompt == OLD_READER_PROMPT
        assert ProactiveReader(None, registry=registry).prompt == OLD_PROACTIVE_PROMPT
        assert ProactiveReader(None, name="Leonardo", registry=registry).prompt == OLD_PROACTIVE_PROMPT + NAMED_PERSON.format(name="Leonardo")
        assert SlotFilling(registry or BUILTIN).prompt == OLD_SLOT_PROMPT
        assert CardReviser(None, registry=registry).prompt == OLD_REVISE_PROMPT


def test_the_response_schemas_that_name_the_skills_are_the_old_ones() -> None:
    new = {"RequestReading": request_reader.RequestReading, "ProactiveOffer": proactive_loop.ProactiveOffer,
           "ProactiveReading": proactive_loop.ProactiveReading}
    for old in (RequestReading, ProactiveOffer, ProactiveReading):
        made = new[old.__name__]
        assert made.__name__ == old.__name__, "the class name is part of a model call's cache key"
        assert json.dumps(made.model_json_schema()) == json.dumps(old.model_json_schema()), old.__name__
        assert list(made.model_fields) == list(old.model_fields)
    assert request_reader.RequestReading.model_json_schema()["properties"]["skill"]["enum"] == ["", "email", "calendar", "messaging", "notes"]
    # the daemon's registry gives the very same class objects, so a model scripted by class still answers
    registry = default_registry()
    assert RequestReader(None, registry=registry).schema is request_reader.RequestReading
    assert ProactiveReader(None, registry=registry).schema is proactive_loop.ProactiveReading
    assert proactive_loop.offer_models(names(registry)) == (proactive_loop.ProactiveOffer, proactive_loop.ProactiveReading)


def test_each_builtin_skill_declares_exactly_what_the_pipeline_hard_coded() -> None:
    registry = default_registry()
    assert tuple(SkillRouter(registry)._verbs()) == OLD_VERBS, "the verbs, calendar before email"
    assert slot_filling.PLACEHOLDERS == OLD_PLACEHOLDERS
    assert {s.component: dict(s.meta.placeholders) for s in registry.skills()} == OLD_PLACEHOLDERS
    assert slot_filling.ADDRESS_FIELDS == OLD_ADDRESS_FIELDS and card_reviser._PROSE_FIELDS == OLD_PROSE_FIELDS
    assert study_log._CONTENT_KEYS == OLD_CONTENT_KEYS == study_log.content_keys(registry)
    for skill in registry.skills():
        fields = skill.schema.model_fields
        # the one list every draft was walked with, cut to the fields the draft has
        assert skill.meta.prose_fields == tuple(k for k in OLD_PROSE_FIELDS if k in fields), skill.name
        assert skill.meta.address_fields == tuple(k for k in OLD_ADDRESS_FIELDS if k in fields), skill.name
        assert skill.meta.line_fields == tuple(k for k in OLD_CARD_LINE_FIELDS if k in fields), skill.name
    assert [s.name for s in registry.skills() if s.meta.draft_effort] == ["notes"] and registry.get("notes").meta.draft_effort == "medium"


def test_the_cue_words_are_the_old_ones_and_one_group_stands_elsewhere() -> None:
    """The one thing not kept to the letter: the cues are now each skill's
    own, joined skill by skill, so the calendar's "to my calendar" group
    stands with the calendar's other cues instead of after the notes' ones.
    The same words make a request; only which of two cues heard is named in
    the trace can differ."""
    cues = action_cues(default_registry())
    assert cues == _ACTION_CUES and sorted(cues) == sorted(OLD_ACTION_CUES) and len(cues) == len(OLD_ACTION_CUES)
    moved = ("to my calendar", "in my calendar", "on my calendar", "to the calendar")
    assert [c for c in cues if c not in moved] == [c for c in OLD_ACTION_CUES if c not in moved]
    for said in ("add that to my calendar", "write a note that the armband uses EMG", "send it", "text him"):
        assert SpokenRequestTrigger(said).cue() == SpokenRequestTrigger(said, cues=OLD_ACTION_CUES).cue()


def test_an_event_left_empty_gets_the_same_three_lines_in_the_same_order() -> None:
    found = problems(CalendarEvent(title="Kickoff"), request="create the kickoff", said="", evidence="create the kickoff", now=NOW)
    assert [p for p in found if " is empty: " in p] == OLD_EMPTY_EVENT


# --- (b) a fifth skill, defined here, with a list of objects ---------------------


class Thing(BaseModel):
    text: str = Field(description="One thing to take.")
    packed: bool = Field(default=False, description="True only when it was said to be packed already.")


class PackingList(BaseModel):
    """The PackingList component's props: the first schema that nests a model."""

    title: str = Field(description="What the list is for, a few words.")
    where: Optional[str] = Field(default=None, description="Where the trip goes, when said.")
    items: list[Thing] = Field(default_factory=list, description="One item per thing to take, in the order said.")


class PackingSkill:
    name = "packing"
    component = "PackingList"
    description = "Make a packing list: a titled list of things to take, each ticked off when packed."
    meta = CapabilityMeta(
        noun="a packing list",
        reader_gloss="a list of things to take",
        proactive_gloss="a list of things to take",
        revise_hint=", and so are words that add, drop or tick off an item of a packing list",
        verbs=("packing list",),
        cues=("packing list",),
        fill_fields="A packing list: title, and one item per thing to take.",
        fill_every="A packing list: a title that says what it is for, and one item for each thing named.",
        placeholders={"title": "(untitled list)"},
        when_empty={"items": "one item for each thing to take the request names, in the order said"},
        line_fields=("title", "items"),
        content_keys=("title", "where"),
    )

    @property
    def schema(self):
        return PackingList

    def execute(self, content: BaseModel) -> str:
        raise NotImplementedError("No packing backend is configured.")


REQUEST = "make a packing list for the trip to Rome: passport, charger and umbrella"
ROME = PackingList(title="Rome trip", items=[Thing(text="Passport"), Thing(text="Charger"), Thing(text="Umbrella")])
ROME_CONTENT = {"title": "Rome trip", "where": None, "items": [{"text": "Passport", "packed": False}, {"text": "Charger", "packed": False},
                                                              {"text": "Umbrella", "packed": False}]}


def registry5():
    """The daemon's registry with the fifth skill added the way an extension adds it."""
    registry = default_registry()
    ExtensionAPI(registry).register_capability(PackingSkill())
    return registry


def build(said: str = f"you: {REQUEST}", correction: str = "", answers=None, **extra):
    registry = registry5()
    llm = FakeLLM({
        ActionQueryDraft: ActionQueryDraft(query="the trip to Rome"),
        UpliftVerdict: UpliftVerdict(uplift=False, what=""),
        PackingList: ROME,
        **(answers or {}),
    })

    class NoLiveSituation:
        def current(self):
            return None

    app = create_app(memory=FakeMemory([make_claim(text="the trip to Rome is on the seventh")]), llm=llm,
                     live_source=NoLiveSituation(), registry=registry, executor=DryRunExecutor(), similarity_floor=0.0,
                     press_window=RoutingWindow(said, correction), **extra)
    return TestClient(app), llm


def press(client, **extra):
    return client.post("/press", json={"kind": "auto", **extra}).json()


def test_registering_it_touches_no_other_registry() -> None:
    registry = registry5()
    assert names(registry) == ("email", "calendar", "messaging", "notes", "packing")
    assert names(BUILTIN) == names(default_registry()) == ("email", "calendar", "messaging", "notes")
    assert RequestReader(None).prompt == OLD_READER_PROMPT and "packing" not in slot_filling.SYSTEM_PROMPT
    assert "- packing: Make a packing list" in registry.catalogue(), "the router's model is shown it"


def test_the_readers_schemas_and_prompts_name_it() -> None:
    registry = registry5()
    reader, unasked = RequestReader(None, registry=registry), ProactiveReader(None, registry=registry)
    for schema, name in ((reader.schema, "RequestReading"), (unasked.schema, "ProactiveReading")):
        assert schema.__name__ == name
        assert schema.model_json_schema()["properties"]["skill"]["enum"] == ["", "email", "calendar", "messaging", "notes", "packing"]
        assert schema(skill="packing").skill == "packing"
    assert unasked.schema.model_json_schema()["$defs"]["ProactiveOffer"]["properties"]["skill"]["enum"][-1] == "packing"
    with pytest.raises(ValidationError):
        request_reader.RequestReading(skill="packing")   # the built-in one is untouched
    # the prompts are the old ones with its own words added where the skills are listed, and nothing else
    expected = swap(OLD_READER_PROMPT, "a note, a message. An email address", "a note, a message, a packing list. An email address")
    expected = swap(expected, '"notes" (a note to themselves). A different', '"notes" (a note to themselves), "packing" (a list of things to take). A different')
    assert reader.prompt == expected
    assert unasked.prompt == swap(OLD_PROACTIVE_PROMPT, '"messaging", "notes". Empty otherwise.',
                                  '"messaging", "notes", "packing" (a list of things to take). Empty otherwise.')
    expected = swap(OLD_SLOT_PROMPT, "subject, body. For example:", "subject, body. A packing list: title, and one item per thing to take. For example:")
    expected = swap(expected, "with what memory holds on the subject. A deadline",
                    "with what memory holds on the subject. A packing list: a title that says what it is for, and one item for each thing named. A deadline")
    assert SlotFilling(registry).prompt == expected
    expected = swap(OLD_REVISE_PROMPT, "(an email, an event, a note, a message)", "(an email, an event, a note, a message, a packing list)")
    expected = swap(expected, 'or a title are about the draft. "Change',
                    'or a title are about the draft, and so are words that add, drop or tick off an item of a packing list. "Change')
    assert CardReviser(None, registry=registry).prompt == expected


def test_it_is_routed_by_its_verb_and_by_the_models_choice(situation) -> None:
    registry = registry5()
    llm = FakeLLM({SkillChoice: SkillChoice(skill="email")})
    by_verb = SkillRouter(registry, llm=llm)(Intent(kind="action", situation=situation, reason="test", user_initiated=True, payload={"request": REQUEST}))
    assert by_verb.payload["skill"] == "packing" and llm.calls == [], "the verb decided, no model call"

    llm = FakeLLM({SkillChoice: SkillChoice(skill="packing")})
    asked = Intent(kind="action", situation=situation, reason="test", user_initiated=True, payload={"request": "what I must take to Rome: passport and charger"})
    assert SkillRouter(registry, llm=llm)(asked).payload["skill"] == "packing" and llm.calls == [("T1", "SkillChoice")]
    # without it registered the same choice is refused: the router is constrained to its registry
    assert SkillRouter(default_registry(), llm=FakeLLM({SkillChoice: SkillChoice(skill="packing")}))(asked) is None


def test_a_press_the_reader_reads_as_a_packing_list_becomes_one_with_its_items_intact() -> None:
    Reading = request_reader.reading_model(names(registry5()))
    client, llm = build(answers={Reading: Reading(kind="do", skill="packing", request=REQUEST)})

    body = press(client)

    assert body["trace"]["routed_to"] == "action" and body["trace"]["skill"] == "packing"
    card = body["card"]
    assert card["component"] == "PackingList" and card["skill"] == "packing" and card["content"] == ROME_CONTENT
    assert ("T1", "RequestReading") in llm.calls and ("T1", "SkillChoice") not in llm.calls
    assert llm.calls.count(("T2", "PackingList")) == 1, "nothing to send back"
    assert client.get("/queue").json()["action"]["live"]["id"] == card["id"]


def test_without_a_reading_its_cue_word_and_its_verb_still_make_one() -> None:
    client, llm = build()   # no reading scripted: the reader gives no verdict

    body = press(client)

    assert body["trace"]["routed_to"] == "action" and body["trace"]["routed_by"] == "heard 'packing list' (words)"
    assert body["card"]["component"] == "PackingList" and ("T1", "SkillChoice") not in llm.calls


def test_slot_filling_reads_and_keeps_the_items() -> None:
    meta = PackingSkill.meta
    # an empty list goes back to the model, with the skill's own words
    empty = PackingList(title="Rome trip", items=[])
    blank = PackingList(title="Rome trip", items=[Thing(text="  ")])
    for draft in (empty, blank):
        assert "`items` is empty: one item for each thing to take the request names, in the order said" in problems(
            draft, request=REQUEST, said="", evidence=REQUEST, now=NOW, meta=meta)
    assert problems(ROME, request=REQUEST, said="", evidence=REQUEST, now=NOW, meta=meta) == []
    Reading = request_reader.reading_model(names(registry5()))
    client, llm = build(answers={Reading: Reading(kind="do", skill="packing", request=REQUEST), PackingList: [empty, ROME]})
    assert press(client)["card"]["content"]["items"] == ROME_CONTENT["items"], "the second writing is the card"
    assert llm.calls.count(("T2", "PackingList")) == 2
    assert any("Your draft:" in u and "`items` is empty" in u for u in llm.users)
    # what the draft is about is read from its items
    assert off_topic(PackingList(title="Before Friday", items=[Thing(text="Passport for the trip to Rome")]), REQUEST) is None
    assert off_topic(PackingList(title="Groceries", items=[Thing(text="Milk")]), REQUEST) is not None
    # a missing title gets the skill's marked blank, the items are left as they are
    filled, placeholders = complete(PackingList(title="", items=[Thing(text="Passport", packed=True)]), timezone.utc, meta)
    assert filled.title == "(untitled list)" and placeholders == ["title"] and filled.items == [Thing(text="Passport", packed=True)]


def test_an_again_revises_it_and_every_stage_is_shown_the_items() -> None:
    registry = registry5()
    Reading, Rev = request_reader.reading_model(names(registry)), proposal_revision(PackingList)
    ticked = ROME.model_copy(update={"items": [Thing(text="Passport"), Thing(text="Charger", packed=True), Thing(text="Umbrella")]})
    client, llm = build(correction="you: the charger is packed",
                        answers={Reading: Reading(kind="do", skill="packing", request=REQUEST), Rev: Rev(related=True, content=ticked, note="ticked")})
    press(client)
    llm.answers[Reading] = Reading(kind="change", request="the charger is packed")

    second = press(client)

    assert second["card"]["component"] == "PackingList"
    assert second["card"]["content"]["items"] == [{"text": "Passport", "packed": False}, {"text": "Charger", "packed": True}, {"text": "Umbrella", "packed": False}]
    # the Request reader was told which card is up, in one line, from the fields the skill names
    assert any(u.startswith("The card on screen: a draft PackingList (packing): title: Rome trip; items: Passport, Charger, Umbrella\n") for u in llm.users)
    # the reviser was shown the items in their own shape, and saw that the words share one with the card
    shown = next(u for u in llm.users if u.startswith("Card as shown:"))
    assert 'items: [{"text": "Passport", "packed": false}, {"text": "Charger", "packed": false}, {"text": "Umbrella", "packed": false}]' in shown
    assert "Shared with the card: charger" in shown and "{'text'" not in shown
    assert ("T2", "PackingListRevision") in llm.calls


def test_the_walkers_read_a_list_of_objects_as_text() -> None:
    card = ActionProposal(intent_id=uuid4(), expires_at=NOW, skill="packing", component="PackingList",
                          content={"title": "Rome trip", "where": None, "items": [{"text": "Passport", "packed": True}, {"text": "Charger", "packed": False}]})
    assert as_text(card.content["items"]) == "Passport (packed), Charger" and as_text(["a@b.c", "d@e.f"]) == "a@b.c, d@e.f"
    assert is_nested(card.content["items"]) and not is_nested(["a@b.c"]) and not is_nested("x")
    assert is_blank([{"text": " ", "packed": False}]) and is_blank(None) and not is_blank([{"text": "x"}]) and not is_blank(NOW)
    # the study log's card text: one line per item under the field
    assert study_log.card_text_of(card) == "title: Rome trip\nitems:\n- Passport (packed)\n- Charger"
    # the card layout's description, the reviser's shared words
    assert "items: Passport (packed), Charger" in card_layout._describe(card, "")
    assert shared_with_card(card, "you: the charger is packed") == ["charger", "packed"]
    # a revision whose items changed passes; the old card unchanged does not
    changed = {**card.content, "items": [{"text": "Passport", "packed": True}, {"text": "Charger", "packed": True}]}
    assert check_revision(card, "", changed, "you: the charger is packed") is None
    assert check_revision(card, "", dict(card.content), "you: the charger is packed") == "the reply is the old card unchanged"
    # flat drafts are read as they always were
    email = {"kind": "action_proposal", "content": {"to": ["a@b.c", "d@e.f"], "subject": "Hi", "body": "Hello."}}
    assert study_log.card_text_of(email) == "to: a@b.c, d@e.f\nsubject: Hi\n\nHello."


def test_the_proactive_reader_may_offer_it() -> None:
    registry = registry5()
    reader = ProactiveReader(None, registry=registry)
    reader.llm = FakeLLM({reader.schema: reader.schema(kind="offer_action", skill="packing", request="make a packing list for the trip to Rome")})

    reading, why = reader.read("you: I will make a packing list for the trip to Rome")

    assert why == "read the window" and reading.kind == "offer_action" and reading.skill == "packing"
    assert type(reading) is reader.schema and reader.llm.calls == [("T1", "ProactiveReading")]


def test_the_confirm_gate_validates_an_edit_of_the_items() -> None:
    Reading = request_reader.reading_model(names(registry5()))
    client, _ = build(answers={Reading: Reading(kind="do", skill="packing", request=REQUEST)})
    card = press(client)["card"]

    edited = {"title": "Rome", "where": "Rome", "items": [{"text": "Passport", "packed": True}, {"text": "Charger", "packed": False}]}
    out = client.post("/confirm", json={"proposal_id": card["id"], "approved": True, "edited_content": edited}).json()
    assert out["outcome"]["outcome"] == "edited" and out["execution"]["skill"] == "packing" and out["execution"]["content"] == edited

    client, _ = build(answers={Reading: Reading(kind="do", skill="packing", request=REQUEST)})
    card = press(client)["card"]
    broken = client.post("/confirm", json={"proposal_id": card["id"], "approved": True,
                                           "edited_content": {"title": "Rome trip", "items": ["passport"]}}).json()
    assert broken["outcome"]["outcome"] == "rejected" and "did not validate" in broken["outcome"]["detail"] and broken["execution"] is None


def test_the_study_log_and_the_wizard_show_it(tmp_path) -> None:
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="w01", condition="proactive")
    wizard = Wizard(token=TOKEN, wait_seconds=2.0, log=log.event)
    client, _ = build(study_log=log, wizard=wizard)
    headers = {"X-Wizard-Token": TOKEN}
    deck_card = {"id": "t9-packing", "task": "T1", "label": "packing list", "kind": "action", "skill": "packing",
                 "content": {"title": "Rome trip", "items": [{"text": "Passport", "packed": True}, {"text": "Charger"}]}}

    pushed = client.post("/wizard/push", json={"card": deck_card}, headers=headers).json()

    assert pushed["shown"] is True and pushed["path"] == "action"
    live = client.get("/wizard/state", headers=headers).json()["live"]["action"]
    assert live["component"] == "PackingList"
    assert live["content"] == {"title": "Rome trip", "items": [{"text": "Passport", "packed": True}, {"text": "Charger", "packed": False}]}
    page = client.get("/wizard", headers=headers).text
    assert "function flat(v)" in page and "v.join(', ')" not in page, "the page reads a list of objects, never [object Object]"
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    shown = next(r for r in rows if r["event"] == "card_text")
    assert shown["component"] == "PackingList" and shown["card_text"] == "title: Rome trip\nitems:\n- Passport (packed)\n- Charger"
    # a skill the registry does not hold is refused by name, the registered ones listed
    refused = client.post("/wizard/push", json={"card": {**deck_card, "skill": "crate"}}, headers=headers)
    assert refused.status_code == 400 and "packing" in refused.json()["detail"]
    # the fields the skill says carry content are kept out of the log; without the skill they are a short label
    row = log.event("probe", where="Rome")
    assert row["where_chars"] == 4 and "where" not in row
    assert StudyLog(str(tmp_path / "other.jsonl")).event("probe", where="Rome")["where"] == "Rome"


# --- (c) a capability that collides, an extension that is broken -----------------


def _skill(name: str, component: str, verbs: tuple[str, ...] = ()):
    return type("Throwaway", (), {"name": name, "component": component, "description": "", "meta": CapabilityMeta(verbs=verbs),
                                  "schema": property(lambda self: PackingList), "execute": lambda self, content: ""})()


@pytest.mark.parametrize("skill,why", [
    (_skill("email", "Letter"), "the name 'email' is already registered"),
    (_skill("letter", "EmailDraft"), "the component 'EmailDraft' is already registered (by 'email')"),
    (_skill("letter", "Letter", verbs=("post it", "mail ")), "the verb shortcut 'mail ' already routes to 'email'"),
])
def test_a_capability_that_collides_with_a_registered_one_is_refused(skill, why) -> None:
    registry = default_registry()
    with pytest.raises(ValueError, match=re.escape(why)):
        ExtensionAPI(registry).register_capability(skill)
    assert names(registry) == ("email", "calendar", "messaging", "notes"), "nothing was added"
    with pytest.raises(ValueError):
        SkillRegistry([PackingSkill(), PackingSkill()])


EXTENSION = '''
from pydantic import BaseModel

from assistant.extension_api import CapabilityMeta


class Row(BaseModel):
    text: str
    packed: bool = False


class Crate(BaseModel):
    title: str
    rows: list[Row] = []


class CrateSkill:
    name = "crate"
    component = "Crate"
    description = "Pack a crate: a titled list of things."
    meta = CapabilityMeta(noun="a crate", reader_gloss="a crate to pack", verbs=("crate",))

    @property
    def schema(self):
        return Crate

    def execute(self, content):
        raise NotImplementedError


def register(api):
    api.register_capability(CrateSkill())
'''


@pytest.fixture
def extension(tmp_path, monkeypatch):
    """Writes a module on sys.path and returns its name; unloaded afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path))

    def write(name: str, source: str) -> str:
        (tmp_path / f"{name}.py").write_text(source)
        monkeypatch.delitem(sys.modules, name, raising=False)
        return name

    yield write
    for name in [m for m in sys.modules if m.startswith("val_ext_")]:
        del sys.modules[name]


def test_a_broken_extension_stops_the_start_and_is_named(extension) -> None:
    api = ExtensionAPI(default_registry())
    with pytest.raises(ExtensionError, match="'val_ext_missing' could not be imported"):
        load_extensions("val_ext_missing", api)
    with pytest.raises(ExtensionError, match="'val_ext_syntax' could not be imported"):
        load_extensions([extension("val_ext_syntax", "def register(api:\n")], api)
    with pytest.raises(ExtensionError, match=r"'val_ext_silent' has no register\(api\) function"):
        load_extensions(extension("val_ext_silent", "x = 1\n"), api)
    with pytest.raises(ExtensionError, match=r"'val_ext_raises' failed in register\(api\): no backend"):
        load_extensions(extension("val_ext_raises", "def register(api):\n    raise RuntimeError('no backend')\n"), api)
    again = extension("val_ext_email", EXTENSION.replace('"crate"', '"email"'))
    with pytest.raises(ExtensionError, match=r"'val_ext_email' failed in register\(api\): capability 'email': the name 'email' is already registered"):
        load_extensions(again, api)
    assert names(api.registry) == ("email", "calendar", "messaging", "notes")
    assert load_extensions("", api) == [] and load_extensions(" , ", api) == []


# --- (d) ASSISTANT_EXTENSIONS ----------------------------------------------------


def test_the_daemon_loads_the_extensions_the_environment_names(extension, monkeypatch) -> None:
    monkeypatch.setenv("ASSISTANT_EXTENSIONS", f" {extension('val_ext_crate', EXTENSION)} , ")

    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), executor=DryRunExecutor(), similarity_floor=0.0,
                     press_window=RoutingWindow("you: hello"))

    registry = app.state.registry
    assert names(registry) == ("email", "calendar", "messaging", "notes", "crate") and registry.get("crate").component == "Crate"
    reader = app.state.request_reader
    assert reader.schema.model_json_schema()["properties"]["skill"]["enum"][-1] == "crate"
    assert '"crate" (a crate to pack)' in reader.prompt and "a message, a crate. An email address" in reader.prompt
    assert names(default_registry()) == ("email", "calendar", "messaging", "notes"), "only the app it was loaded into"
    # a registry handed in is extended the same way
    mine = default_registry()
    assert create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=mine, press_window=RoutingWindow("you: hello")).state.registry is mine
    assert names(mine)[-1] == "crate"


def test_an_extension_the_environment_names_and_cannot_be_loaded_stops_create_app(extension, monkeypatch) -> None:
    monkeypatch.setenv("ASSISTANT_EXTENSIONS", "val_ext_crate,val_ext_nowhere")
    extension("val_ext_crate", EXTENSION)
    with pytest.raises(ExtensionError, match="'val_ext_nowhere' could not be imported"):
        create_app(memory=FakeMemory([]), llm=FakeLLM({}), press_window=RoutingWindow("you: hello"))


def test_with_the_variable_unset_the_daemon_has_the_four_skills(monkeypatch) -> None:
    monkeypatch.delenv("ASSISTANT_EXTENSIONS", raising=False)
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), press_window=RoutingWindow("you: hello"))
    assert names(app.state.registry) == ("email", "calendar", "messaging", "notes")
    assert app.state.request_reader.schema is request_reader.RequestReading
