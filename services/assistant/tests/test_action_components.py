"""Every component filled in full and executed: the calendar event with
the user's zone and its defaults, the mail with copies, the note with a
folder -- through slot filling, the confirm gate and a recording executor."""

from __future__ import annotations

from datetime import datetime, timezone

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from conftest import FakeLLM, FakeMemory, make_claim, registry
from fastapi.testclient import TestClient

from assistant.action import DryRunExecutor, SlotFilling
from assistant.action.slot_filling import PLACEHOLDERS, SYSTEM_PROMPT, strip_placeholders
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft
from assistant.action.blank_reminder_gate import UpliftVerdict
from assistant.action.skill_router import SkillChoice
from assistant.action.skills import CalendarEvent, EmailDraft, Message, Note
from assistant.action.slot_filling import complete, problems
from assistant.app import create_app
from assistant.models import Intent, RankedClaim, Situation

IST = ZoneInfo("Europe/Istanbul")
NOW = datetime(2026, 9, 22, 9, 30, tzinfo=timezone.utc)   # 12:30 in Istanbul, a Tuesday


def intent(request: str, skill: str) -> Intent:
    situation = Situation(as_of=NOW, recent_transcript="Student A: the next MITA lecture is Thursday at 14:15 in room 3.1.\nStudent B: right, set me a reminder.")
    return Intent(kind="action", situation=situation, payload={"request": request, "skill": skill})


def ranked(text: str) -> RankedClaim:
    return RankedClaim(claim=make_claim(text=text), score=1.0, rank=1)


class Spy(FakeLLM):
    def structured(self, tier, system, user, schema, cache_if=None):
        self.last_user = user
        self.last_system = system
        return super().structured(tier, system, user, schema)

    @property
    def first_user(self) -> str:
        return self.users[0]


# --- the prompt -------------------------------------------------------------

def test_the_model_is_told_the_users_local_time_zone_and_weekday() -> None:
    llm = Spy({CalendarEvent: CalendarEvent(title="MITA lecture", start=datetime(2026, 9, 24, 14, 15, tzinfo=IST))})
    SlotFilling(registry(), llm=llm, tz=IST)(intent("remind me before the next lecture", "calendar"), [ranked("the next lecture is Thursday 14:15, room 3.1")])
    # The timestamp closes the message rather than opening it: a prefix
    # cache pays only for what is identical from the first token (2026-09-23).
    assert llm.first_user.endswith("Now: 2026-09-22T12:30+03:00 (Tuesday, time zone Europe/Istanbul)")
    assert llm.first_user.startswith("Request:\nremind me before the next lecture")
    # Rule 3 since 2026-09-23: fill what is supported, leave the rest empty
    # for the marked blank the app fills -- and never invent the dangerous
    # kinds of value, which is the half of the old wording that survived.
    assert "Fill every field" in llm.last_system
    assert "a marked blank" in llm.last_system and "Never invent a date, an" in llm.last_system


# --- the model writes every field; code finds what disagrees (2026-09-29) -------
#
# Requirement: "we do not fill, llm fills it ... every column has to be filled by
# the llm within the supervise of whisper data and the memory we have". The
# rules that used to write a draft after the model -- an end an hour after
# the start, a time said, a sentence cut -- now only find, and the model is
# asked again with what they found.

def test_an_event_without_an_end_goes_back_to_the_model_which_writes_the_end() -> None:
    first = CalendarEvent(title="MITA lecture", start=datetime(2026, 9, 24, 14, 15), location="room 3.1", notes="Before the lecture.")
    fixed = CalendarEvent(title="MITA lecture", start=datetime(2026, 9, 24, 14, 15), end=datetime(2026, 9, 24, 15, 15), location="room 3.1", notes="Before the lecture.")
    llm = FakeLLM({CalendarEvent: [first, fixed]})
    proposal = SlotFilling(registry(), llm=llm, tz=IST)(intent("remind me before the next lecture", "calendar"), [ranked("room 3.1")])
    c = proposal.content
    assert c["start"] == "2026-09-24T14:15:00+03:00" and c["end"] == "2026-09-24T15:15:00+03:00", "a naive time is read in the user's zone"
    assert c["location"] == "room 3.1" and c["all_day"] is False and c["attendees"] == []
    assert len(llm.users) == 2 and "`end` is missing" in llm.users[1] and "Your draft:" in llm.users[1]


def test_complete_writes_no_content_and_problems_names_a_bad_end() -> None:
    start = datetime(2026, 9, 24, 14, 15, tzinfo=IST)
    bad = CalendarEvent(title="x", start=start, end=start - timedelta(hours=2))
    kept, _ = complete(bad, IST)
    assert kept.end == start - timedelta(hours=2), "code does not write the end any more"
    assert any("`end` is missing or not after the start" in p for p in problems(bad, request="", said="", evidence="", now=start))
    whole = CalendarEvent(title="deadline", start=start, all_day=True, location="Online", notes="Hand it in.")
    assert complete(whole, IST)[0].end is None
    assert problems(whole, request="", said="", evidence="", now=start) == []


def test_every_field_of_an_event_is_the_models_to_fill() -> None:
    """2026-09-29: "we expect a model filled the calendar fields all
    the fields, not only title and subject"."""
    now = datetime(2026, 9, 29, 16, 0, tzinfo=IST)
    bare = CalendarEvent(title="Stock project kickoff")
    found = problems(bare, request="create a calendar invite with onuç.altunanetacmetech.com.tr about the stock project",
                     said="calendar invite with onuç.altunanetacmetech.com.tr", evidence="", now=now)
    for field in ("`start` is empty", "`location` is empty", "`notes` is empty", "`attendees` is empty"):
        assert any(p.startswith(field) for p in found), field
    assert "Every field of the draft is yours, and every one is filled" in SYSTEM_PROMPT


def test_a_time_written_in_utc_is_read_on_the_persons_clock() -> None:
    """2026-09-29 live: "make it 12 pm" came back as 12:00Z (15:00 in
    Istanbul), and the check, reading the draft's own zone, saw 12:00."""
    from assistant.action.skills.calendar import CalendarEvent as Ev
    now = datetime(2026, 9, 29, 16, 0, tzinfo=IST)
    utc = Ev(title="Kickoff", start=datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc), end=datetime(2026, 10, 1, 13, 0, tzinfo=timezone.utc),
             location="Online", attendees=["a@b.it"], notes="n")
    before = Ev(title="Kickoff", start=datetime(2026, 10, 1, 10, 0, tzinfo=IST), end=datetime(2026, 10, 1, 11, 0, tzinfo=IST))
    found = problems(utc, request="make it 12 pm", said="make it 12 pm", evidence="a@b.it", now=now, before=before, spoken="make it 12 pm")
    assert any("`start`" in p and "said this time" in p for p in found), found


def test_blank_strings_become_empty_fields_and_recipients_are_unique() -> None:
    e, marked = complete(EmailDraft(to=["a@x.it", "A@x.it", " "], cc=["b@x.it"], subject="s", body="b"), IST)
    assert e.to == ["a@x.it"] and e.cc == ["b@x.it"] and marked == []
    n, marked = complete(Note(title="t", body="b", folder="  "), IST)
    assert n.folder is None and marked == []


# --- template placeholders in prose (reported 2026-09-23) ----------------------
#
# Requirement: the drafted mail "is writing bad, into the body part". A real draft
# ended "Best regards,\n[Your Name]". The draft is sent AS IT STANDS once
# confirmed, so a bracket that reads like a value is the failure the confirm
# gate cannot catch -- the same reason blank fields are MARKED rather than
# guessed at elsewhere in this module.


@pytest.mark.parametrize(
    "body, expected",
    [
        # the reported case: the sign-off goes, and the salutation it orphaned
        ("Hi Mirna,\n\nHere is the recap.\n\nBest regards,\n[Your Name]",
         "Hi Mirna,\n\nHere is the recap."),
        ("Recap below.\n\nRegards,\n[Name]", "Recap below."),
        ("Points follow.\n\n<Your Name>", "Points follow."),
        ("Thanks,\n[Insert your name here]", ""),
        # a real sign-off is not a placeholder
        ("Points.\n\nBest regards,\nFatih", "Points.\n\nBest regards,\nFatih"),
        # NOT touched: cutting these leaves a sentence that reads complete
        # while the fact is gone, which is worse than a visible bracket
        ("Meet on [Date] at the usual place.", "Meet on [Date] at the usual place."),
        ("The value is a[i] + b[j], and [sic] stands.", "The value is a[i] + b[j], and [sic] stands."),
        ("Plain prose, no brackets.", "Plain prose, no brackets."),
        ("", ""),
    ],
)
def test_only_a_whole_line_placeholder_is_cut(body, expected) -> None:
    assert strip_placeholders(body) == expected


def test_a_placeholder_in_prose_is_a_problem_the_model_fixes() -> None:
    now = datetime(2026, 9, 24, 14, 15, tzinfo=IST)
    e = EmailDraft(to=["a@x.it"], subject="Recap", body="The recap.\n\nBest regards,\n[Your Name]")
    found = problems(e, request="email a@x.it the recap", said="", evidence="a@x.it", now=now)
    assert any(p.startswith("`body`:") and "[Your Name]" in p for p in found)
    assert complete(e, IST)[0].body == e.body, "complete no longer cuts it"
    n = Note(title="t", body="Notes.\n\n[Your Name]")
    assert any(p.startswith("`body`:") for p in problems(n, request="", said="", evidence="", now=now))


def test_a_body_the_model_leaves_empty_is_marked_not_silently_empty() -> None:
    e, marked = complete(EmailDraft(to=["a@x.it"], subject="Recap", body=""), IST)

    assert "body" in marked
    assert e.body == PLACEHOLDERS["EmailDraft"]["body"]


def test_the_prompt_forbids_provenance_and_offers_of_help() -> None:
    """The other half of the report: the draft explained where it had read
    things ("a transcript exists for ...") and offered follow-up help. Those
    are prompt rules, so this pins that they are actually in the prompt the
    model is given, not just in a commit message."""
    prompt = SYSTEM_PROMPT.lower()
    for phrase in ("[your name]", "never say where the information came from", "do not offer to do more"):
        assert phrase in prompt, phrase


# --- each component end to end -------------------------------------------------

def build(answers, request, results=None):
    llm = FakeLLM(answers)
    executor = DryRunExecutor()

    class NoLiveSituation:
        def current(self):
            return None

    claims = [make_claim(text="the next lecture is Thursday 14:15 in room 3.1")] if results is None else results
    client = TestClient(create_app(memory=FakeMemory(claims), llm=llm,
                                   live_source=NoLiveSituation(), registry=registry(), executor=executor, similarity_floor=0.0))
    proposal = client.post("/action", json={"request": request, "transcript": "the next lecture is thursday, set me a reminder"}).json()["proposal"]
    return client, executor, proposal


def common(skill, draft):
    return {SkillChoice: SkillChoice(skill=skill), ActionQueryDraft: ActionQueryDraft(query="the next lecture"),
            UpliftVerdict: UpliftVerdict(uplift=True, what="Thursday 14:15, room 3.1"), type(draft): draft}


def test_a_calendar_proposal_is_filled_confirmed_and_handed_over_complete() -> None:
    draft = CalendarEvent(title="Try the ELIZA demo before the MITA lecture", start=datetime(2026, 9, 24, 13, 0, tzinfo=IST),
                          end=datetime(2026, 9, 24, 14, 0, tzinfo=IST), location="room 3.1", notes="Try ELIZA; it flips pronouns and turns statements into questions.", url="https://web.njit.edu/~ronkowit/eliza.html")
    client, executor, p = build(common("calendar", draft), "remind me to try the ELIZA demo before the next lecture")
    assert p["component"] == "CalendarEvent"
    assert p["content"]["notes"].startswith("Try ELIZA")
    body = client.post("/confirm", json={"proposal_id": p["id"], "approved": True}).json()
    assert body["outcome"]["outcome"] == "approved"
    handed = executor.records[0].content
    assert handed["title"] == draft.title and handed["location"] == "room 3.1" and handed["url"] == draft.url


def test_an_edited_calendar_proposal_keeps_every_field_on_the_way_out() -> None:
    draft = CalendarEvent(title="Reading", start=datetime(2026, 9, 24, 13, 0, tzinfo=IST))
    client, executor, p = build(common("calendar", draft), "remind me to read the paper")
    edited = {**p["content"], "location": "library", "attendees": ["mirna@campus.example"], "notes": "bring the printout"}
    body = client.post("/confirm", json={"proposal_id": p["id"], "approved": True, "edited_content": edited}).json()
    assert body["outcome"]["outcome"] == "edited"
    assert executor.records[0].content["attendees"] == ["mirna@campus.example"] and executor.records[0].content["notes"] == "bring the printout"


def test_a_mail_proposal_carries_copies() -> None:
    """Addresses said are kept as said. (Until 2026-09-28 this test drafted
    mattias.grecchi@campus.example from "copy Mattias" -- an address nobody said,
    which the recipient check now turns back into the name.)"""
    draft = EmailDraft(to=["mirna.sartori@campus.example"], cc=["mattias.grecchi@campus.example"], subject="Question about the ELIZA demo", body="Dear Professor, ...")
    client, executor, p = build(common("email", draft),
                                "email mirna.sartori@campus.example about the ELIZA demo and copy mattias.grecchi@campus.example")
    assert p["content"]["cc"] == ["mattias.grecchi@campus.example"] and p["content"]["bcc"] == []
    client.post("/confirm", json={"proposal_id": p["id"], "approved": True})
    assert executor.records[0].content["cc"] == ["mattias.grecchi@campus.example"]


def test_an_address_nobody_said_or_remembered_goes_back_to_the_model_then_out() -> None:
    draft = EmailDraft(to=["mirna.sartori@campus.example"], cc=["mattias.grecchi@campus.example"], subject="Question about the ELIZA demo", body="Dear Professor, ...")
    client, executor, p = build(common("email", draft), "email Mirna about the ELIZA demo and copy Mattias")
    # The model was told twice and kept them: code takes them out, and
    # writes nothing in their place.
    assert p["content"]["to"] == [] and p["content"]["cc"] == []


def test_an_address_said_with_its_at_run_in_or_lost_is_supported() -> None:
    """2026-09-29: whisper wrote "onuç.altunanetacmetech.com.tr" and
    "serdar.aydemir.com.tr"; the model may rebuild the address from them."""
    now = datetime(2026, 9, 29, 16, 0, tzinfo=IST)
    heard = "you: calendar invite with onuç.altunanetacmetech.com.tr\nyou: email to the serdar.aydemir.com.tr"
    ok = CalendarEvent(title="Kickoff", start=now, end=now + timedelta(hours=1), attendees=["onuc.altunan@acmetech.com.tr"], location="Online", notes="n")
    assert problems(ok, request="", said="", evidence=heard, now=now) == []
    mail = EmailDraft(to=["serdar@aydemir.com.tr"], subject="s", body="Hi Serdar,")
    assert problems(mail, request="", said="", evidence=heard, now=now) == []
    remembered = heard + "\n- selman.kara@acmetech.com.tr runs the Heron deployment"
    colleague = EmailDraft(to=["serdar.aydemir@acmetech.com.tr"], subject="s", body="Hi Serdar,")
    assert problems(colleague, request="", said="", evidence=remembered, now=now) == [], "the name said, the domain remembered"
    as_heard = EmailDraft(to=["serdar.aydemir.com.tr"], subject="s", body="Hi Serdar,")
    assert any("as speech recognition wrote it" in p for p in problems(as_heard, request="", said="", evidence=heard, now=now))
    country = EmailDraft(to=["serdar.aydemir@com.tr"], subject="s", body="Hi Serdar,")
    assert any("only a country ending" in p for p in problems(country, request="", said="", evidence=heard, now=now))
    said_company = EmailDraft(to=["serdar.aydemir@stockbrothers.com.tr"], subject="s", body="Hi Serdar,")
    assert problems(said_company, request="", said="", evidence=heard + "\nyou: it is about stockbrothers", now=now) == [], \
        "a domain made of words said (the model's right guess, refused on 29 Sep)"
    accented = CalendarEvent(title="Kickoff", start=now, end=now + timedelta(hours=1), attendees=["onuç.altunan@acmetech.com.tr"], location="Online", notes="n")
    assert any("letters no address has" in p for p in problems(accented, request="", said="", evidence=heard, now=now))
    run_in = CalendarEvent(title="Kickoff", start=now, end=now + timedelta(hours=1), attendees=["onuc@altunanetacmetech.com.tr"], location="Online", notes="n")
    doubled = EmailDraft(to=["serdar.aydemir@serdar.aydemir.com.tr"], subject="s", body="Hi Serdar,")
    assert any("repeats the name in the domain" in p for p in problems(doubled, request="", said="", evidence=heard, now=now))
    assert any("the spoken \"et\"" in p and "acmetech.com.tr" in p for p in problems(run_in, request="", said="", evidence=heard, now=now))
    invented = EmailDraft(to=["matthew@polyme.it"], subject="s", body="Hi,")
    assert any("not what was said or remembered" in p for p in problems(invented, request="", said="", evidence=heard, now=now))


def test_a_note_proposal_lands_in_its_folder() -> None:
    draft = Note(title="ELIZA", body="Pattern based: keywords and transforms, flips pronouns.", folder="MITA")
    client, executor, p = build(common("notes", draft), "write a note about how ELIZA works in my MITA folder")
    assert p["component"] == "Note" and p["content"]["folder"] == "MITA"
    client.post("/confirm", json={"proposal_id": p["id"], "approved": True})
    assert executor.records[0].skill == "notes" and executor.records[0].content["folder"] == "MITA"


def test_an_edit_that_does_not_fit_the_schema_is_rejected() -> None:
    draft = Note(title="t", body="b")
    client, executor, p = build(common("notes", draft), "note this")
    body = client.post("/confirm", json={"proposal_id": p["id"], "approved": True, "edited_content": {"title": 5, "body": None}}).json()
    assert body["outcome"]["outcome"] == "rejected" and executor.records == []


def test_a_day_only_event_at_midnight_is_sent_back_for_an_hour() -> None:
    day = datetime(2026, 9, 24, 0, 0, tzinfo=IST)
    found = problems(CalendarEvent(title="Try ELIZA", start=day, end=day + timedelta(hours=1), notes="Request: try the demo."),
                     request="try the demo on thursday", said="", evidence="", now=day)
    assert any(p.startswith("`start` is at midnight") for p in found)
    assert any(p.startswith("`notes`:") and "Request: try the demo." in p for p in found)
    whole = CalendarEvent(title="x", start=day, end=day + timedelta(minutes=30), all_day=True)
    assert not any("midnight" in p for p in problems(whole, request="", said="", evidence="", now=day)), "an all-day entry keeps its date"


# --- nothing remembered, nothing said: the marked blanks ------------------------
#
# 2026-09-23. A request the user made always produces a draft, so every
# component has to survive arriving empty: memory returns nothing, the model
# fills nothing, and what reaches the card is a set of visible blanks the
# user edits before Confirm -- never a plausible-looking value.

BLANK = {
    "calendar": (CalendarEvent(title=""), ["title"], {"title": "(untitled event)"}),
    "email": (EmailDraft(subject="", body=""), ["subject", "body"],
              {"subject": "(no subject)", "body": "(nothing to say yet)"}),
    "notes": (Note(title="", body=""), ["title", "body"],
              {"title": "(untitled)", "body": "(empty note)"}),
    "messaging": (Message(to="", text=""), ["text"], {"text": "(nothing to say yet)"}),
}

REQUESTS = {
    "calendar": "put something in the calendar",
    "email": "email mirna",
    "notes": "write this down",
    "messaging": "message mirna",
}

# Everything an invented value could do damage in: a date that looks
# decided, an address that gets written to, a link that gets clicked, a
# folder or calendar that files the thing where the user will not find it.
NEVER_PLACEHELD = ("start", "end", "to", "cc", "bcc", "attendees", "url", "folder", "calendar")


@pytest.mark.parametrize("skill", sorted(BLANK))
def test_an_empty_draft_still_reaches_confirm_with_its_blanks_marked(skill) -> None:
    draft, expected, values = BLANK[skill]
    client, executor, p = build(common(skill, draft), REQUESTS[skill], results=[])

    assert p is not None, "a request the user made is never answered with nothing"
    assert p["placeholders"] == expected, "the proposal names exactly the fields that are stand-ins"
    assert p["source_claim_ids"] == [] and p["memory_uplift"] == ""
    for field, text in values.items():
        assert p["content"][field] == text

    client.post("/confirm", json={"proposal_id": p["id"], "approved": True})
    handed = executor.records[0].content
    assert all(handed[field] == text for field, text in values.items())


@pytest.mark.parametrize("skill", sorted(BLANK))
def test_a_placeholder_never_lands_in_a_date_an_address_a_link_or_a_folder(skill) -> None:
    draft, _, _ = BLANK[skill]
    _, _, p = build(common(skill, draft), REQUESTS[skill], results=[])

    for field in NEVER_PLACEHELD:
        if field in p["content"]:
            assert p["content"][field] in (None, "", []), f"{field} was filled with a stand-in"
        assert field not in p["placeholders"]


def test_the_body_is_given_a_budget_and_told_to_finish_its_sentences() -> None:
    """A recap ran past the model's own output limit and arrived cut off
    mid-sentence (2026-09-23) -- ready to send, and wrong. The budget goes
    in the FIELD DESCRIPTION because that is what reaches the model in the
    JSON schema; a pydantic max_length would fail validation instead and
    produce no card at all."""
    described = EmailDraft.model_fields["body"].description.lower()
    assert "150 words" in described and "six points" in described
    assert "finish the last sentence" in described
    prompt = SYSTEM_PROMPT.lower()
    assert "at most six points" in prompt
    assert "finish every sentence" in prompt


def test_the_prompt_forbids_writing_about_the_record_itself() -> None:
    """Beyond naming its sources, the draft narrated the wiki: "the page now
    records ...", "New: ...". The recipient cannot see any of that."""
    prompt = SYSTEM_PROMPT.lower()
    for phrase in ("the page now records", "the excerpt notes"):
        assert phrase in prompt, phrase


def test_the_prompt_excludes_the_assistants_own_captured_activity() -> None:
    """A drafted recap listed "UserNotificationCenter logs settings, access
    and capture events" as a lecture point. That text is proninv's OWN screen
    capture, written into the course wiki beside the real material -- see the
    known contamination in the raw store. The prompt cannot clean the wiki,
    but it can stop the draft repeating it to a supervisor."""
    prompt = SYSTEM_PROMPT.lower()
    assert "screen-capture events" in prompt
    assert "this assistant's own activity" in prompt


# --- the verb decides first (2026-09-27) --------------------------------------


def _router_registry():
    from assistant.action.skills.base import SkillRegistry
    from assistant.action.skills.calendar import CalendarSkill
    from assistant.action.skills.email import EmailSkill
    from assistant.action.skills.messaging import MessagingSkill
    from assistant.action.skills.notes import NotesSkill
    return SkillRegistry([EmailSkill(), CalendarSkill(), MessagingSkill(), NotesSkill()])


def test_a_request_whose_verb_names_the_tool_is_routed_without_a_model_call() -> None:
    from assistant.action.skill_router import SkillRouter
    from assistant.models import Intent, Situation
    llm = FakeLLM({})
    router = SkillRouter(_router_registry(), llm=llm)
    for request, expected in (("email Mirna asking for the paper", "email"), ("note that the deadline moved", "notes"), ("remind me to try the ELIZA demo", "calendar")):
        intent = Intent(kind="action", situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript="x"), payload={"request": request})
        assert router(intent).payload["skill"] == expected, request
    assert llm.calls == [], "no T1 round trip for what the first word already said"


def test_an_ambiguous_or_verbless_request_still_asks_the_model() -> None:
    from assistant.action.skill_router import SkillChoice, SkillRouter
    from assistant.models import Intent, Situation
    llm = FakeLLM({SkillChoice: SkillChoice(skill="notes")})
    router = SkillRouter(_router_registry(), llm=llm)
    two_verbs = Intent(kind="action", situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript="x"), payload={"request": "text me a note about the paper"})
    assert router(two_verbs).payload["skill"] == "notes"
    no_verb = Intent(kind="action", situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript="x"), payload={"request": "keep track of the deadline she gave"})
    assert router(no_verb).payload["skill"] == "notes"
    assert [c[1] for c in llm.calls] == ["SkillChoice", "SkillChoice"]


def test_an_address_and_no_named_tool_is_an_email_draft_when_the_model_names_nothing() -> None:
    """2026-09-28 20:01: "… to selman.kara at acmetech.com.tr … so create it".
    The model still decides first (it may read an invite); only when it
    names nothing does the address alone make an email draft."""
    from assistant.action.skill_router import SkillChoice, SkillRouter
    from assistant.models import Intent, Situation

    def intent(request):
        return Intent(kind="action", situation=Situation(as_of=datetime.now(timezone.utc), recent_transcript="x"), payload={"request": request})

    silent = SkillRouter(_router_registry(), llm=FakeLLM({}))
    assert silent(intent("create it to selman.kara@acmetech.com.tr about the deployment")).payload["skill"] == "email"
    assert silent(intent("the nord bank so create it for selman.kara at acmetech.com.tr")).payload["skill"] == "email"
    assert silent(intent("create it about the deployment")) is None, "no address, no verb: nothing is guessed"
    chooses = SkillRouter(_router_registry(), llm=FakeLLM({SkillChoice: SkillChoice(skill="calendar")}))
    assert chooses(intent("create it with selman.kara@acmetech.com.tr on friday")).payload["skill"] == "calendar"


def test_a_draft_never_narrates_the_request() -> None:
    """2026-09-28, the 16:15 Again: the event came back with its request
    written into it."""
    from assistant.action.slot_filling import strip_narration
    notes = ("Requested time change to 16:15. Participants: Selman Kara. Subject: Kush deployment to Nord Bankası. "
             "Ensure alignment with NORD Bankası deployment discussion and confirm details before sending.")
    assert strip_narration(notes) == "Participants: Selman Kara. Subject: Kush deployment to Nord Bankası."
    body = "I’m drafting a note about the Heron deployment. Key points to include: scope and dates.\nThe rollout starts Monday."
    assert strip_narration(body) == "The rollout starts Monday."
    assert strip_narration("I requested the slides last week. Could you send them?") == \
        "I requested the slides last week. Could you send them?", "a request as content stays"
    assert strip_narration("Invitation about the deployment. Time adjusted to 16:15, will be kept in local time. It is the subject.") == \
        "Invitation about the deployment. It is the subject."
    assert strip_narration("Kush deployment to Nord Bankası - time change", title=True) == "Kush deployment to Nord Bankası"
    assert strip_narration("Weekly sync", title=True) == "Weekly sync"


def test_a_time_said_with_a_dot_is_found_written_with_a_colon() -> None:
    from assistant.pipeline.card_reviser import has_number
    assert has_number("16.15", "2026-09-28T16:15:00+02:00")
    assert has_number("16.15", "at 16h15")
    assert not has_number("16.15", "2026-09-28T16:00:00+02:00")
    assert has_number("48", "there are 48 action units")


def test_whispers_spoken_address_grounds_the_real_one() -> None:
    """2026-09-28 replay of 21:25: an Again's fresh draft lost the attendee
    because "selman.kara at acmetech.com.tr" did not count as said."""
    from assistant.action.slot_filling import _named, _squash
    ev = "you: Now create a calendar invite to send it out to selman.kara at acmetech.com.tr It is about by Kush."
    assert _named("selman.kara@acmetech.com.tr", ev, _squash(ev))
    assert not _named("mattias.grecchi@campus.example", ev, _squash(ev))


def test_a_draft_does_not_describe_its_own_history() -> None:
    from assistant.action.slot_filling import strip_narration
    notes = ("Deployment to Nord Bankası initiated by Kush. Original schedule and time were 16:15 (updated in records). "
             "Acmetech.com.tr involved in the deployment. This invite reflects the revised 16:15 start time.")
    assert strip_narration(notes) == "Deployment to Nord Bankası initiated by Kush. Acmetech.com.tr involved in the deployment."


def test_an_again_asking_for_what_the_card_already_says_keeps_it() -> None:
    from types import SimpleNamespace
    from assistant.app import _already_so
    from assistant.pipeline.card_reviser import Revision
    card = SimpleNamespace(content={"start": "2026-09-28T16:15:00+03:00", "attendees": ["selman.kara@acmetech.com.tr"]})
    unchanged = Revision(reason="the reply is the old card unchanged")
    assert _already_so(card, "Change the time to 16.15", unchanged)
    assert not _already_so(card, "Change the time to 17.30", unchanged)
    assert not _already_so(card, "Change the time to 16.15", Revision(reason="no reply"))
    assert not _already_so(card, "make it shorter", unchanged), "no number said: nothing to prove it"


def test_a_narrated_clause_after_a_semicolon_goes_too() -> None:
    from assistant.action.slot_filling import strip_narration
    notes = ("Deployment to Nord Bankası initiated by Kush. Original invite scheduled for 16:15; time changed to 16:15. "
             "Acmetech involved in Kush deployment to Nord Bankası; discussion ongoing.")
    assert strip_narration(notes) == ("Deployment to Nord Bankası initiated by Kush. "
                                      "Acmetech involved in Kush deployment to Nord Bankası; discussion ongoing.")
    assert strip_narration("Topic: the deployment. Originally scheduled for 16:15; This invite concerns the deployment.") == \
        "Topic: the deployment. This invite concerns the deployment."


def test_a_named_weekday_already_over_is_next_week() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import roll_past_weekday
    tz = ZoneInfo("Europe/Istanbul")
    now = datetime(2026, 9, 28, 22, 56, tzinfo=tz)            # a Monday evening
    ev = CalendarEvent(title="User study", start=datetime(2026, 9, 28, 11, 0, tzinfo=tz), end=datetime(2026, 9, 28, 12, 0, tzinfo=tz))
    rolled = roll_past_weekday(ev, "create an invite for monday at eleven", now)
    assert rolled.start == datetime(2026, 10, 5, 11, 0, tzinfo=tz) and rolled.end == datetime(2026, 10, 5, 12, 0, tzinfo=tz)
    assert roll_past_weekday(ev, "create an invite for today at eleven", now).start == ev.start, "today is the person's call"
    assert roll_past_weekday(ev, "create an invite at eleven", now).start == ev.start, "no weekday named"


def test_a_draft_does_not_explain_itself() -> None:
    from assistant.action.slot_filling import strip_narration
    assert strip_narration("Invitee: Mattias Grecchi. Topic: user study. The request specifies the user study; no further details available from claims.") == \
        "Invitee: Mattias Grecchi. Topic: user study."
    assert strip_narration("Supported by: the request to create an invite for Mattias. No further details available.") == ""
    assert strip_narration("No room specified. Time resolved to 11:00 local (Europe/Istanbul).") == ""
    assert strip_narration("Request to meet tomorrow at 10:00 about the thesis draft. The meeting is with Mattias Grecchi.") == \
        "The meeting is with Mattias Grecchi."


def test_a_plain_time_change_is_applied_without_a_model() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import clean_location, retime
    tz = ZoneInfo("Europe/Istanbul")
    ev = CalendarEvent(title="User study", start=datetime(2026, 9, 29, 10, 0, tzinfo=tz), end=datetime(2026, 9, 29, 10, 30, tzinfo=tz))
    moved = retime(ev, "change the time to 14.30")
    assert moved.start == datetime(2026, 9, 29, 14, 30, tzinfo=tz) and moved.end == datetime(2026, 9, 29, 15, 0, tzinfo=tz)
    assert retime(ev, "Change the time to 16.15").start.hour == 16
    assert retime(ev, "move it to 9 pm").start.hour == 21
    assert retime(ev, "change the time to 14.30 and invite mirna") is None, "anything more goes to the reviser"
    assert retime(ev, "make it friday instead") is None
    assert clean_location("campus.example (teleconference request not specified)") is None
    assert clean_location("Building 21, room 3 (floor not specified)") == "Building 21, room 3"
    assert clean_location("Aula Magna") == "Aula Magna"


def test_a_plain_weekday_move_is_applied_without_a_model() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import reday
    tz = ZoneInfo("Europe/Istanbul")
    now = datetime(2026, 9, 28, 22, 0, tzinfo=tz)            # a Monday
    ev = CalendarEvent(title="Thesis draft", start=datetime(2026, 9, 29, 10, 0, tzinfo=tz), end=datetime(2026, 9, 29, 11, 0, tzinfo=tz))
    moved = reday(ev, "make it Friday instead same time", now)
    assert moved.start == datetime(2026, 10, 2, 10, 0, tzinfo=tz) and moved.start.strftime("%A") == "Friday"
    assert moved.end == datetime(2026, 10, 2, 11, 0, tzinfo=tz)
    assert reday(ev, "move it to monday", now).start.date().isoformat() == "2026-10-05", "today's weekday is next week's"
    assert reday(ev, "make it friday and invite mirna", now) is None


def test_narration_anywhere_and_invented_parts_go() -> None:
    from assistant.action.slot_filling import strip_invented_parts, strip_narration
    assert strip_narration("Meeting requested for tomorrow at 10:00 about the thesis prototype.") == ""
    assert strip_narration("User asked for a calendar invite tomorrow at 10. Confirmed participant: Mattias Grecchi.") == \
        "Confirmed participant: Mattias Grecchi."
    assert strip_narration("Topic: thesis draft. If a different time or mode is preferred, adjust accordingly.") == "Topic: thesis draft."
    assert strip_narration("Details about the current phase and any blockers are requested.") == \
        "Details about the current phase and any blockers are requested.", "asking for something is content"
    msg = "Text for you: I will be ten minutes late to the meeting.\n\nBody for the meeting note: Mirna is going to be late."
    assert strip_invented_parts(msg) == "I will be ten minutes late to the meeting."
    assert strip_invented_parts("Running ten minutes late, sorry!") == "Running ten minutes late, sorry!"


def test_an_old_schedule_in_the_notes_goes() -> None:
    from assistant.action.slot_filling import strip_narration
    assert strip_narration("Invite originally scheduled for 16:15 and sent to selman.kara@acmetech.com.tr. About the NORD bank deployment.") == \
        "About the NORD bank deployment."
    assert strip_narration("Schedule for the deployment. this invite is for tomorrow at 10:00. Confirm the deployment details and participants.", notes=True) == \
        "Schedule for the deployment."
    assert strip_narration("Could you send the slides? Please confirm you received them.") == \
        "Could you send the slides? Please confirm you received them.", "in an email it is content"


def test_the_0011_dry_run_words() -> None:
    """2026-09-29 00:11 dry run, verbatim."""
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import retime, spoken_recipients, strip_narration
    tz = ZoneInfo("Europe/Istanbul")
    ev = CalendarEvent(title="User study with Matthew", start=datetime(2026, 9, 30, 14, 30, tzinfo=tz), end=datetime(2026, 9, 30, 15, 30, tzinfo=tz))
    assert retime(ev, "let's make it 15 30").start == datetime(2026, 9, 30, 15, 30, tzinfo=tz)
    assert retime(ev, "Let's make it 15.30.").end == datetime(2026, 9, 30, 16, 30, tzinfo=tz)
    heard = "create a calendar in white with Matthew at polyme.it tomorrow at 10 about the user study."
    assert spoken_recipients(ev, heard).attendees == ["matthew@polyme.it"], "the address as heard, to be seen and corrected"
    named = ev.model_copy(update={"attendees": ["mattias.grecchi@campus.example"]})
    assert spoken_recipients(named, heard).attendees == ["mattias.grecchi@campus.example"], "never over one the draft has"
    assert spoken_recipients(ev, "meet tomorrow at 10.30 about the study").attendees == []
    assert strip_narration("Location provided: polyme.it. Subject: user study with Matthew.", notes=True) == ""
    assert strip_narration("Participants: Mattias Grecchi. Topic: the user study plan.", notes=True) == \
        "Participants: Mattias Grecchi. Topic: the user study plan."
    assert strip_narration("Create a calendar event: tomorrow at 10 with Matthew at polyme.it about the user study. "
                           "End time assumed as one hour after the start.", notes=True) == ""
    assert strip_narration("The hour (10:00) is a guess: only the day was known.", notes=True) == \
        "The hour (10:00) is a guess: only the day was known.", "our own flag stays"
    assert strip_narration("Please schedule a meeting with the lab for next week.") == \
        "Please schedule a meeting with the lab for next week.", "in an email it is the content"


def test_the_daily_cases_deterministic_parts() -> None:
    """2026-09-29 daily cases: what the first run got wrong, fixed without a model."""
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.skills.email import EmailDraft
    from assistant.action.slot_filling import (deadline_all_day, follow_recipient, parse_clock, retime,
                                               strip_input_labels, strip_narration)
    tz = ZoneInfo("Europe/Istanbul")
    ev = CalendarEvent(title="Her office hours", start=datetime(2026, 9, 30, 14, 0, tzinfo=tz), end=datetime(2026, 9, 30, 15, 0, tzinfo=tz))
    assert retime(ev, "no make it half past two").start.strftime("%H:%M") == "14:30"
    dentist = ev.model_copy(update={"start": datetime(2026, 10, 2, 9, 30, tzinfo=tz), "end": datetime(2026, 10, 2, 10, 30, tzinfo=tz)})
    assert retime(dentist, "actually it's at 10").start.strftime("%H:%M") == "10:00"
    assert parse_clock("quarter to four") == (3, 45, None) and parse_clock("30 minutes") is None
    assert strip_narration("Remind me about dentist appointment on Friday at 09:30 at Via Roma 12.", notes=True) == ""
    assert strip_narration("Next lab is Thursday at 2 pm in room 5.2. Bring your laptop and the Myo armband.", notes=True) == \
        "Bring your laptop and the Myo armband."
    assert strip_narration("Discuss thesis progress and next steps; meet in her office on Monday at 10.", notes=True) == \
        "Discuss thesis progress and next steps."
    assert strip_narration("The hour (10:00) is a guess: only the day was known.", notes=True).startswith("The hour")
    deadline = CalendarEvent(title="Project report deadline", start=datetime(2026, 11, 14, 10, 0, tzinfo=tz), end=datetime(2026, 11, 14, 11, 0, tzinfo=tz))
    whole = deadline_all_day(deadline, "put the project report deadline on november 14 in my calendar")
    assert whole.all_day and whole.start.hour == 0 and whole.end is None
    assert not deadline_all_day(deadline, "the report is due on november 14 at 5 pm").all_day
    old = EmailDraft(to=["Mirna"], subject="Slides", body="Hi Mirna,\n\nCould you share the slides?")
    new = EmailDraft(to=["Marianella"], subject="Slides", body="Hi Mirna,\n\nCould you share the slides?")
    assert follow_recipient(old, new).body.startswith("Hi Marianella,")
    assert strip_input_labels("Best,\nSource: unknown") == "Best,"


def test_reend_reads_an_end_or_a_length() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import reend
    tz = ZoneInfo("Europe/Istanbul")
    lab = CalendarEvent(title="Lab", start=datetime(2026, 10, 1, 14, 0, tzinfo=tz), end=datetime(2026, 10, 1, 15, 0, tzinfo=tz))
    assert reend(lab, "it ends at four").end.strftime("%H:%M") == "16:00"
    assert reend(lab, "make it an hour and a half").end.strftime("%H:%M") == "15:30"
    assert reend(lab, "make it 30 minutes").end.strftime("%H:%M") == "14:30"
    assert reend(lab, "until 17.15").end.strftime("%H:%M") == "17:15"
    assert reend(lab, "make it friday") is None and reend(lab, "it ends at four and add mirna") is None


def test_the_time_said_wins_and_an_empty_place_takes_the_one_said() -> None:
    """2026-09-29 regression: memory held "change the time to 14.30" and a
    request for "tomorrow at 10" came back at 14:30."""
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import keep_said_time, said_place
    tz = ZoneInfo("Europe/Istanbul")
    wrong = CalendarEvent(title="User study", start=datetime(2026, 9, 30, 14, 30, tzinfo=tz), end=datetime(2026, 9, 30, 15, 30, tzinfo=tz))
    fixed = keep_said_time(wrong, "Create a calendar invite with sesgin.calay@acmetech.com.tr tomorrow at 10.00")
    assert (fixed.start.strftime("%H:%M"), fixed.end.strftime("%H:%M")) == ("10:00", "11:00")
    dinner = CalendarEvent(title="Dinner", start=datetime(2026, 10, 3, 20, 0, tzinfo=tz), end=datetime(2026, 10, 3, 22, 0, tzinfo=tz))
    assert keep_said_time(dinner, "dinner with giulia on saturday at eight").start.hour == 20, "the model's am/pm stands"
    assert keep_said_time(wrong, "schedule it at four").start.hour == 16, "a small hour said is the afternoon"
    rng = keep_said_time(wrong, "office hours from two to three")
    assert (rng.start.strftime("%H:%M"), rng.end.strftime("%H:%M")) == ("14:00", "15:00")
    assert keep_said_time(wrong, "make it 30 minutes at most").start == wrong.start, "a length is no time"
    assert keep_said_time(wrong, "move it from 10 to 11 or at 12") == keep_said_time(wrong, "move it from 10 to 11 or at 12")
    nowhere = wrong.model_copy(update={"location": None})
    assert said_place(nowhere, "set up a thesis meeting with mirna on monday at 10 in her office").location == "Her office"
    assert said_place(nowhere, "add the lab in room 5.2 on thursday").location == "Room 5.2"
    assert said_place(nowhere, "dinner at eight").location is None
    assert said_place(wrong.model_copy(update={"location": "Aula Magna"}), "in room 5.2").location == "Aula Magna"


def test_an_asked_for_addition_may_append_and_meta_answers_are_caught() -> None:
    from assistant.models import Surfaceable
    from assistant.pipeline.card_reviser import check_revision
    from assistant.recall.form_selector import _is_meta
    from assistant.recall.recall_card import RecallCard
    card = RecallCard(intent_id="00000000-0000-0000-0000-000000000000", expires_at=Surfaceable.expiry(60), form="value",
                      text="There are 48 Action Units in total.")
    assert check_revision(card, "There are 48 Action Units in total. There are five intensity levels.", None,
                          "also add that there are five intensity levels") is None
    assert check_revision(card, "There are 48 Action Units in total. make it 50", None, "make it 50") is not None
    assert _is_meta("The page to cite is the course overview. It contains the key details about the fixes mentioned in the question.")
    assert not _is_meta("There are 32 Action Units in total.")


def test_the_greeting_follows_removed_and_added_recipients() -> None:
    from assistant.action.skills.email import EmailDraft
    from assistant.action.slot_filling import follow_recipient
    two = EmailDraft(to=["mirna.sartori@campus.example", "giulia.rossi@campus.example"], subject="Reading group", body="Hi Mirna and Giulia,\n\nYou're invited.")
    one = two.model_copy(update={"to": ["mirna.sartori@campus.example"]})
    assert follow_recipient(two, one).body.startswith("Hi Mirna,")
    three = two.model_copy(update={"to": ["mirna.sartori@campus.example", "giulia.rossi@campus.example", "mattias.grecchi@campus.example"]})
    assert follow_recipient(two, three).body.startswith("Hi Mirna, Giulia and Mattias,")
    other = EmailDraft(to=["Mirna"], subject="x", body="Dear team,\n\nhello")
    assert follow_recipient(other, other.model_copy(update={"to": ["Marianella"]})).body.startswith("Dear team,"), "a greeting to a group stays"


def test_a_removed_attendee_leaves_the_title() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import follow_attendees
    tz = ZoneInfo("Europe/Istanbul")
    two = CalendarEvent(title="Reading group with Mirna Sartori and Giulia Rossi", start=datetime(2026, 9, 30, 17, 0, tzinfo=tz),
                        attendees=["mirna.sartori@campus.example", "giulia.rossi@campus.example"])
    one = two.model_copy(update={"attendees": ["mirna.sartori@campus.example"]})
    assert follow_attendees(two, one).title == "Reading group with Mirna Sartori"
    assert follow_attendees(two, two).title == two.title


def test_a_value_already_on_the_card_is_already_so() -> None:
    from types import SimpleNamespace
    from assistant.app import _already_so
    from assistant.pipeline.card_reviser import Revision
    draft = SimpleNamespace(content={"to": ["Mirna Sartori"], "subject": "Bandwidth slides request"})
    unchanged = Revision(reason="the reply is the old card unchanged")
    assert _already_so(draft, "change the subject to bandwidth slides request", unchanged)
    assert not _already_so(draft, "change the subject to exam dates", unchanged)


def test_the_day_and_time_said_win_even_said_twice() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import keep_said_day, keep_said_time
    tz = ZoneInfo("Europe/Istanbul")
    now = datetime(2026, 9, 29, 2, 0, tzinfo=tz)                 # a Tuesday night
    wrong = CalendarEvent(title="Meeting", start=datetime(2026, 9, 30, 15, 30, tzinfo=tz), end=datetime(2026, 9, 30, 16, 30, tzinfo=tz))
    asked = ("also put the meeting in my calendar -- about the EmailDraft on screen: Meeting on Thursday at 3 about the user study; "
             "it says: could we meet on Thursday at 3:00 PM to discuss the user study?")
    fixed = keep_said_time(keep_said_day(wrong, asked, now), asked)
    assert fixed.start == datetime(2026, 10, 1, 15, 0, tzinfo=tz) and fixed.end == datetime(2026, 10, 1, 16, 0, tzinfo=tz)
    assert keep_said_day(wrong, "tomorrow or thursday", now).start == wrong.start, "two days named: the model decides"
    assert keep_said_day(wrong, "tomorrow at ten", now).start == wrong.start


def test_a_written_range_and_a_time_zone() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import keep_said_time, strip_zone
    tz = ZoneInfo("Europe/Istanbul")
    wrong = CalendarEvent(title="Meeting", start=datetime(2026, 10, 1, 15, 30, tzinfo=tz), end=datetime(2026, 10, 1, 16, 30, tzinfo=tz))
    fixed = keep_said_time(wrong, "it says: Can we meet on Thursday at 15:00–16:00 Istanbul time to discuss the user study?")
    assert (fixed.start.strftime("%H:%M"), fixed.end.strftime("%H:%M")) == ("15:00", "16:00")
    assert strip_zone("Can we meet on Thursday at 3:00 PM Istanbul time to discuss it?") == "Can we meet on Thursday at 3:00 PM to discuss it?"
    assert strip_zone("at 10:00 (UTC+03:00) as a tentative time") == "at 10:00 as a tentative time"
    assert strip_zone("I have some free time on Friday.") == "I have some free time on Friday."


def test_an_answer_never_claims_an_action_and_the_calendar_is_a_cue() -> None:
    from assistant.action.commitment_detector import SpokenRequestTrigger
    from assistant.models import Situation, Surfaceable
    from assistant.pipeline.card_reviser import check_revision
    from assistant.recall.recall_card import RecallCard
    card = RecallCard(intent_id="00000000-0000-0000-0000-000000000000", expires_at=Surfaceable.expiry(60), form="value",
                      text="The project report is due on November 14.")
    assert check_revision(card, "The project report is due on November 14. Added to calendar.", None, "add that to my calendar") \
        == "an answer may not say an action was done"
    sit = Situation(as_of=datetime.now(timezone.utc), recent_transcript="you: add that to my calendar")
    assert SpokenRequestTrigger("add that to my calendar")(sit) is not None


def test_an_email_that_changes_the_day_or_time_asked_is_caught() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.email import EmailDraft
    from assistant.action.slot_filling import schedule_conflict
    now = datetime(2026, 9, 29, 2, 0, tzinfo=ZoneInfo("Europe/Istanbul"))     # Tuesday
    asked = "email Mirna Sartori asking if we can meet on Thursday at three about the user study"
    bad = EmailDraft(to=["Mirna"], subject="Meeting", body="Hi Mirna,\n\nCould we meet tomorrow at 15:30 to discuss the user study?")
    good = EmailDraft(to=["Mirna"], subject="Meeting on Thursday", body="Hi Mirna,\n\nCould we meet on Thursday at 3 pm about the user study?")
    assert schedule_conflict(bad, asked, now) is not None
    assert schedule_conflict(good, asked, now) is None
    assert schedule_conflict(good, "email mirna about the slides", now) is None
    from assistant.action.slot_filling import strip_zone
    assert strip_zone("Would you be available on Thursday, 2026-10-01 at 15:00 (Europe/Istanbul, UTC+3) to discuss it?") == \
        "Would you be available on Thursday 1 October at 15:00 to discuss it?"


def test_an_email_keeps_no_development_details_and_no_dangling_zone() -> None:
    from assistant.action.slot_filling import strip_dev_detail, strip_zone
    body = ("I'd like to meet to discuss my thesis draft on a minimal-interaction UI. I'd value your guidance on the current rebuild "
            "and the report relaunch planned after finalizing changes on the thesis-action-and-recall branch.\n\nCould we meet for 30 minutes?")
    assert strip_dev_detail(body) == "I'd like to meet to discuss my thesis draft on a minimal-interaction UI.\n\nCould we meet for 30 minutes?"
    assert strip_dev_detail("The lab moved to building 21.") == "The lab moved to building 21."
    assert strip_zone("Please share your preferred times in Istanbul time.") == "Please share your preferred times."


def test_a_time_said_to_an_undated_event_is_its_next_occurrence() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import retime
    tz = ZoneInfo("Europe/Istanbul")
    undated = CalendarEvent(title="Heron deployment")
    morning = datetime(2026, 9, 29, 9, 0, tzinfo=tz)
    evening = datetime(2026, 9, 29, 20, 0, tzinfo=tz)
    assert retime(undated, "change the time to 16.15", morning).start == datetime(2026, 9, 29, 16, 15, tzinfo=tz)
    assert retime(undated, "change the time to 16.15", evening).start == datetime(2026, 9, 30, 16, 15, tzinfo=tz)
    assert retime(undated, "change the time to 16.15") is None, "no clock, no guess"


def test_a_spelled_name_and_a_pasted_correction() -> None:
    """2026-09-29 07:46: "…it was onuçdat altunen" / "A L T U N E N Please
    change it" -- the sentence was pasted into the body, the address kept
    its misheard name."""
    from assistant.action.action_proposal import ActionProposal
    from assistant.models import Surfaceable
    from assistant.pipeline.card_reviser import check_revision, spelled_words, with_spellings
    assert spelled_words("A L T U N E N Please change it") == ["Altunen"]
    assert with_spellings("it was onuçdat altunen A L T U N E N Please change it").endswith("(spelled: Altunen)")
    assert spelled_words("I have to go.") == []
    old = {"to": ["onuq.altdian@acmetech.com.tr"], "cc": [], "bcc": [], "subject": "Deployment", "body": "Hi Onuq,\n\nPlease confirm the scope."}
    card = ActionProposal(intent_id="00000000-0000-0000-0000-000000000000", expires_at=Surfaceable.expiry(60), skill="email",
                          component="EmailDraft", content=old, rationale="x")
    said = "2 section is not correct because it was onuçdat altunen A L T U N E N Please change it (spelled: Altunen)"
    pasted = {**old, "body": old["body"] + "\n2 section is not correct because it was onuçdat altunen"}
    assert check_revision(card, "", pasted, said) == "the words were pasted into the draft, not applied"
    unchanged_name = {**old, "subject": "Deployment update"}
    assert check_revision(card, "", unchanged_name, said) == "the spelled name (Altunen) is not in the revision"
    fixed = {**old, "to": ["onuc.altunen@acmetech.com.tr"], "body": "Hi Onuç,\n\nPlease confirm the scope."}
    assert check_revision(card, "", fixed, said) is None, "the '2 section' is a reference, not a number to write"
    added = {**old, "body": old["body"] + " I need them before Thursday."}
    assert check_revision(card, "", added, "add that I need them before Thursday") is None


def test_a_spelled_word_replaces_the_part_of_the_address_it_names() -> None:
    from assistant.action.skills.email import EmailDraft
    from assistant.action.slot_filling import respell
    draft = EmailDraft(to=["onuq.altdian@acmetech.com.tr"], subject="Deployment", body="Hi Onuq,")
    said = "2 section is not correct because it was onuçdat altunen A L T U N E N Please change it"
    assert respell(draft, said).to == ["onuq.altunen@acmetech.com.tr"]
    assert respell(draft, "the surname is wrong, it is A L T U N E N").to == ["onuq.altunen@acmetech.com.tr"]
    assert respell(draft, "it was altunen A L T U N E N").to == ["onuq.altunen@acmetech.com.tr"], "the part most like the spelling"
    assert respell(draft, "change the subject") is None, "nothing spelled"


def test_a_time_said_with_a_space_is_read_whole() -> None:
    from zoneinfo import ZoneInfo
    from assistant.action.skills.calendar import CalendarEvent
    from assistant.action.slot_filling import keep_said_time
    tz = ZoneInfo("Europe/Istanbul")
    ev = CalendarEvent(title="Dentist", start=datetime(2026, 10, 2, 9, 30, tzinfo=tz), end=datetime(2026, 10, 2, 10, 30, tzinfo=tz))
    assert keep_said_time(ev, "remind me about my dentist appointment on friday at 9 30 at via roma 12").start.strftime("%H:%M") == "09:30"


def test_a_spoken_address_with_a_space_and_routing_on_the_persons_words() -> None:
    from assistant.action.skill_router import SkillRouter
    from assistant.action.skills.email import EmailDraft
    from assistant.action.slot_filling import spoken_recipients
    named = EmailDraft(to=["Selman Karayat"], subject="Status", body="Hi Selman,")
    fixed = spoken_recipients(named, "send an email to selman karayat at acmetech.com.tr about the heron deployment status")
    assert fixed.to == ["selman.karayat@acmetech.com.tr"]
    router = SkillRouter(_router_registry(), llm=FakeLLM({}))
    assert router._route("also email him that I will bring the myo armband -- about the CalendarEvent on screen: Prototype demo") == "email"



def test_an_address_as_heard_is_offered_to_the_model_in_every_valid_reading() -> None:
    from assistant.action.slot_filling import readings
    assert readings("serdar.aydemir.com.tr") == ["serdar@aydemir.com.tr"], "never @com.tr"
    assert "onuc.altunan@acmetech.com.tr" in readings("onuç.altunanetacmetech.com.tr"), "the spoken 'et' run in"
    assert readings("mirna") == []


def test_an_end_said_to_the_card_is_checked_against_the_card_on_screen() -> None:
    """2026-09-29 live (d10): "it ends at four" said to a 14:00-15:00 lab came
    back 16:00-18:00; checked on the revision itself it looked right."""
    before = CalendarEvent(title="Lab", start=datetime(2026, 10, 1, 14, 0, tzinfo=IST), end=datetime(2026, 10, 1, 15, 0, tzinfo=IST),
                           location="Room 5.2", notes="Bring the laptop.")
    moved = before.model_copy(update={"start": datetime(2026, 10, 1, 16, 0, tzinfo=IST), "end": datetime(2026, 10, 1, 18, 0, tzinfo=IST)})
    now = datetime(2026, 9, 29, 11, 0, tzinfo=IST)
    found = problems(moved, request="it ends at four", said="it ends at four", evidence="", now=now, before=before, spoken="it ends at four")
    assert any(p.startswith("`start`") and "14:00" in p for p in found), found
    right = before.model_copy(update={"end": datetime(2026, 10, 1, 16, 0, tzinfo=IST)})
    assert not any("end or length" in p for p in problems(right, request="it ends at four", said="it ends at four", evidence="",
                                                           now=now, before=before, spoken="it ends at four"))
