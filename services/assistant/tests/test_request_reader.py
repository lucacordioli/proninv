"""The Request reader: what the person asked, from the WHOLE minute
(2026-09-28: "decide with the last 1m").

At 20:01 the request arrived as two 10 s chunk rows and the press judged
only the second one ("the nord bank so create it": recall, nothing found).
Now one model call reads every line, labelled by who said it; the cue
words survive only as the fallback when the reader gives no verdict, and
then on everything the person said, never one line."""

from __future__ import annotations

from conftest import FakeLLM
from test_press_routing import build, press

from assistant.pipeline.request_reader import READER_PROMPT, RequestReader, RequestReading, invented

MINUTE_2001 = (
    "you: to the selman.kara at acmetech.com.tr and it is about heron deployment to\n"
    "you: the nord bank so create it"
)
READ_2001 = RequestReading(
    kind="do",
    request="create it to selman.kara@acmetech.com.tr about the heron deployment to the nord bank",
)


class SpyLLM(FakeLLM):
    """A FakeLLM that keeps what each call was shown."""

    def __init__(self, answers=None) -> None:
        super().__init__(answers)
        self.shown: list[tuple[str, str]] = []

    def structured(self, tier, system, user, schema, cache_if=None):
        self.shown.append((system, user))
        return super().structured(tier, system, user, schema, cache_if)


def test_the_reader_is_shown_every_line_of_the_minute() -> None:
    llm = SpyLLM({RequestReading: READ_2001})
    reading = RequestReader(llm)(MINUTE_2001)
    assert reading.kind == "do" and "selman.kara@acmetech.com.tr" in reading.request
    system, user = llm.shown[0]
    assert system == READER_PROMPT
    assert "to the selman.kara at acmetech.com.tr" in user and "the nord bank so create it" in user


def test_the_2001_press_is_an_action_on_the_whole_request() -> None:
    client, _ = build(MINUTE_2001, answers={RequestReading: READ_2001})
    body = press(client)
    assert body["trace"]["routed_to"] == "action", body["trace"]
    assert body["trace"]["routed_by"] == "read the minute: do"
    assert "selman.kara@acmetech.com.tr" in body["trace"]["request"]
    assert body["card"]["component"] == "EmailDraft"


def test_a_reading_that_invents_words_is_refused_and_the_words_decide() -> None:
    made_up = RequestReading(kind="do", request="book a flight to Tokyo for Marianella next Friday morning")
    client, _ = build("you: what was the round trip figure", answers={RequestReading: made_up})
    body = press(client)
    assert body["trace"]["routed_to"] == "recall"
    assert body["trace"]["routed_by"].endswith("(words)")
    assert body["trace"]["reader"].startswith("invented")


def test_a_summary_reading_takes_its_span_from_the_request() -> None:
    reading = RequestReading(kind="summary", request="what did I do yesterday")
    client, _ = build("you: okay so what did I do\nyou: yesterday", answers={RequestReading: reading})
    body = press(client)
    assert body["trace"]["routed_by"] == "read the minute: summary"
    assert body["trace"]["summary_of"] == "yesterday"


def test_a_question_reading_is_recall() -> None:
    reading = RequestReading(kind="ask", request="what was the round trip figure")
    client, _ = build("heard: I'll email you the slides afterwards\nyou: what was the round trip figure",
                      answers={RequestReading: reading})
    body = press(client)
    assert body["trace"]["routed_to"] == "recall" and body["card"]["kind"] == "recall_card"


def test_nothing_asked_of_a_card_is_a_plain_again() -> None:
    from conftest import make_claim
    client, _ = build(
        "you: what did she say about storage",
        correction="you: hmm okay\nheard: and then the flywheel",
        results=[make_claim(text="the round trip is 80%"), make_claim(text="it uses a flywheel")],
        answers={RequestReading: RequestReading(kind="ask", request="what did she say about storage")},
    )
    first = press(client)
    assert first["card"] is not None
    # the words said to the card ask nothing
    llm = client.app.state.request_reader.llm
    llm.answers[RequestReading] = RequestReading(kind="nothing", request="")
    second = press(client)
    assert second["trace"]["next_kind"] == "next candidate", second["trace"]


def test_invented_counts_only_words_the_minute_lacks() -> None:
    minute = "you: to the selman.kara at acmetech.com.tr and it is about heron deployment to\nyou: the nord bank so create it"
    assert invented(READ_2001.request, minute) is None, "joining and repairing the address adds nothing"
    assert invented("send the Tokyo flight booking to Marianella on Friday", minute) is not None


def test_no_model_and_no_reply_give_no_verdict() -> None:
    assert RequestReader(None)("you: hello").kind is None
    assert RequestReader(FakeLLM())("you: hello").kind is None
    assert RequestReader(FakeLLM())("").kind == "nothing"


def test_a_reading_that_repeats_the_prompt_is_refused() -> None:
    """2026-09-29: the request came back as "The card on screen: an answer:
    32 action units in total, the minute, oldest first: Oh, first Describe
    to ELISA program." and drafted an email."""
    echo = RequestReading(kind="do", request="The card on screen: an answer: 32 action units in total, the minute, oldest first: Oh, first Describe to ELISA program.")
    reading = RequestReader(FakeLLM({RequestReading: echo}))("you: Oh, first Describe to ELISA program.", card="an answer: 32 action units in total")
    assert reading.kind is None and reading.reason == "echoed the prompt"


def test_a_first_press_with_nothing_asked_answers_nothing() -> None:
    """2026-09-29: a minute of talk with no question in it came back as a
    card built from whatever memory matched the noise."""
    client, _ = build("you: I don't know what I'm doing\nheard: Tamam, yarın görüşürüz.",
                      answers={RequestReading: RequestReading(kind="nothing", request="")})
    body = press(client)
    assert body["card"] is None
    assert body["trace"]["reason"] == "nothing asked in the minute"


def test_a_translated_request_is_not_invented_but_a_new_name_is() -> None:
    minute = "you: Dün ben Fatih'e neler anlattım?\nyou: Neler paylaştım. Genel olarak bunun özetini var. Ben Selman'im."
    assert invented("Give me a summary of what I told Fatih yesterday", minute) is None
    assert invented("Email Mattias a summary of what I told Fatih yesterday", minute) is not None


def test_a_title_that_names_the_source_is_wrong() -> None:
    from assistant.pipeline.card_layout import title_is_wrong
    assert title_is_wrong("Source: course overview", {"course", "overview"}) == "it names the source, not the subject"



# --- the model decides and fills on every press (2026-09-29) --------------------
#
# Requirement: "we have to take that inference from the LLM for every fucking press
# ... we do not fill, llm fills it".

def test_the_reader_names_the_kind_of_draft_and_no_verb_list_is_asked() -> None:
    from assistant.action.skill_router import SkillChoice
    from assistant.action.skills import CalendarEvent
    from datetime import datetime, timezone
    start = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    reading = RequestReading(kind="do", skill="calendar",
                             request="set up the stock project kickoff with onuc.altunan@acmetech.com.tr")
    client, _ = build("you: set up the stock project kickoff with onuç.altunanetacmetech.com.tr",
                      answers={RequestReading: reading, SkillChoice: SkillChoice(skill="email"),
                               CalendarEvent: CalendarEvent(title="Stock project kickoff", start=start,
                                                            end=start.replace(hour=10), attendees=["onuc.altunan@acmetech.com.tr"])})
    body = press(client)
    assert body["card"]["component"] == "CalendarEvent", "the reader's skill, not the router's 'email'"
    assert body["card"]["content"]["attendees"] == ["onuc.altunan@acmetech.com.tr"], "rebuilt from whisper's run-in 'at', and kept"
    assert ("T1", "SkillChoice") not in client.app.state.request_reader.llm.calls


def test_a_rebuilt_address_is_not_an_invented_word() -> None:
    minute = "you: please compose an email to send it to the serdar.aydemir.com.tr about stockbrothers"
    assert invented("compose an email to serdar@aydemir.com.tr about stockbrothers", minute) is None
    assert invented("create a calendar invite with onuc.altunan@acmetech.com.tr",
                    "you: calendar invite with onuç.altunanetacmetech.com.tr") is None
    assert "name at domain" in READER_PROMPT and "run into the name" in READER_PROMPT


def test_a_draft_the_model_writes_from_whispers_address_passes_and_a_bad_one_goes_back() -> None:
    from assistant.action.skills import EmailDraft
    heard = EmailDraft(to=["serdar.aydemir.com.tr"], subject="Stockbrothers", body="Hi Serdar,")
    fixed = EmailDraft(to=["serdar@aydemir.com.tr"], subject="Stockbrothers", body="Hi Serdar,")
    reading = RequestReading(kind="do", skill="email", request="email serdar.aydemir.com.tr about stockbrothers")
    client, _ = build("you: email to the serdar.aydemir.com.tr about stockbrothers",
                      answers={RequestReading: reading, EmailDraft: [heard, fixed]})
    body = press(client)
    assert body["card"]["content"]["to"] == ["serdar@aydemir.com.tr"]
    users = client.app.state.request_reader.llm.users
    assert any("'serdar.aydemir.com.tr' is an email address as speech recognition wrote it" in u for u in users), "the check told the model, the model fixed it"


def test_an_again_sends_the_card_every_word_and_its_memory_to_the_model() -> None:
    from conftest import make_claim
    from assistant.action.skills import CalendarEvent
    from assistant.pipeline.card_reviser import proposal_revision
    from datetime import datetime, timezone
    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    Rev = proposal_revision(CalendarEvent)
    first = CalendarEvent(title="Kickoff", start=start, end=start.replace(hour=11))
    moved = CalendarEvent(title="Kickoff", start=start.replace(hour=9), end=start.replace(hour=10))
    client, _ = build("you: create a calendar invite for the kickoff on thursday",
                      correction="you: now the time is wrong, let's make it 12 pm",
                      results=[make_claim(text="the kickoff room is 3.1")],
                      answers={RequestReading: RequestReading(kind="do", skill="calendar", request="create a calendar invite for the kickoff"),
                               CalendarEvent: first, Rev: Rev(related=True, content=moved, note="moved")})
    press(client)
    client.app.state.request_reader.llm.answers[RequestReading] = RequestReading(kind="change", request="make it 12 pm")
    second = press(client)
    users = client.app.state.request_reader.llm.users
    revise_prompt = next(u for u in users if u.startswith("Card as shown:"))
    assert "let's make it 12 pm" in revise_prompt and "the kickoff room is 3.1" in revise_prompt
    # The model moved it to the wrong hour: the check sends it back with the
    # time said, and code does not write the time itself.
    assert any("the person said this time" in u for u in users)
    # What is on the card is what the model wrote, never a time code put there.
    written = {first.start, moved.start}
    assert datetime.fromisoformat(second["card"]["content"]["start"]) in written
