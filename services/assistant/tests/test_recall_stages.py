"""Per-box unit tests for the recall head."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from conftest import FakeLLM, make_claim

from assistant.models import Intent, RankedClaim, Situation
from assistant.recall import ButtonRecallTrigger, CueRecallTrigger, FormSelector, NoveltyGate, QueryBuilder
from assistant.recall.novelty_gate import NoveltyVerdict
from assistant.recall.query_builder import QueryDraft


def intent_for(situation: Situation) -> Intent:
    return Intent(kind="recall", situation=situation, reason="test")


def ranked(claim: dict, score: float = 1.0, rank: int = 1) -> RankedClaim:
    return RankedClaim(claim=claim, score=score, rank=rank)


# --- Recall trigger ---------------------------------------------------

def test_the_button_fires_on_any_non_empty_situation(situation) -> None:
    assert ButtonRecallTrigger()(situation) is not None


def test_the_button_refuses_an_empty_situation(situation) -> None:
    assert ButtonRecallTrigger()(situation.model_copy(update={"recent_transcript": ""})) is None


def test_the_proactive_trigger_refuses_to_pretend_it_works(situation) -> None:
    """It must raise, not return None -- a not-built trigger that returns
    None is indistinguishable from one that simply never fires.
    """
    with pytest.raises(NotImplementedError):
        CueRecallTrigger()(situation)


# --- Query builder ----------------------------------------------------

def test_the_query_builder_uses_the_t1_answer(situation) -> None:
    llm = FakeLLM({QueryDraft: QueryDraft(query="the friday deploy window")})

    query = QueryBuilder(llm=llm)(intent_for(situation))

    assert query.text == "the friday deploy window"
    assert llm.calls == [("T1", "QueryDraft")]


def test_the_query_builder_falls_back_to_the_transcript_when_t1_gives_nothing(situation) -> None:
    """A recall path that cannot run without a reachable model cannot be
    demonstrated offline, and the raw tail is a usable query.
    """
    query = QueryBuilder(llm=FakeLLM())(intent_for(situation))

    assert query.text == situation.recent_transcript.strip()


def test_the_query_builder_trims_to_the_recent_window(situation) -> None:
    long_talk = situation.model_copy(update={"recent_transcript": "x" * 50 + " the part that matters"})

    query = QueryBuilder(llm=None, window_chars=22)(intent_for(long_talk))

    assert query.text == "the part that matters"


def test_no_person_filter_while_identity_is_unresolved(situation) -> None:
    """Section 8: relax the filter, not the query, when identity is
    unavailable. Speaker ids are diarization integers, not people.
    """
    assert QueryBuilder(llm=None)(intent_for(situation)).filters == {}


# --- Novelty gate -----------------------------------------------------

def test_the_gate_drops_candidates_below_the_floor(situation) -> None:
    gate = NoveltyGate(llm=None, similarity_floor=0.5)

    kept = gate(intent_for(situation), [ranked(make_claim(), score=0.2)])

    assert kept == []


def test_the_gate_drops_something_already_said(situation) -> None:
    llm = FakeLLM({NoveltyVerdict: NoveltyVerdict(
        redundant=True, why="stated a moment ago", evidence="when are we actually shipping the release, was it friday or monday",
    )})
    gate = NoveltyGate(llm=llm, similarity_floor=0.0)

    assert gate(intent_for(situation), [ranked(make_claim())]) == []


def test_the_gate_keeps_a_claim_called_redundant_without_a_quote(situation) -> None:
    """A "redundant" verdict has to point at the words of the snippet that
    already say it. Without them (or with an invented quote) the claim is
    shown: one demo run had every page called already-said on nothing."""
    for evidence in ("", "the deploy moved to the following quarter after the review"):
        llm = FakeLLM({NoveltyVerdict: NoveltyVerdict(redundant=True, evidence=evidence)})
        gate = NoveltyGate(llm=llm, similarity_floor=0.0)

        assert len(gate(intent_for(situation), [ranked(make_claim())])) == 1


def test_the_gate_keeps_something_that_adds_detail(situation) -> None:
    llm = FakeLLM({NoveltyVerdict: NoveltyVerdict(redundant=False)})
    gate = NoveltyGate(llm=llm, similarity_floor=0.0)

    assert len(gate(intent_for(situation), [ranked(make_claim())])) == 1


def test_the_gate_fails_open_when_t2_gives_no_verdict(situation) -> None:
    """Failing closed loses the recall silently and looks exactly like a
    broken path; failing open costs one dismissal.
    """
    gate = NoveltyGate(llm=FakeLLM(), similarity_floor=0.0)

    assert len(gate(intent_for(situation), [ranked(make_claim())])) == 1


def test_the_gate_suppresses_a_claim_surfaced_recently(situation) -> None:
    clock = iter([0.0, 1.0, 2.0]).__next__
    gate = NoveltyGate(llm=None, similarity_floor=0.0, suppress_seconds=600.0, clock=clock)
    claim = make_claim()

    gate.mark_surfaced(claim["id"])

    assert gate(intent_for(situation), [ranked(claim)]) == []


def test_a_claim_is_only_suppressed_once_it_was_actually_shown(situation) -> None:
    """Passing the gate is not the same as reaching the user."""
    gate = NoveltyGate(llm=None, similarity_floor=0.0)
    claim = make_claim()

    assert len(gate(intent_for(situation), [ranked(claim)])) == 1
    assert len(gate(intent_for(situation), [ranked(claim)])) == 1


# --- Form selector ----------------------------------------------------

@pytest.mark.parametrize(
    "claim_type,expected_form",
    [
        ("decision", "value"),
        ("preference", "value"),
        ("commitment", "task"),
        ("task", "task"),
        ("context", "frame"),
        ("something-new", "frame"),
    ],
)
def test_the_form_follows_the_claim_type(situation, claim_type, expected_form) -> None:
    card = FormSelector()(intent_for(situation), [ranked(make_claim(claim_type=claim_type))])

    assert card is not None and card.form == expected_form


def test_the_card_carries_one_item_only(situation) -> None:
    """"one item" on the diagram. The queue that would hold the rest is
    the next box along and is not built yet.
    """
    candidates = [ranked(make_claim(text="first"), rank=1), ranked(make_claim(text="second"), rank=2)]

    card = FormSelector()(intent_for(situation), candidates)

    assert card is not None and card.text == "first"
    assert len(card.source_claim_ids) == 1


def test_the_card_names_its_source(situation) -> None:
    card = FormSelector()(intent_for(situation), [ranked(make_claim(speaker="PM"))])

    assert card is not None and "PM" in card.source_summary


def test_a_blank_claim_composes_nothing(situation) -> None:
    assert FormSelector()(intent_for(situation), [ranked(make_claim(text="   "))]) is None


def test_card_cites_the_meeting_and_turns_when_the_memory_knows_them() -> None:
    from assistant.models import Intent, MemoryQuery, RankedClaim, Situation
    from assistant.recall.form_selector import FormSelector
    from datetime import datetime, timezone
    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="are we still on for kinetic?")
    intent = Intent(kind="recall", situation=situation)
    claim = {"id": "c1", "text": "The team decided on kinetic charging with watch-type batteries.",
             "type": "decision", "speaker": "Project Manager", "meeting_id": "ES2004c",
             "turn_start": 546, "turn_end": 549, "timestamp": "2026-09-09T20:35:50Z"}
    card = FormSelector()(intent, [RankedClaim(claim=claim, score=1.0, rank=1)])
    assert card is not None and card.source_summary == "Project Manager · ES2004c turns 546–549"

    no_meeting = {**claim, "meeting_id": None, "turn_start": None, "turn_end": None}
    card = FormSelector()(intent, [RankedClaim(claim=no_meeting, score=1.0, rank=1)])
    assert card.source_summary == "Project Manager · 2026-09-09T20:35:50Z"


def test_novelty_gate_checks_candidates_concurrently_and_keeps_their_order() -> None:
    """Five T2 verdicts used to run one after another; they are independent,
    so they run at once -- and the composer still gets the first survivor."""
    import threading, time
    from assistant.models import Intent, RankedClaim, Situation
    from assistant.recall.novelty_gate import NoveltyGate, NoveltyVerdict
    from datetime import datetime, timezone

    active = 0; peak = 0; lock = threading.Lock()

    class SlowLLM:
        t2 = object()

        def structured(self, tier, system, user, schema, cache_if=None):
            nonlocal active, peak
            with lock:
                active += 1; peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return NoveltyVerdict(redundant="claim-2" in user, evidence="we said friday")

    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="we said friday")
    intent = Intent(kind="recall", situation=situation)
    ranked = [RankedClaim(claim={"id": f"c{i}", "text": f"claim-{i}"}, score=1.0, rank=i) for i in range(1, 6)]

    kept = NoveltyGate(llm=SlowLLM(), similarity_floor=0.0)(intent, ranked)

    assert [c.claim_id for c in kept] == ["c1", "c3", "c4", "c5"]   # order kept, the redundant one dropped
    assert peak > 1                                                # they overlapped


def test_reasoning_effort_reaches_every_tier_call_when_set(monkeypatch) -> None:
    import litellm
    from types import SimpleNamespace
    from assistant.pipeline.llm_tiers import LLMTiers
    seen = []

    def fake_completion(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setenv("ASSISTANT_LLM_REASONING_EFFORT", "minimal")
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano", temperature=1.0)
    tiers.complete(tiers.t1, "s", "u")
    assert seen[-1]["reasoning_effort"] == "minimal"

    monkeypatch.delenv("ASSISTANT_LLM_REASONING_EFFORT")
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano", temperature=1.0)
    tiers.complete(tiers.t1, "s", "u")
    assert "reasoning_effort" not in seen[-1]          # unset -> the provider's default, nothing sent


def test_per_tier_effort_overrides_the_shared_setting(monkeypatch) -> None:
    from assistant.pipeline.llm_tiers import LLMTiers
    monkeypatch.setenv("ASSISTANT_LLM_REASONING_EFFORT", "minimal")
    monkeypatch.setenv("ASSISTANT_LLM_T2_REASONING_EFFORT", "low")
    tiers = LLMTiers(t1_model="m", t2_model="m", temperature=1.0)
    assert (tiers.t1.reasoning_effort, tiers.t2.reasoning_effort) == ("minimal", "low")


def test_query_window_starts_at_a_full_turn() -> None:
    from assistant.models import Intent, Situation
    from assistant.recall.query_builder import QueryBuilder
    from datetime import datetime, timezone
    lines = [f"Speaker {i}: sentence number {i} about the deploy window and the friday plan." for i in range(40)]
    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="\n".join(lines))
    query = QueryBuilder(llm=None, window_chars=300)(Intent(kind="recall", situation=situation))
    assert query.text.startswith("Speaker ")            # no leading fragment
    assert query.text.endswith(lines[-1])


def test_novelty_gate_records_a_decision_per_candidate_in_rank_order() -> None:
    from assistant.models import Intent, RankedClaim, Situation
    from assistant.recall.novelty_gate import NoveltyGate, NoveltyVerdict
    from datetime import datetime, timezone

    class LLM:
        t2 = object()
        def structured(self, tier, system, user, schema, cache_if=None):
            return NoveltyVerdict(redundant="already" in user, evidence="we said friday")

    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="we said friday")
    ranked = [RankedClaim(claim={"id": "a", "subject": "the deploy", "text": "friday"}, score=1.0, rank=1),
              RankedClaim(claim={"id": "b", "subject": "lunch", "text": "already said"}, score=1.0, rank=2),
              RankedClaim(claim={"id": "c", "subject": "budget", "text": "x"}, score=0.05, rank=3)]
    gate = NoveltyGate(llm=LLM(), similarity_floor=0.1)
    gate(Intent(kind="recall", situation=situation), ranked)
    assert gate.decisions == ["the deploy: kept", "lunch: suppressed: already said in the transcript",
                              "budget: suppressed: below the similarity floor"]


def test_a_press_is_not_blocked_by_what_an_earlier_press_showed(situation) -> None:
    """The user asked again; the answer is not the system repeating itself."""
    gate = NoveltyGate(llm=None, similarity_floor=0.0, suppress_seconds=600.0)
    claim = make_claim()
    gate.mark_surfaced(claim["id"])
    intent = Intent(kind="recall", situation=situation, user_initiated=True)

    assert len(gate(intent, [ranked(claim)])) == 1


def _page(text: str, subject: str) -> dict:
    claim = make_claim(text=text, claim_type="context")
    claim["subject"] = subject
    return claim


def test_the_form_selector_answers_from_the_pages_when_it_has_a_model(situation) -> None:
    """On a page memory the card is the answer, not the page (2026-09-15)."""
    from assistant.recall.form_selector import ComposedAnswer
    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=True, answer="Mirna Sartori and Mattias Grecchi.", source="mirna sartori", form="value")})
    pages = [
        ranked(_page("Mirna Sartori is the lecturer of the MITA course. " * 40, "mirna sartori"), rank=1),
        ranked(_page("Mattias Grecchi teaches HTML, CSS and JavaScript.", "mattias grecchi"), score=0.9, rank=2),
    ]
    card = FormSelector(llm=llm)(intent_for(situation), pages)

    assert card is not None and card.form == "value"
    assert card.text == "Mirna Sartori and Mattias Grecchi."
    assert card.source_summary.startswith("mirna sartori")
    assert len(card.text) < 100


def test_the_form_selector_gives_no_card_when_the_pages_do_not_hold_the_answer(situation) -> None:
    from assistant.recall.form_selector import ComposedAnswer
    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=False)})

    assert FormSelector(llm=llm)(intent_for(situation), [ranked(make_claim(text="unrelated"))]) is None


def test_the_form_selector_reads_the_overview_as_course_context(situation) -> None:
    from assistant.recall.form_selector import ComposedAnswer
    seen = {}

    class Spy(FakeLLM):
        def structured(self, tier, system, user, schema, cache_if=None):
            seen["user"] = user
            return super().structured(tier, system, user, schema)

    llm = Spy({ComposedAnswer: ComposedAnswer(found=True, answer="Mirna Sartori and Mattias Grecchi teach it.", source="course overview", form="value")})
    card = FormSelector(llm=llm, context=lambda: "MITA is taught by Mirna Sartori and Mattias Grecchi.")(
        intent_for(situation), [ranked(_page("Mattias Grecchi teaches HTML.", "mattias grecchi"))]
    )

    assert "### course overview" in seen["user"]
    assert card is not None and card.source_summary == "course overview"


def test_a_citation_of_the_overview_is_corrected_to_the_page_that_holds_the_answer(situation) -> None:
    """2026-09-20: nano answered "Gauntlet" and cited "course overview",
    a page with no such word; only the "game" page had it. The card names
    the page that holds the answer. A word the overview does hold keeps
    the model's citation."""
    from assistant.recall.form_selector import ComposedAnswer
    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=True, answer="Gauntlet", source="course overview", form="value")})
    selector = FormSelector(llm=llm, context=lambda: "MITA is taught by Mirna Sartori and Mattias Grecchi.")
    card = selector(intent_for(situation), [
        ranked(_page("The notification center shows lap times.", "notification center")),
        ranked(_page("The game supports Single Player, Gauntlet and Quick Race modes.", "game")),
    ])
    assert card is not None and card.source_summary.startswith("game")

    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=True, answer="Mirna Sartori teaches it.", source="course overview", form="value")})
    card = FormSelector(llm=llm, context=lambda: "MITA is taught by Mirna Sartori and Mattias Grecchi.")(
        intent_for(situation), [ranked(_page("Mirna Sartori explained ELIZA.", "mirna sartori"))])
    assert card is not None and card.source_summary == "course overview"


# --- The hybrid memory's raw blocks in the answer step ------------------------


def _raw_screen(text="The game supports Single Player, Gauntlet and Quick Race modes.", minutes_ago=5):
    from datetime import datetime, timedelta, timezone
    return {"id": "sp:ocr:1", "text": text, "type": "context", "subject": "Asphalt8", "source": "raw", "kind": "screen",
            "app_name": "Asphalt 8", "timestamp": (datetime(2026, 9, 21, 13, 32, tzinfo=timezone.utc) - timedelta(minutes=minutes_ago)).isoformat(), "score": 0.7}


def _raw_speech(text="the deadline is next friday at noon", speaker="Mirna"):
    return {"id": "sp:audio:7:0.0", "text": text, "type": "context", "subject": speaker, "source": "raw", "kind": "speech",
            "speaker": speaker, "timestamp": "2026-09-21T15:02:10+00:00", "score": 0.8}


def test_raw_blocks_are_titled_by_where_and_when_and_cited_that_way(situation) -> None:
    from datetime import timezone
    from assistant.recall.form_selector import ComposedAnswer
    seen = {}

    class Spy(FakeLLM):
        def structured(self, tier, system, user, schema, cache_if=None):
            seen["user"] = user
            return super().structured(tier, system, user, schema)

    llm = Spy({ComposedAnswer: ComposedAnswer(found=True, answer="You were playing Asphalt 8, in Gauntlet mode.", source="seen in Asphalt 8 at 13:27", form="value")})
    card = FormSelector(llm=llm, tz=timezone.utc)(intent_for(situation), [ranked(_raw_screen()), ranked(_raw_speech())])

    assert "### seen in Asphalt 8 at 13:27" in seen["user"] and "### said by Mirna at 15:02" in seen["user"]
    assert card is not None and card.source_summary == "seen in Asphalt 8 · 13:27"
    assert card.source_claim_ids == ["sp:ocr:1"]


def test_a_speech_block_cites_the_speaker_and_the_fallback_card_does_too(situation) -> None:
    from datetime import timezone
    from assistant.recall.form_selector import ComposedAnswer
    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=True, answer="Next Friday at noon.", source="said by Mirna at 15:02", form="value")})
    card = FormSelector(llm=llm, tz=timezone.utc)(intent_for(situation), [ranked(_raw_speech()), ranked(_raw_screen())])
    assert card.source_summary == "said by Mirna · 15:02" and card.source_claim_ids == ["sp:audio:7:0.0"]

    plain = FormSelector(tz=timezone.utc)(intent_for(situation), [ranked(_raw_speech())])
    assert plain.source_summary == "said by Mirna · 15:02" and plain.form == "frame"


def test_an_overview_citation_is_corrected_to_a_raw_block_that_holds_the_answer(situation) -> None:
    from datetime import timezone
    from assistant.recall.form_selector import ComposedAnswer
    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=True, answer="Gauntlet", source="course overview", form="value")})
    card = FormSelector(llm=llm, tz=timezone.utc, context=lambda: "MITA is taught by Mirna Sartori.")(
        intent_for(situation), [ranked(_raw_screen())])
    assert card.source_summary == "seen in Asphalt 8 · 13:27"


def test_the_query_carries_horizon_keywords_and_the_press_time(situation) -> None:
    from assistant.recall.query_builder import QueryBuilder, QueryDraft
    # "past" rather than "recent": this fixture's transcript carries no
    # recency cue, and since 2026-09-22 the model cannot reach "recent"
    # unaided (see test_an_explicit_cue_beats_the_models_guess). What is
    # under test here is that the horizon is carried into the query at
    # all, along with the keywords and the press time.
    q = QueryBuilder(llm=FakeLLM({QueryDraft: QueryDraft(query="the Asphalt 8 racing game and its Gauntlet mode", horizon="past")}))(intent_for(situation))
    assert q.horizon == "past" and q.not_after == situation.as_of
    assert q.keywords[:2] == ["asphalt", "gauntlet"] and len(q.keywords) <= 4

    from assistant.models import Situation
    from datetime import datetime, timezone
    said = Situation(as_of=datetime.now(timezone.utc), recent_transcript="sorry, what did she just say the deadline was?")
    q2 = QueryBuilder(llm=FakeLLM({QueryDraft: QueryDraft(query="the deadline she announced")}))(intent_for(said))
    assert q2.horizon == "recent" and "deadline" in q2.keywords

    q3 = QueryBuilder()(intent_for(situation))   # no model: the tail, horizon from cues
    assert q3.horizon == "any" and q3.text


def test_a_short_transcripts_first_line_is_kept_for_the_query(situation) -> None:
    from assistant.models import Situation
    from assistant.recall.query_builder import QueryBuilder
    from datetime import datetime, timezone
    short = Situation(as_of=datetime.now(timezone.utc), recent_transcript="Student B: sorry, what did she just say the deadline was?\nStudent A: something about next week")
    q = QueryBuilder()(intent_for(short))
    assert q.text.startswith("Student B: sorry, what did she just say") and q.horizon == "recent"
    long = Situation(as_of=datetime.now(timezone.utc), recent_transcript="z" * 300 + "\nStudent B: " + "b" * 1100)
    assert QueryBuilder(window_chars=1200)(intent_for(long)).text.startswith("Student B: bbb")   # the cut turn is dropped


# --- Silence stays correct on this head -------------------------------

def test_recall_stops_when_memory_returns_nothing_and_when_the_gate_keeps_nothing(situation) -> None:
    """Moved here from the shared contract on 2026-09-23, when the action
    head stopped sharing it: a request the user made now always produces a
    draft, from the conversation alone if need be. Recall has no such
    answer to give -- a card with no claim is nothing -- so both silences
    stay, and this is where they are now checked.
    """
    from conftest import FakeMemory, RecallHead
    from assistant.pipeline import run

    empty = run(situation, memory=FakeMemory([]), **RecallHead.stages(RecallHead.happy_llm()))
    assert empty.surfaceable is None and empty.trace.stopped_at == "ranking"

    stages = RecallHead.stages(RecallHead.happy_llm())
    stages["gate"] = lambda intent, ranked: []
    suppressed = run(situation, memory=FakeMemory([make_claim()]), **stages)
    assert suppressed.surfaceable is None and suppressed.trace.stopped_at == "gate"


# -- the horizon: which store a press leans on ------------------------


def test_asking_what_she_said_is_not_a_recency_cue() -> None:
    """"What did she say about that" is how anyone asks about anything
    anyone ever said. Only "just say" means the last minute.

    2026-09-22: it matched the recent cue, which weights the raw screen
    store over the wiki, and a question about February's lecture came
    back answered from an OCR frame of the editor open at the time --
    while the wiki had returned exactly the right pages.
    """
    from assistant.recall.keywords import horizon_of

    assert horizon_of("what did she say about the reading rate") == "any"
    assert horizon_of("I'm going through the slides from the first lecture, "
                      "what did she say the numbers were") == "past"
    # Still recent when they really do mean the last minute.
    assert horizon_of("what did she just say") == "recent"
    assert horizon_of("what game was I playing a minute ago") == "recent"


def test_an_explicit_cue_beats_the_models_guess() -> None:
    """The press model is a nano tier and gets the horizon wrong; the
    cues fire only on narrow phrases, so where they speak they decide."""
    from assistant.recall.query_builder import QueryBuilder, QueryDraft

    def query_for(transcript: str) -> str:
        situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript=transcript)
        builder = QueryBuilder(llm=None)
        # The model always guesses "recent"; the cues decide whether it matters.
        builder._draft = lambda tail: QueryDraft(query="x", horizon="recent")
        return builder(Intent(kind="recall", situation=situation)).horizon

    assert query_for(
        "Student A: I'm going through the slides from the first lecture.\n"
        "Student B: what did she say the reading rate was?"
    ) == "past"

    # Where the conversation gives no cue, the model may not reach for
    # "recent" on its own: that boost is what let desktop chrome outrank
    # the course wiki, and the model over-triggers it.
    assert query_for("Student A: and the caching one?") == "any"

    # It may still reach "past" unaided -- that mistake costs nothing.
    situation = Situation(as_of=datetime.now(timezone.utc),
                          recent_transcript="Student A: and the caching one?")
    builder = QueryBuilder(llm=None)
    builder._draft = lambda tail: QueryDraft(query="x", horizon="past")
    assert builder(Intent(kind="recall", situation=situation)).horizon == "past"


def test_a_refusal_is_asked_again_before_it_is_believed(situation) -> None:
    """The reasoning models are pinned to temperature 1, so "the notes do
    not contain it" is one sample.

    2026-09-23, measured across repeated tour runs: two of four questions
    flipped between the right answer and a refusal, with the number on
    the page both times. One more ask costs a nano call and halves that.
    """
    from assistant.recall.form_selector import ComposedAnswer

    class Flaky:
        """Refuses once, then finds it."""

        def __init__(self) -> None:
            self.asked = 0
            self.t2 = self.t1 = FakeLLM({}).t1

        def structured(self, tier, system, user, schema, cache_if=None):
            self.asked += 1
            if self.asked == 1:
                return ComposedAnswer(found=False, answer="", source="", form="value")
            return ComposedAnswer(found=True, answer="468 pixels", source="css units", form="value")

    llm = Flaky()
    card = FormSelector(llm=llm)(intent_for(situation), [ranked(_page("Below 468 pixels is mobile.", "css units"))])

    assert llm.asked == 2
    assert card is not None and "468" in card.text


def test_a_refusal_twice_over_is_taken_at_its_word(situation) -> None:
    from assistant.recall.form_selector import ComposedAnswer

    class Adamant:
        def __init__(self) -> None:
            self.asked = 0
            self.t2 = self.t1 = FakeLLM({}).t1

        def structured(self, tier, system, user, schema, cache_if=None):
            self.asked += 1
            return ComposedAnswer(found=False, answer="", source="", form="value")

    llm = Adamant()
    card = FormSelector(llm=llm)(intent_for(situation), [ranked(_page("Something else entirely.", "other"))])

    assert llm.asked == 2, "asked twice, not more"
    assert card is None


def test_a_frame_with_no_app_is_cited_as_seen_on_screen(situation) -> None:
    """The capture engine now declines to name an app when it cannot tell
    which window the pixels belonged to (2026-09-23: it used to name
    whichever app macOS called frontmost, filing a Terminal under
    "Asphalt 8"). The citation has to read "seen on screen", not the
    "seen in screen" the old `or subject` fallback produced.
    """
    from datetime import timezone
    from assistant.recall.form_selector import FormSelector

    selector = FormSelector(llm=None, tz=timezone.utc)
    unnamed = dict(_raw_screen(), app_name="", subject="screen")

    assert selector._title(ranked(unnamed)) == "seen on screen at 13:27"
    assert selector._source_summary(ranked(unnamed)) == "seen on screen · 13:27"

    # A named frame is unchanged, and a window name stands in for a
    # missing app rather than being dropped.
    assert selector._title(ranked(_raw_screen())) == "seen in Asphalt 8 at 13:27"
    windowed = dict(_raw_screen(), app_name="", window_name="Terminal — bash")
    assert selector._source_summary(ranked(windowed)) == "seen in Terminal — bash · 13:27"


# --- prompt echo is not an answer (2026-09-24, tour scenario 10) -------------


def test_the_answer_prompt_no_longer_contains_the_sentence_that_got_echoed() -> None:
    from assistant.recall.form_selector import ANSWER_PROMPT, _echoes_prompt
    assert "page to use" not in ANSWER_PROMPT.lower()
    assert _echoes_prompt("The page to use is: course overview.")
    assert _echoes_prompt("the first page, course overview, is the map of the whole")
    assert not _echoes_prompt("Asphalt 8")
    assert not _echoes_prompt("The deadline is next Friday at noon.")


def test_an_echoed_answer_is_asked_again_and_never_cached() -> None:
    """The first sample parrots the prompt; the second is a real answer.
    The card must carry the second, and the first must never reach the
    cache (cache_if refuses it)."""
    from assistant.recall.form_selector import ComposedAnswer, FormSelector
    from conftest import FakeLLM, make_claim
    from assistant.models import Intent, Situation, RankedClaim
    from datetime import datetime, timezone

    class Sequenced(FakeLLM):
        def __init__(self, seq):
            super().__init__({}); self.seq = list(seq); self.cache_verdicts = []
        def structured(self, tier, system, user, schema, cache_if=None):
            self.calls.append((tier.name, schema.__name__))
            out = self.seq.pop(0) if self.seq else None
            if cache_if is not None and out is not None: self.cache_verdicts.append(bool(cache_if(out)))
            return out

    echo = ComposedAnswer(found=True, answer="The page to use is: course overview.", source="course overview", form="value")
    real = ComposedAnswer(found=True, answer="Asphalt 8", source="Asphalt 8", form="value")
    llm = Sequenced([echo, real])
    fs = FormSelector(llm=llm)
    sit = Situation(as_of=datetime.now(timezone.utc), recent_transcript="what racing game was i playing")
    intent = Intent(kind="recall", situation=sit, reason="press", user_initiated=True, payload={})
    claim = make_claim(text="ASPHALT 8 GAUNTLET Beat your rival's ghost!"); claim["subject"] = "Asphalt 8"
    ranked = [RankedClaim(claim=claim, score=0.9, rank=1)]

    card = fs(intent, ranked)

    assert card is not None and card.text == "Asphalt 8"
    assert llm.cache_verdicts == [False, True], "the echo must not be cached; the real answer may be"

    llm2 = Sequenced([echo, echo])
    assert FormSelector(llm=llm2)(intent, ranked) is None, "echoed twice: no card, not a cached echo"


# --- the citation must name what actually held the answer (2026-09-24) -------


def _raw(id, text, kind="screen", **extra):
    from datetime import datetime, timezone
    return {"id": id, "text": text, "type": "context", "source": "raw", "kind": kind,
            "app_name": "Asphalt 8", "speaker": "Mirna", "subject": "Asphalt 8",
            "timestamp": datetime.now(timezone.utc).isoformat(), **extra}


def test_a_shared_stopword_no_longer_hands_the_citation_to_the_map() -> None:
    from assistant.recall.form_selector import _page_holding
    from assistant.models import RankedClaim
    overview = "The course runs until the next lecture; topics by week."       # shares "next" only
    turn = RankedClaim(claim=_raw("t1", "so the deadline for the second assignment is next Friday at noon", kind="speech"), score=0.9, rank=1)
    page = RankedClaim(claim={"id": "p1", "text": "CSS units and viewport thresholds", "subject": "css units"}, score=0.5, rank=2)
    assert _page_holding("The deadline is next Friday at noon.", [turn, page], overview) is turn


def test_a_raw_row_wins_a_tie_with_the_map() -> None:
    from assistant.recall.form_selector import _page_holding
    from assistant.models import RankedClaim
    overview = "During the weekly meeting the lecturer mentioned Asphalt once."    # holds "asphalt" too
    row = RankedClaim(claim=_raw("r1", "ASPHALT 8 GAUNTLET Beat your rival's ghost!"), score=0.9, rank=1)
    assert _page_holding("Asphalt 8", [row], overview) is row


def test_the_map_keeps_the_citation_when_it_holds_more_of_the_answer() -> None:
    from assistant.recall.form_selector import _page_holding
    from assistant.models import RankedClaim
    overview = "Mirna Sartori teaches MITA; the course covers voice interfaces and gesture input."
    page = RankedClaim(claim={"id": "p1", "text": "gesture input basics", "subject": "gesture"}, score=0.5, rank=1)
    assert _page_holding("Mirna Sartori teaches MITA, covering voice interfaces.", [page], overview) is None


def test_a_raw_answer_is_filed_under_the_raw_row_not_the_map() -> None:
    from assistant.recall.form_selector import ComposedAnswer, FormSelector
    from assistant.models import Intent, RankedClaim, Situation
    from conftest import FakeLLM
    from datetime import datetime, timezone
    llm = FakeLLM({ComposedAnswer: ComposedAnswer(found=True, answer="The deadline is next Friday at noon.", source="course overview", form="value")})
    fs = FormSelector(llm=llm, context=lambda: "The course runs until the next lecture.")
    sit = Situation(as_of=datetime.now(timezone.utc), recent_transcript="what did she just say the deadline was")
    intent = Intent(kind="recall", situation=sit, reason="press", user_initiated=True, payload={})
    turn = RankedClaim(claim=_raw("t1", "the deadline for the second assignment is next Friday at noon", kind="speech"), score=0.9, rank=1)
    card = fs(intent, [turn])
    assert card is not None
    assert "course overview" not in card.source_summary
    assert card.source_summary.startswith("said by Mirna"), card.source_summary


def test_the_refusal_retry_count_is_a_knob(situation) -> None:
    """One retry is the default (the two tests above). ASSISTANT_ANSWER_RETRIES
    can buy more samples of a temperature-1 model at a round trip each, or
    none at all."""
    from assistant.recall.form_selector import ComposedAnswer

    class Adamant:
        def __init__(self) -> None:
            self.asked = 0
            self.t2 = self.t1 = FakeLLM({}).t1

        def structured(self, tier, system, user, schema, cache_if=None):
            self.asked += 1
            return ComposedAnswer(found=False, answer="", source="", form="value")

    for retries, expected in ((0, 1), (1, 2), (3, 4)):
        llm = Adamant()
        card = FormSelector(llm=llm, refusal_retries=retries)(intent_for(situation), [ranked(_page("Something else entirely.", "other"))])
        assert card is None and llm.asked == expected, (retries, llm.asked)

    class ThirdTimeLucky:
        def __init__(self) -> None:
            self.asked = 0
            self.t2 = self.t1 = FakeLLM({}).t1

        def structured(self, tier, system, user, schema, cache_if=None):
            self.asked += 1
            if self.asked < 3:
                return ComposedAnswer(found=False, answer="", source="", form="value")
            return ComposedAnswer(found=True, answer="468 pixels", source="css units", form="value")

    llm = ThirdTimeLucky()
    assert FormSelector(llm=llm, refusal_retries=1)(intent_for(situation), [ranked(_page("Below 468 pixels is mobile.", "css units"))]) is None
    llm = ThirdTimeLucky()
    card = FormSelector(llm=llm, refusal_retries=2)(intent_for(situation), [ranked(_page("Below 468 pixels is mobile.", "css units"))])
    assert card is not None and "468" in card.text and llm.asked == 3



def test_a_refusal_written_as_prose_is_not_an_answer(situation) -> None:
    """On the real banner (2026-09-27): "The notes do not provide bits-per-
    second values for speech or reading..." came back with found=true and
    was shown as a card, cited to the course overview, while the bandwidth
    page holds the numbers. A refusal in prose gets the refusal's treatment:
    asked again, and believed only after the retries."""
    from assistant.recall.form_selector import ComposedAnswer, _reads_as_refusal

    for text in ("The notes do not provide bits-per-second values for speech or reading.",
                 "There is no mention of a deadline in these pages.",
                 "No specific number is given for the action units.",
                 "The page does not contain a specific deadline value."):
        assert _reads_as_refusal(text), text
    assert not _reads_as_refusal("The notes give 39 bps for speech and 65 bps for reading.")
    assert not _reads_as_refusal("Below 468 pixels is mobile; the notes do not say more, but that is the threshold.")

    class ProseRefusal:
        def __init__(self) -> None:
            self.asked = 0
            self.t2 = self.t1 = FakeLLM({}).t1

        def structured(self, tier, system, user, schema, cache_if=None):
            self.asked += 1
            if self.asked == 1:
                return ComposedAnswer(found=True, answer="The notes do not provide the number of action units.", source="course overview", form="value")
            return ComposedAnswer(found=True, answer="32 action units.", source="facial action coding system", form="value")

    llm = ProseRefusal()
    card = FormSelector(llm=llm)(intent_for(situation), [ranked(_page("FACS has 32 action units.", "facial action coding system"))])
    assert llm.asked == 2 and card is not None and "32" in card.text

    class AlwaysProse(ProseRefusal):
        def structured(self, tier, system, user, schema, cache_if=None):
            self.asked += 1
            return ComposedAnswer(found=True, answer="The notes do not provide the number of action units.", source="course overview", form="value")

    llm = AlwaysProse()
    assert FormSelector(llm=llm)(intent_for(situation), [ranked(_page("Something else.", "other"))]) is None
    assert llm.asked == 2, "asked again once, then believed -- never shown"


# --- the gate and the composer overlap (2026-09-29, latency) -------------------

def _overlap_run(suppress_first: bool):
    from assistant.models import MemoryQuery
    from assistant.pipeline.orchestrator import run

    now = datetime.now(timezone.utc)
    situation = Situation(as_of=now, recent_transcript="you: how many action units")
    claims = [RankedClaim(claim=make_claim(text=t), score=0.9 - i / 10, rank=i) for i, t in enumerate(["32 units", "five levels"])]
    composed: list[list[str]] = []

    class Gate:
        parallel_with_compose = True
        decisions: list = []

        def __call__(self, intent, ranked):
            return ranked[1:] if suppress_first else list(ranked)

    def composer(intent, kept):
        from assistant.models import Surfaceable
        from assistant.recall.recall_card import RecallCard
        composed.append([c.text for c in kept])
        return RecallCard(intent_id=intent.id, expires_at=Surfaceable.expiry(60), form="value", text=f"card from {kept[0].text}") if kept else None

    result = run(
        situation,
        trigger=lambda s: Intent(kind="recall", situation=s, reason="press", user_initiated=True),
        query_builder=lambda i: MemoryQuery(text="action units"),
        memory=type("M", (), {"search": lambda self, q: []})(),
        ranker=lambda i, c, q: claims,
        gate=Gate(),
        composer=composer,
    )
    return result, composed


def test_the_overlapped_card_is_the_one_the_sequential_run_would_make() -> None:
    result, composed = _overlap_run(suppress_first=False)
    assert result.surfaceable.text == "card from 32 units"
    assert composed == [["32 units", "five levels"]], "composed once, while the gate judged"


def test_a_suppression_composes_again_from_what_the_gate_kept() -> None:
    result, composed = _overlap_run(suppress_first=True)
    assert result.surfaceable.text == "card from five levels", "the suppressed candidate never reaches the card"
    assert composed[-1] == ["five levels"]


def test_the_recall_query_excludes_the_question_said_aloud(situation) -> None:
    """13 Oct 2026, the calibration run: the spoken question reached the raw
    store by the microphone and by the speakers, and both copies filled the
    composer's top three. The request's own words are never its evidence."""
    intent = intent_for(situation)
    intent.payload["request"] = "how many beta users did Daniela say we have"
    query = QueryBuilder(llm=FakeLLM())(intent)
    assert query.exclude_own_words == "how many beta users did Daniela say we have"
    bare = intent_for(situation)
    bare.payload.pop("request", None)
    assert QueryBuilder(llm=FakeLLM())(bare).exclude_own_words is None
