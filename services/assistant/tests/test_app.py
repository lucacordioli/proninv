"""End-to-end through the FastAPI app, with fakes for memory and both
LLM tiers -- no network, no model.
"""

from __future__ import annotations

from conftest import FakeLLM, FakeMemory, make_claim
from fastapi.testclient import TestClient

from assistant.app import create_app
from assistant.recall.novelty_gate import NoveltyVerdict
from assistant.recall.query_builder import QueryDraft


def build(results=None, answers=None, live_source=None):
    llm = FakeLLM(
        answers
        if answers is not None
        else {
            QueryDraft: QueryDraft(query="the friday deploy window"),
            NoveltyVerdict: NoveltyVerdict(redundant=False),
        }
    )
    memory = FakeMemory(results or [])

    class NoLiveSituation:
        def current(self):
            return None

    return TestClient(
        create_app(
            memory=memory,
            llm=llm,
            live_source=live_source or NoLiveSituation(),
            similarity_floor=0.0,
        )
    ), memory


def test_recall_with_a_transcript_returns_a_card() -> None:
    client, memory = build(results=[make_claim(text="the deploy window moved to friday")])

    body = client.post("/recall", json={"transcript": "are we shipping friday or monday"}).json()

    assert body["card"] is not None
    assert body["card"]["text"] == "the deploy window moved to friday"
    assert body["card"]["form"] == "value"
    assert body["trace"]["stopped_at"] is None
    assert memory.queries[0].text == "the friday deploy window"


def test_recall_with_no_memory_returns_no_card_and_says_why() -> None:
    client, _ = build(results=[])

    body = client.post("/recall", json={"transcript": "are we shipping friday"}).json()

    assert body["card"] is None
    assert body["trace"]["stopped_at"] == "ranking"
    assert body["trace"]["reason"]


def test_recall_with_no_transcript_and_no_live_situation_says_so() -> None:
    """The honest answer while screenpipe is not running."""
    client, _ = build(results=[make_claim()])

    body = client.post("/recall", json={}).json()

    assert body["card"] is None
    assert body["trace"]["stopped_at"] == "transcript"


def test_the_same_claim_is_not_surfaced_twice_in_a_row() -> None:
    """A press is a request (2026-09-15): pressing the same moment again
    answers again rather than being blocked by what the earlier press
    showed. The "surfaced recently" rule still holds for proactive
    triggers (see test_recall_stages)."""
    client, _ = build(results=[make_claim()])

    first = client.post("/recall", json={"transcript": "are we shipping friday"}).json()
    second = client.post("/recall", json={"transcript": "are we shipping friday"}).json()

    assert first["card"] is not None
    assert second["card"] is not None
    assert second["trace"]["stopped_at"] != "gate"


def test_the_response_always_carries_the_candidates_that_were_considered() -> None:
    """Ranking is inspectable, which is what the "not useful -> next"
    control and the feedback loop will both need.
    """
    client, _ = build(results=[make_claim(text="a"), make_claim(text="b")])

    body = client.post("/recall", json={"transcript": "are we shipping friday"}).json()

    assert len(body["candidates"]) == 2
    assert body["candidates"][0]["rank"] == 1


def test_health() -> None:
    client, _ = build()
    assert client.get("/health").json() == {"status": "ok"}


# --- The action path, end to end through the app -------------------------

from assistant.action import DryRunExecutor  # noqa: E402
from assistant.action.action_query_builder import QueryDraft as ActionQueryDraft  # noqa: E402
from assistant.action.blank_reminder_gate import UpliftVerdict  # noqa: E402
from assistant.action.skill_router import SkillChoice  # noqa: E402
from assistant.action.skills import EmailDraft  # noqa: E402
from conftest import registry  # noqa: E402

HAPPY_ACTION = {
    SkillChoice: SkillChoice(skill="email"),
    ActionQueryDraft: ActionQueryDraft(query="the friday deploy window"),
    UpliftVerdict: UpliftVerdict(uplift=True, what="the deploy moved to friday"),
    EmailDraft: EmailDraft(to=["sarah"], subject="Deploy date", body="Confirming: friday."),
}

TALK = "we agreed the deploy moves to friday, can you let sarah know"


def build_action(results=None, answers=None):
    llm = FakeLLM(answers if answers is not None else dict(HAPPY_ACTION))
    executor = DryRunExecutor()

    class NoLiveSituation:
        def current(self):
            return None

    client = TestClient(
        create_app(
            memory=FakeMemory(results or []),
            llm=llm,
            live_source=NoLiveSituation(),
            registry=registry(),
            executor=executor,
            similarity_floor=0.0,
        )
    )
    return client, executor


def test_action_returns_a_component_shaped_proposal() -> None:
    client, _ = build_action(results=[make_claim(text="the deploy window moved to friday")])

    body = client.post(
        "/action", json={"request": "email sarah the deploy date", "transcript": TALK}
    ).json()

    assert body["proposal"] is not None
    assert body["proposal"]["component"] == "EmailDraft"
    assert body["proposal"]["content"]["subject"] == "Deploy date"
    assert body["proposal"]["memory_uplift"] == "the deploy moved to friday"
    assert body["trace"]["stopped_at"] is None


def test_an_empty_memory_uplift_does_not_stop_a_proposal() -> None:
    """2026-09-23. `/action` is always a request the user made, and a
    request is answered: the gate's "a blank reminder would have done" is
    recorded and carried to the card as an empty `memory_uplift`, not
    turned into silence. (The proactive counterpart, which still stops,
    is in test_action_stages.py.)
    """
    answers = dict(HAPPY_ACTION)
    answers[UpliftVerdict] = UpliftVerdict(uplift=False)
    client, _ = build_action(results=[make_claim()], answers=answers)

    body = client.post("/action", json={"request": "email sarah", "transcript": TALK}).json()

    assert body["proposal"] is not None
    assert body["proposal"]["memory_uplift"] == ""
    assert body["trace"]["stopped_at"] is None
    assert body["trace"]["gate_decisions"] == [
        "the deploy window: kept: no uplift -- a blank reminder would have done"
    ]


def test_a_request_with_nothing_in_memory_still_produces_a_draft() -> None:
    """The silence the course tour actually produced. Memory returns
    nothing at all, so there is no gate verdict to have; the draft is
    written from the request and the conversation, and says so.
    """
    client, _ = build_action(results=[])

    body = client.post("/action", json={"request": "email sarah", "transcript": TALK}).json()

    assert body["proposal"] is not None
    assert body["proposal"]["source_claim_ids"] == []
    assert body["proposal"]["memory_uplift"] == ""
    assert body["trace"]["stopped_at"] is None
    assert body["trace"]["candidates_returned"] == 0


def test_a_recall_shaped_question_does_not_become_an_action() -> None:
    client, _ = build_action(results=[make_claim()])

    body = client.post(
        "/action", json={"request": "what did we decide about the deploy?", "transcript": TALK}
    ).json()

    assert body["proposal"] is None
    assert body["trace"]["stopped_at"] == "trigger"


def test_nothing_executes_without_confirmation() -> None:
    client, executor = build_action(results=[make_claim()])

    client.post("/action", json={"request": "email sarah", "transcript": TALK})

    assert executor.records == []


def test_confirming_a_proposal_executes_it() -> None:
    client, executor = build_action(results=[make_claim()])
    proposal = client.post(
        "/action", json={"request": "email sarah", "transcript": TALK}
    ).json()["proposal"]

    body = client.post(
        "/confirm", json={"proposal_id": proposal["id"], "approved": True}
    ).json()

    assert body["outcome"]["outcome"] == "approved"
    assert body["execution"]["executed"] is False  # dry run: nothing sent
    assert len(executor.records) == 1


def test_a_confirmed_proposal_leaves_the_queue() -> None:
    client, _ = build_action(results=[make_claim()])
    proposal = client.post(
        "/action", json={"request": "email sarah", "transcript": TALK}
    ).json()["proposal"]

    client.post("/confirm", json={"proposal_id": proposal["id"], "approved": True})

    assert client.get("/queue").json()["action"]["live"] is None


def test_editing_at_the_confirm_gate_executes_the_edit() -> None:
    client, executor = build_action(results=[make_claim()])
    proposal = client.post(
        "/action", json={"request": "email sarah", "transcript": TALK}
    ).json()["proposal"]

    body = client.post(
        "/confirm",
        json={
            "proposal_id": proposal["id"],
            "approved": True,
            "edited_content": {"to": ["sarah"], "subject": "Deploy", "body": "Monday, actually."},
        },
    ).json()

    assert body["outcome"]["outcome"] == "edited"
    assert executor.records[0].content["body"] == "Monday, actually."


def test_rejecting_a_proposal_executes_nothing() -> None:
    client, executor = build_action(results=[make_claim()])
    proposal = client.post(
        "/action", json={"request": "email sarah", "transcript": TALK}
    ).json()["proposal"]

    body = client.post(
        "/confirm", json={"proposal_id": proposal["id"], "approved": False}
    ).json()

    assert body["outcome"]["outcome"] == "rejected"
    assert executor.records == []


def test_outcomes_are_inspectable() -> None:
    """Section 9: a silent action path is indistinguishable from a broken
    one unless every proposal and its outcome is recorded.
    """
    client, _ = build_action(results=[make_claim()])
    proposal = client.post(
        "/action", json={"request": "email sarah", "transcript": TALK}
    ).json()["proposal"]
    client.post("/confirm", json={"proposal_id": proposal["id"], "approved": True})

    outcomes = client.get("/outcomes").json()["outcomes"]

    assert len(outcomes) == 1
    assert outcomes[0]["proposal_id"] == proposal["id"]
    assert outcomes[0]["outcome"] == "approved"


def test_confirming_an_unknown_proposal_executes_nothing() -> None:
    client, executor = build_action()

    body = client.post(
        "/confirm", json={"proposal_id": "00000000-0000-0000-0000-000000000000", "approved": True}
    ).json()

    assert body["outcome"]["outcome"] == "rejected"
    assert body["execution"] is None
    assert executor.records == []


# --- The queue, through the app ------------------------------------------


def test_dismissing_a_card_surfaces_the_next_candidate() -> None:
    """08-27's "not useful -> next", end to end and with no second query
    to memory.
    """
    client, memory = build(results=[make_claim(text="first claim"), make_claim(text="second claim")])
    card = client.post("/recall", json={"transcript": "are we shipping friday"}).json()["card"]

    body = client.post("/dismiss", json={"surface_id": card["id"], "reason": "not useful"}).json()

    assert body["next"] is not None
    assert body["next"]["text"] == "second claim"
    assert len(memory.queries) == 1, "advancing must not re-query memory"


def test_running_out_of_candidates_surfaces_nothing() -> None:
    client, _ = build(results=[make_claim(text="the only claim")])
    card = client.post("/recall", json={"transcript": "are we shipping friday"}).json()["card"]

    assert client.post("/dismiss", json={"surface_id": card["id"]}).json()["next"] is None


def test_dismissing_an_action_proposal_does_not_advance() -> None:
    """Rejection is what the confirm gate is for."""
    client, _ = build_action(results=[make_claim(), make_claim()])
    proposal = client.post(
        "/action", json={"request": "email sarah", "transcript": TALK}
    ).json()["proposal"]

    assert client.post("/dismiss", json={"surface_id": proposal["id"]}).json()["next"] is None


def test_one_card_on_screen_and_closing_it_brings_the_other_paths_card() -> None:
    """2026-10-19: "we have to show 1 card at a time regardless of
    being a recall or action." After a proactive call the chat answer and
    the email were on screen together, one per queue. Now the answer waits
    behind the email and comes up when the email is closed. And the close
    still acts only on the queue that holds the card (e2e32: the recall
    queue answered the email's close with its own card, and the email was
    never closed)."""
    from test_surface_queue import a_card, an_intent, ranked
    from assistant.recall import FormSelector
    client, _ = build_action(results=[make_claim(), make_claim()])
    proposal = client.post("/action", json={"request": "email sarah", "transcript": TALK}).json()["proposal"]
    client.app.state.recall_queue.pause_gate._last_change_at = None   # a pause after the talk: only the slot holds it
    answer = a_card("the deploy moved to friday")
    shown = client.app.state.recall_queue.offer(an_intent(user_initiated=False), answer, ranked("a"), FormSelector())
    state = client.get("/queue").json()
    assert shown is None and state["recall"]["live"] is None and state["recall"]["waiting"] == 1, "the answer waits"
    assert state["action"]["live"]["id"] == proposal["id"], "the email stays the one card on screen"

    body = client.post("/dismiss", json={"surface_id": proposal["id"], "reason": "skip"}).json()

    assert body["next"] is None, "the close acted on the email's queue only"
    state = client.get("/queue").json()
    assert state["action"]["live"] is None, "the email is closed"
    assert state["recall"]["live"]["id"] == str(answer.id), "the answer comes up next"
    # a close for a card nobody holds changes nothing
    client.post("/dismiss", json={"surface_id": "no-such-card", "reason": "skip"})
    assert client.get("/queue").json()["recall"]["live"]["id"] == str(answer.id)


def test_the_queue_reports_what_is_live_and_what_happened() -> None:
    client, _ = build(results=[make_claim(text="first"), make_claim(text="second")])
    card = client.post("/recall", json={"transcript": "are we shipping friday"}).json()["card"]
    client.post("/dismiss", json={"surface_id": card["id"], "reason": "not useful"})

    state = client.get("/queue").json()

    assert state["recall"]["live"]["text"] == "second"
    dispositions = [r["disposition"] for r in state["records"]]
    assert "live" in dispositions and "dismissed" in dispositions


# --- The press (09-10): one -> next -> next, three at most, skip ----------


def _three_claims():
    return [make_claim(text=f"claim {n}") for n in ("one", "two", "three", "four")]


def test_a_press_answers_and_pressing_again_gives_the_next_without_a_query() -> None:
    client, memory = build(results=_three_claims())
    body = {"kind": "recall", "transcript": "are we shipping friday"}

    first = client.post("/press", json=body).json()
    second = client.post("/press", json=body).json()
    third = client.post("/press", json=body).json()

    assert [b["answer"] for b in (first, second, third)] == [1, 2, 3]
    assert [b["queried"] for b in (first, second, third)] == [True, False, False]
    assert [b["card"]["text"] for b in (first, second, third)] == ["claim one", "claim two", "claim three"]
    assert len(memory.queries) == 1
    assert second["trace"]["reason"] == "answer 2 of 3, from the same press"


def test_the_fourth_press_says_the_press_is_spent_and_the_fifth_queries_again() -> None:
    client, memory = build(results=_three_claims())
    body = {"kind": "recall", "transcript": "are we shipping friday"}
    for _ in range(3):
        client.post("/press", json=body)

    fourth = client.post("/press", json=body).json()
    fifth = client.post("/press", json=body).json()

    assert fourth["card"] is None and fourth["queried"] is False and fourth["answer"] == 0
    assert "3 answers shown" in fourth["trace"]["reason"]
    assert fifth["queried"] is True
    assert len(memory.queries) == 2


def test_skip_ends_the_press_and_the_next_press_queries() -> None:
    client, memory = build(results=_three_claims())
    body = {"kind": "recall", "transcript": "are we shipping friday"}
    first = client.post("/press", json=body).json()

    skipped = client.post("/dismiss", json={"surface_id": first["card"]["id"], "reason": "skip"}).json()
    after = client.post("/press", json=body).json()

    assert skipped["next"] is None
    assert after["queried"] is True and after["answer"] == 1
    assert len(memory.queries) == 2
    records = client.get("/queue").json()["records"]
    assert [r["reason"] for r in records if r["disposition"] == "dismissed"] == ["skip"]


def test_an_action_press_with_a_different_request_is_a_new_request() -> None:
    """The same request pressed again is "next proposal" (see above); a
    different request while a proposal is live queries afresh."""
    client, _ = build_action(results=[make_claim(), make_claim()])

    first = client.post("/press", json={"kind": "action", "request": "email sarah", "transcript": TALK}).json()
    second = client.post("/press", json={"kind": "action", "request": "email the designer instead", "transcript": TALK}).json()

    assert first["card"]["kind"] == "action_proposal"
    assert second["queried"] is True and second["answer"] == 1
    assert second["card"]["id"] != first["card"]["id"]


def test_an_action_press_with_a_request_and_nothing_said_uses_the_request_as_the_moment() -> None:
    """19-09: a typed request with the microphone off waited 45 s and then
    answered nothing; the request is the user's own words, so it is the
    moment when nothing follows the press."""
    from assistant.pipeline.press_window import PressWindowResult

    class SilentWindow:
        def collect(self, pressed_at=None):
            return PressWindowResult(situation=None, stopped_by="deadline", turns=0, speech_seconds=0.0,
                                     waited_ms=45000.0, source="nothing said within 45 s of the press")

    llm = FakeLLM(dict(HAPPY_ACTION))

    class NoLiveSituation:
        def current(self):
            return None

    client = TestClient(create_app(memory=FakeMemory([make_claim()]), llm=llm, live_source=NoLiveSituation(),
                                   registry=registry(), executor=DryRunExecutor(), similarity_floor=0.0, press_window=SilentWindow()))
    body = client.post("/press", json={"kind": "action", "request": "remind me what game I was playing"}).json()

    assert body["card"] is not None and body["queried"] is True
    assert body["trace"]["transcript_source"] == "the request itself (nothing said within 45 s of the press)"
    assert not body["trace"].get("reason")


def test_an_action_press_without_a_request_says_so() -> None:
    client, _ = build_action()
    body = client.post("/press", json={"kind": "action", "transcript": TALK}).json()
    assert body["card"] is None and "request" in body["trace"]["reason"]


# --- The live press: what follows the press ------------------------------


class ScriptedWindow:
    """Stands in for PressWindow: what the capture chain delivered."""

    def __init__(self, situation, source="after the press: 2 turns, 4.0 s, stopped by pause", stopped_by="pause"):
        from assistant.pipeline.press_window import PressWindowResult
        self.result = PressWindowResult(situation=situation, stopped_by=stopped_by, turns=2 if situation else 0,
                                        speech_seconds=4.0, waited_ms=6500.0, source=source)
        self.presses = 0

    def collect(self, pressed_at=None):
        self.presses += 1
        return self.result


def build_live(results=None, situation=None, source=None, stopped_by="pause"):
    from assistant.models import Situation
    from datetime import datetime, timezone
    llm = FakeLLM({QueryDraft: QueryDraft(query="the friday deploy window"), NoveltyVerdict: NoveltyVerdict(redundant=False)})
    memory = FakeMemory(results or [])
    kwargs = {"situation": situation}
    if source is not None:
        kwargs["source"] = source
    window = ScriptedWindow(stopped_by=stopped_by, **kwargs)

    class NoLiveSituation:
        def current(self):
            return None

    client = TestClient(create_app(memory=memory, llm=llm, live_source=NoLiveSituation(), press_window=window, similarity_floor=0.0))
    return client, memory, window


def test_a_press_without_a_transcript_asks_about_what_followed_it() -> None:
    from assistant.models import Situation
    from datetime import datetime, timezone
    spoken = Situation(as_of=datetime.now(timezone.utc), recent_transcript="SPEAKER_01: what did we decide on friday", active_speaker_ids=[1])
    client, memory, window = build_live(results=[make_claim(text="friday it is")], situation=spoken)

    body = client.post("/press", json={"kind": "recall"}).json()

    assert window.presses == 1
    assert body["card"]["text"] == "friday it is"
    assert body["trace"]["transcript_source"].startswith("after the press")
    assert body["trace"]["press_window_ms"] == 6500.0
    assert body["trace"]["press_stopped_by"] == "pause"
    assert len(memory.queries) == 1


def test_a_replayed_press_never_opens_the_window() -> None:
    client, _, window = build_live(results=[make_claim(text="friday it is")])

    body = client.post("/press", json={"kind": "recall", "transcript": "are we shipping friday"}).json()

    assert window.presses == 0
    assert body["trace"]["transcript_source"] == "replayed transcript"


def test_a_press_with_nothing_said_says_so() -> None:
    client, memory, _ = build_live(situation=None, source="nothing said within 25 s of the press", stopped_by="deadline")

    body = client.post("/press", json={"kind": "recall"}).json()

    assert body["card"] is None
    assert body["trace"]["stopped_at"] == "transcript"
    assert "nothing said" in body["trace"]["reason"]
    assert memory.queries == []


def test_pressing_again_does_not_reopen_the_window() -> None:
    from assistant.models import Situation
    from datetime import datetime, timezone
    spoken = Situation(as_of=datetime.now(timezone.utc), recent_transcript="what did we decide")
    client, _, window = build_live(results=[make_claim(text="one"), make_claim(text="two")], situation=spoken)

    client.post("/press", json={"kind": "recall"})
    second = client.post("/press", json={"kind": "recall"}).json()

    assert window.presses == 1
    assert second["answer"] == 2 and second["queried"] is False


def test_the_queue_reports_the_answer_count_for_a_hotkey_press() -> None:
    client, _ = build(results=[make_claim(text="one"), make_claim(text="two")])
    client.post("/press", json={"kind": "recall", "transcript": "are we shipping friday"})
    client.post("/press", json={"kind": "recall", "transcript": "are we shipping friday"})

    q = client.get("/queue").json()
    assert (q["recall"]["answer"], q["recall"]["max_answers"]) == (2, 3)


def test_a_press_with_a_new_context_queries_instead_of_advancing() -> None:
    """The user picked another moment while a card was live (2026-09-16):
    that is a new press, not the next answer of the old one."""
    client, _ = build(results=[make_claim(text="a"), make_claim(text="b")])

    first = client.post("/press", json={"transcript": "are we shipping friday"}).json()
    second = client.post("/press", json={"transcript": "who owns the deploy checklist"}).json()

    assert first["queried"] is True and first["answer"] == 1
    assert second["queried"] is True and second["answer"] == 1


def test_an_action_press_again_gives_the_next_proposal_without_a_query() -> None:
    """16-09: if the proposal does not fit, press again for the next
    suggestion, composed from the remaining candidates."""
    client, _ = build_action(results=[make_claim(text="a"), make_claim(text="b")])

    first = client.post("/press", json={"kind": "action", "request": "email sarah", "transcript": TALK}).json()
    second = client.post("/press", json={"kind": "action", "request": "email sarah", "transcript": TALK}).json()

    assert first["card"] is not None and first["answer"] == 1 and first["queried"] is True
    assert second["card"] is not None and second["answer"] == 2 and second["queried"] is False
    assert second["card"]["id"] != first["card"]["id"]


def test_the_rules_sent_with_a_press_reach_every_model_call() -> None:
    """The user's rules go on top of every prompt of that press."""
    from assistant.recall.query_builder import QueryDraft
    seen: list[str] = []

    class Spy(FakeLLM):
        def structured(self, tier, system, user, schema, cache_if=None):
            from assistant.pipeline.llm_tiers import with_rules
            seen.append(with_rules(system))
            return super().structured(tier, system, user, schema)

    llm = Spy({QueryDraft: QueryDraft(query="the friday deploy")})
    client = TestClient(create_app(memory=FakeMemory([make_claim()]), llm=llm, live_source=None))
    client.post("/press", json={"transcript": "are we shipping friday", "rules": "Always answer in Italian."})

    assert seen and all("Always answer in Italian." in s for s in seen)
    assert all(s.index("Always answer in Italian.") < s.index("---") for s in seen)


# --- The hybrid memory through the app --------------------------------------


def test_both_stores_feed_a_press_and_the_trace_says_so() -> None:
    from assistant.pipeline.hybrid_memory import HybridMemory
    from datetime import datetime, timezone

    class Raw:
        last_stats = {"ocr": 1, "audio": 0}

        def search(self, query):
            return [{"id": "sp:ocr:1", "text": "Asphalt 8 Gauntlet beat your rival's ghost", "type": "context", "subject": "Asphalt8",
                     "source": "raw", "kind": "screen", "app_name": "Asphalt 8", "timestamp": datetime.now(timezone.utc).isoformat(), "keyword_hits": 1}]

    llm = FakeLLM({QueryDraft: QueryDraft(query="the Asphalt 8 game", horizon="recent"), NoveltyVerdict: NoveltyVerdict(redundant=False)})
    memory = HybridMemory(FakeMemory([make_claim(text="the game page")]), Raw())

    class NoLiveSituation:
        def current(self):
            return None

    client = TestClient(create_app(memory=memory, llm=llm, live_source=NoLiveSituation(), similarity_floor=0.0))
    body = client.post("/press", json={"kind": "recall", "transcript": "what was that racing game I was playing just now"}).json()

    assert body["card"] is not None
    assert body["card"]["source_summary"].startswith("seen in Asphalt 8 · ")
    srcs = body["trace"]["memory_sources"]
    assert srcs["wiki"] == 1 and srcs["raw"] == 1 and srcs["horizon"] == "recent"


def test_the_default_app_builds_a_hybrid_memory_and_the_raw_side_can_be_switched_off(monkeypatch) -> None:
    from assistant.pipeline.hybrid_memory import HybridMemory
    from assistant.app import create_app as build_app
    monkeypatch.setenv("ASSISTANT_RAW_ENABLED", "off")
    app = build_app(llm=FakeLLM())
    memory = app.state.memory
    assert isinstance(memory, HybridMemory) and memory.raw is None
    monkeypatch.setenv("ASSISTANT_RAW_ENABLED", "on")
    app = build_app(llm=FakeLLM())
    assert app.state.memory.raw is not None
