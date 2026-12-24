"""The LLM -> JSON arm: one T2 call shapes a composed card into a layout."""

from __future__ import annotations

from conftest import FakeLLM, make_claim
from fastapi.testclient import TestClient

from assistant.app import create_app
from assistant.models import Situation, Surfaceable
from assistant.pipeline.card_layout import CardLayout, LayoutBlock, LayoutComposer
from assistant.recall.novelty_gate import NoveltyVerdict
from assistant.recall.query_builder import QueryDraft
from assistant.recall.recall_card import RecallCard
from conftest import FakeMemory
from datetime import datetime, timezone
from uuid import uuid4

A_LAYOUT = CardLayout(
    title="Battery: kinetic, decided",
    blocks=[LayoutBlock(type="bullets", content=["kinetic charging with a watch-type battery", "solar dropped"])],
    emphasis=0, show_source=True, tone="reminder", followup="Why was solar dropped?",
)


def a_card(text="kinetic charging with a watch-type battery; solar dropped") -> RecallCard:
    return RecallCard(intent_id=uuid4(), expires_at=Surfaceable.expiry(90), form="value", text=text,
                      source_claim_ids=["c1"], source_summary="ES2004c turns 404-603")


def test_the_composer_shapes_a_card_with_one_t2_call() -> None:
    llm = FakeLLM({CardLayout: A_LAYOUT})
    made = LayoutComposer(llm)(a_card(), transcript="what did we decide on the battery")

    assert made.layout == A_LAYOUT
    assert llm.calls == [("T2", "CardLayout")]
    assert made.cached is False


def test_the_same_card_is_laid_out_once() -> None:
    llm = FakeLLM({CardLayout: A_LAYOUT})
    composer = LayoutComposer(llm)
    card = a_card()
    composer(card)
    again = composer(card)

    assert again.cached is True and again.layout == A_LAYOUT
    assert len(llm.calls) == 1


def test_a_failed_call_yields_no_layout_and_a_reason() -> None:
    made = LayoutComposer(FakeLLM({}))(a_card())
    assert made.layout is None
    assert "failed" in made.reason


def test_an_out_of_range_emphasis_is_dropped() -> None:
    bad = A_LAYOUT.model_copy(update={"emphasis": 7})
    made = LayoutComposer(FakeLLM({CardLayout: bad}))(a_card())
    assert made.layout is not None and made.layout.emphasis is None


def test_the_prompt_carries_the_card_and_the_moment_but_the_call_is_off_when_disabled() -> None:
    llm = FakeLLM({CardLayout: A_LAYOUT})
    made = LayoutComposer(llm, enabled=False)(a_card())
    assert made.layout is None and llm.calls == []


# --- through the app ------------------------------------------------------


def build(results=None, with_layout=True, env_render=None, monkeypatch=None):
    answers = {QueryDraft: QueryDraft(query="the battery"), NoveltyVerdict: NoveltyVerdict(redundant=False)}
    if with_layout:
        answers[CardLayout] = A_LAYOUT
    llm = FakeLLM(answers)

    class NoLiveSituation:
        def current(self):
            return None

    if monkeypatch is not None:
        if env_render is None:
            monkeypatch.delenv("ASSISTANT_CARD_RENDER", raising=False)
        else:
            monkeypatch.setenv("ASSISTANT_CARD_RENDER", env_render)
    client = TestClient(create_app(memory=FakeMemory(results or []), llm=llm, live_source=NoLiveSituation(), similarity_floor=0.0))
    return client, llm


def test_a_fixed_press_makes_no_layout_call(monkeypatch) -> None:
    client, llm = build(results=[make_claim(text="kinetic")], monkeypatch=monkeypatch)
    body = client.post("/press", json={"kind": "recall", "transcript": "the battery"}).json()

    assert body["card"] is not None and body["layout"] is None
    assert body["trace"]["render"] == "fixed"
    assert ("T2", "CardLayout") not in llm.calls


def test_a_json_press_returns_the_layout_beside_the_card(monkeypatch) -> None:
    client, llm = build(results=[make_claim(text="kinetic")], monkeypatch=monkeypatch)
    body = client.post("/press", json={"kind": "recall", "transcript": "the battery", "render": "json"}).json()

    assert body["card"]["text"]
    assert body["layout"]["title"] == "Battery: kinetic, decided"
    assert body["layout"]["blocks"][0]["type"] == "bullets"
    assert body["trace"]["render"] == "json" and "layout_ms" in body["trace"]
    assert llm.calls.count(("T2", "CardLayout")) == 1


def test_a_json_press_whose_layout_fails_still_returns_the_card(monkeypatch) -> None:
    client, _ = build(results=[make_claim(text="kinetic")], with_layout=False, monkeypatch=monkeypatch)
    body = client.post("/press", json={"kind": "recall", "transcript": "the battery", "render": "json"}).json()

    assert body["card"] is not None and body["layout"] is None
    assert "failed" in body["trace"]["layout_reason"]


def test_press_again_lays_out_the_next_card_and_the_queue_carries_it(monkeypatch) -> None:
    client, llm = build(results=[make_claim(text="one"), make_claim(text="two")], monkeypatch=monkeypatch)
    body = {"kind": "recall", "transcript": "the battery", "render": "json"}
    first = client.post("/press", json=body).json()
    second = client.post("/press", json=body).json()

    assert first["layout"] and second["layout"]
    assert llm.calls.count(("T2", "CardLayout")) == 2
    q = client.get("/queue").json()
    assert q["recall"]["layout"]["title"] == "Battery: kinetic, decided"
    assert q["render"] == "fixed"


def test_the_deployment_default_can_be_json(monkeypatch) -> None:
    client, llm = build(results=[make_claim(text="kinetic")], env_render="json", monkeypatch=monkeypatch)
    body = client.post("/press", json={"kind": "recall", "transcript": "the battery"}).json()
    assert body["layout"] is not None and body["trace"]["render"] == "json"
    assert client.get("/queue").json()["render"] == "json"


def test_a_json_action_press_draws_the_draft_from_its_fields() -> None:
    """2026-09-28 dry run: a draft's layout was a dump of its fields and cost
    a model call the banner never used."""
    from test_app import build_action, HAPPY_ACTION, TALK
    answers = dict(HAPPY_ACTION); answers[CardLayout] = A_LAYOUT
    client, _ = build_action(results=[make_claim(), make_claim()], answers=answers)
    body = client.post("/press", json={"kind": "action", "request": "email sarah", "transcript": TALK, "render": "json"}).json()
    assert body["card"]["kind"] == "action_proposal"
    assert body["layout"] is None and body["trace"]["layout_reason"] == "a draft shows its own fields"


# --- the title is the subject, never the kind (2026-09-27) --------------------

from assistant.pipeline.card_layout import title_is_wrong, _card_words  # noqa: E402


def test_a_title_that_names_the_kind_or_nothing_on_the_card_is_wrong() -> None:
    words = _card_words(a_card("There are 32 Action Units in total and five intensity levels"))
    assert title_is_wrong("Recall details", words) == "it names the kind of card, not its subject"
    assert title_is_wrong("Recall", words) and title_is_wrong("Answer", words) and title_is_wrong("Details", words)
    assert title_is_wrong("The weather in Milan", words) == "it shares no word with the card"
    assert title_is_wrong("", words) == "empty"
    assert title_is_wrong("Action Units and intensity levels", words) is None
    assert title_is_wrong("Battery: kinetic, decided", _card_words(a_card())) is None


def test_a_refused_title_is_asked_again_then_dropped() -> None:
    class Sampled:
        def __init__(self, replies):
            self.replies = list(replies); self.users = []
            self.t2 = FakeLLM().t2
        def structured(self, tier, system, user, schema, cache_if=None):
            self.users.append(user); return self.replies.pop(0)

    card = a_card("There are 32 Action Units in total and five intensity levels")
    bad = CardLayout(title="Recall details", blocks=[LayoutBlock(type="text", content=[card.text])])
    good = CardLayout(title="Action Units and intensity levels", blocks=[LayoutBlock(type="text", content=[card.text])])
    llm = Sampled([bad, good])
    made = LayoutComposer(llm)(card, transcript="how many action units")
    assert made.layout.title == "Action Units and intensity levels"
    assert len(llm.users) == 2 and "previous title was refused" in llm.users[1]
    assert "kind:" not in llm.users[0], "the model is not told what kind of card it is"

    llm = Sampled([bad, bad])
    made = LayoutComposer(llm)(a_card("There are 32 Action Units in total and five intensity levels"), transcript="")
    assert made.layout is not None and made.layout.title == "", "no title beats a wrong one"


def test_a_kind_word_in_front_of_a_real_subject_is_still_refused() -> None:
    words = _card_words(a_card("The sources describe system changes, tests and hotkeys"))
    assert title_is_wrong("card: concise summary of yesterday's actions", words) == "it names the kind of card, not its subject"
    assert title_is_wrong("Recall: system changes", words) is not None


def test_a_sentence_or_the_texts_opening_is_not_a_title() -> None:
    body = "The quotes indicate the speaker is describing adding one more ballot and writing 32 inside the content"
    words = _card_words(a_card(body))
    assert title_is_wrong("The quotes indicate the speaker is describing adding one more ballot and writing", words, body).startswith("too long")
    assert title_is_wrong("The quotes indicate the speaker", words, body) == "it repeats the opening of the text"
    assert title_is_wrong("Ballot count and content", words, body) is None


def test_input_labels_pasted_into_blocks_are_dropped() -> None:
    from assistant.pipeline.card_layout import _without_echo
    bad = CardLayout(title="Action Units", blocks=[LayoutBlock(type="bullets", content=[
        "48 Action Units", "last thing said: you: how many action units are there", "you: remove 32 and write 48"])])
    assert _without_echo(bad).blocks[0].content == ["48 Action Units"]
    only_echo = CardLayout(title="x y", blocks=[LayoutBlock(type="text", content=["card text: nothing"])])
    assert _without_echo(only_echo) is None


def test_a_title_that_is_the_whole_short_answer_is_refused() -> None:
    body = "Five intensity levels."
    assert title_is_wrong("Five intensity levels.", _card_words(a_card(body)), body) == "it repeats the opening of the text"
    assert title_is_wrong("FACS intensity levels", _card_words(a_card(body)), body) is None


def test_a_one_word_title_or_an_invented_number_is_refused() -> None:
    body = "32"
    assert title_is_wrong("33", set(), body) == "too short: a title is two to six words"
    assert title_is_wrong("33 Action Units", {"action", "unit"}, "32 Action Units") == "it holds a number the card does not"
    assert title_is_wrong("32 Action Units", {"action", "unit"}, "There are 32 Action Units in total") is None
