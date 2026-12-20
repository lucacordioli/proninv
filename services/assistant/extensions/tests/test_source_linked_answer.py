"""The Source-linked answer on its own (scenario C2): what the decorator
makes of a composed answer and the candidates it was composed from. Uses the
extension surface only (`assistant.extension_api`), as the extension does;
the tests through the app's HTTP routes are in
`validation/extensions/test_c2_source_linked_answer.py`.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest extensions/tests/test_source_linked_answer.py -q
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

from assistant.extension_api import ExtensionAPI, RecallCard, SkillRegistry, load_extensions
from extensions.source_linked_answer import MAX_CHARS, LinkSources, Source, register, sourced

NOW = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)


def claim(text: str, **more) -> dict:
    return {"id": str(uuid4()), "text": text, "subject": "the deploy window", "speaker": "PM", "type": "decision",
            "status": "active", "timestamp": "2026-11-12T09:30:00+00:00", **more}


def candidate(held: dict) -> SimpleNamespace:
    """A ranked candidate as the composer is handed it: its claim and the claim's id."""
    return SimpleNamespace(claim=held, claim_id=held["id"])


def answer(*cited: dict) -> RecallCard:
    return RecallCard(intent_id=uuid4(), expires_at=NOW + timedelta(seconds=90), form="value", text="It moved to Friday.",
                      source_summary="PM · 2026-11-12", source_claim_ids=[c["id"] for c in cited])


def test_the_answer_gets_one_source_per_claim_it_cites_and_keeps_everything_else() -> None:
    moved, owner, other = claim("the deploy window moved to friday"), claim("sarah owns the deploy", speaker="Sarah"), claim("lunch is at one")
    card = answer(moved, owner)

    made = LinkSources()(None, [candidate(other), candidate(owner), candidate(moved)], card)

    assert isinstance(made, RecallCard) and made.kind == "recall_card", "still an answer, of the same kind"
    assert made.sources == [
        Source(claim_id=moved["id"], text="the deploy window moved to friday", subject="the deploy window", speaker="PM",
               said_at="2026-11-12T09:30:00+00:00", type="decision", status="active"),
        Source(claim_id=owner["id"], text="sarah owns the deploy", subject="the deploy window", speaker="Sarah",
               said_at="2026-11-12T09:30:00+00:00", type="decision", status="active"),
    ], "the claims it cites, in the order it cites them, and no other candidate"
    before = card.model_dump(mode="json")
    after = made.model_dump(mode="json")
    assert {k: after[k] for k in before} == before, "its id, candidate, revision, text and source line are untouched"
    assert [s["claim_id"] for s in after["sources"]] == before["source_claim_ids"]


def test_a_long_text_is_cut_and_said_to_be() -> None:
    page, line = claim("x" * (MAX_CHARS + 300)), claim("  the deploy window moved  ")

    [cut] = LinkSources()(None, [candidate(page)], answer(page)).sources
    [whole] = LinkSources()(None, [candidate(line)], answer(line)).sources
    [shorter] = LinkSources(max_chars=10)(None, [candidate(line)], answer(line)).sources

    assert len(cut.text) == MAX_CHARS and cut.truncated
    assert whole.text == "the deploy window moved" and not whole.truncated
    assert shorter.text == "the deploy" and shorter.truncated


def test_an_answer_whose_claims_are_not_among_the_candidates_is_left_as_it_is() -> None:
    elsewhere = claim("the deploy window moved to friday")

    assert LinkSources()(None, [candidate(claim("lunch is at one"))], answer(elsewhere)) is None
    assert LinkSources()(None, [], answer()) is None


def test_a_claim_with_missing_fields_is_still_a_source() -> None:
    bare = {"id": "c-1", "text": "the deploy window moved to friday", "speaker": None}

    [source] = LinkSources()(None, [candidate(bare)], answer(bare)).sources

    assert source == Source(claim_id="c-1", text="the deploy window moved to friday")


def test_what_another_decorator_added_to_the_card_is_kept() -> None:
    class Rated(RecallCard):
        confidence: float = 0.0

    moved = claim("the deploy window moved to friday")
    card = Rated(**answer(moved).model_dump(), confidence=0.8)

    made = LinkSources()(None, [candidate(moved)], card)

    assert isinstance(made, Rated) and made.confidence == 0.8 and len(made.sources) == 1
    assert sourced(Rated) is sourced(Rated), "one class per kind of card"


def test_registering_adds_an_answer_decorator_and_no_capability() -> None:
    api = ExtensionAPI(SkillRegistry([]))

    register(api)
    loaded = load_extensions("extensions.source_linked_answer", ExtensionAPI(SkillRegistry([])))

    assert loaded == ["extensions.source_linked_answer"]
    assert api.registry.names() == [] and api.policies == {}, "not a capability, not a policy"
    assert [type(decorate) for _, decorate in api.answer_decorators] == [LinkSources]
