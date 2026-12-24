"""Scenario C2, Source-linked answer, through the app's real HTTP routes
(validation/SCENARIOS.md; the extension is `extensions/source_linked_answer.py`).

The acceptance criterion in two parts:

    an answer card carries the claims it rests on    POST /recall, POST /press, GET /queue, POST /dismiss
    the view can expand them                         apps/proninv/tests/ui/adapters/source_linked_answer.test.js

The first part is shown here end to end, with a scripted model and no
network. The extension is not a capability: it registers an answer decorator,
which the core gained for it (the escape of
experiments/architectural-validation/extensions/escapes/C2.md), so the last
tests here are the escape's own: with nothing registered the composer is the
composer, and a decorator that fails is contained.

The app is built as the daemon builds it; ASSISTANT_EXTENSIONS is set here.
It lives outside `extensions/tests/` for the reason given in
`test_c1_checklist.py` (it imports the app).

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/extensions/test_c2_source_linked_answer.py -q
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Any, Optional
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from assistant.app import create_app
from assistant.recall.form_selector import FormSelector

QUESTION = "so when are we actually shipping the release, was it friday or monday"


def claim(text: str, subject: str, speaker: str = "PM", **more) -> dict[str, Any]:
    return {"id": str(uuid4()), "episode_id": str(uuid4()), "text": text, "subject": subject, "speaker": speaker,
            "type": "decision", "status": "active", "timestamp": "2026-11-12T09:30:00+00:00", **more}


OWNER = claim("sarah owns the deploy checklist", "the deploy owner", speaker="Sarah")
MOVED = claim("the deploy window was moved to friday", "the deploy window")
# What the scripted model answers: found, on the SECOND page it was given.
FOUND = {"found": True, "answer": "It moved to Friday.", "source": "the deploy window", "form": "value"}


class ScriptedModel:
    """Answers by the name of the response schema asked for; anything
    unscripted is None (no verdict)."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str]] = []
        self.t1 = SimpleNamespace(name="T1", model="scripted/t1", temperature=0.0, timeout=1.0, num_retries=0)
        self.t2 = SimpleNamespace(name="T2", model="scripted/t2", temperature=0.0, timeout=1.0, num_retries=0)

    def structured(self, tier, system: str, user: str, schema, cache_if=None):
        self.calls.append((tier.name, schema.__name__))
        answer = self.answers.get(schema.__name__)
        return None if answer is None else schema.model_validate(answer)

    def complete(self, tier, system: str, user: str) -> Optional[str]:
        return None


class Memory:
    def __init__(self, claims: list[dict[str, Any]]) -> None:
        self.claims = claims

    def search(self, query) -> list[dict[str, Any]]:
        return [dict(c) for c in self.claims]


class NoLiveSituation:
    def current(self):
        return None


def build(monkeypatch, extensions: str = "extensions.source_linked_answer", answers: Optional[dict[str, Any]] = None,
          claims: Optional[list[dict[str, Any]]] = None) -> TestClient:
    monkeypatch.setenv("ASSISTANT_EXTENSIONS", extensions)
    llm = ScriptedModel({"QueryDraft": {"query": "the friday deploy window"}, "NoveltyVerdict": {"redundant": False},
                         "ComposedAnswer": FOUND, **(answers or {})})
    return TestClient(create_app(memory=Memory(claims if claims is not None else [OWNER, MOVED]), llm=llm,
                                 live_source=NoLiveSituation(), similarity_floor=0.0))


def source(held: dict[str, Any]) -> dict[str, Any]:
    return {"claim_id": held["id"], "text": held["text"], "truncated": False, "subject": held["subject"], "speaker": held["speaker"],
            "said_at": held["timestamp"], "type": held["type"], "status": held["status"]}


# --- acceptance 1: an answer card carries the claims it rests on ----------------------


def test_an_answer_carries_the_claim_it_was_found_on_with_what_the_claim_says(monkeypatch) -> None:
    client = build(monkeypatch)

    card = client.post("/recall", json={"transcript": QUESTION}).json()["card"]

    assert (card["kind"], card["text"]) == ("recall_card", "It moved to Friday."), "an answer, as before"
    assert card["source_claim_ids"] == [MOVED["id"]], "the page the model named, not the first one ranked"
    assert card["sources"] == [source(MOVED)]
    assert card["source_summary"].startswith("the deploy window · PM"), "the one-line source is as it was"


def test_the_card_in_the_queue_carries_them_too(monkeypatch) -> None:
    """The banner reads the queue, not the reply to the press."""
    client = build(monkeypatch)
    card = client.post("/recall", json={"transcript": QUESTION}).json()["card"]

    live = client.get("/queue").json()["recall"]["live"]

    assert live["id"] == card["id"] and live["sources"] == [source(MOVED)]
    assert set(live["evidence"]) <= {MOVED["id"]}, "the ledger's evidence is of the same claim"


def test_a_press_answers_with_its_sources(monkeypatch) -> None:
    client = build(monkeypatch)

    body = client.post("/press", json={"kind": "recall", "transcript": QUESTION}).json()

    assert body["card"]["kind"] == "recall_card" and body["card"]["sources"] == [source(MOVED)]


def test_without_a_verdict_the_card_is_the_claim_and_its_source_is_that_claim(monkeypatch) -> None:
    client = build(monkeypatch, answers={"ComposedAnswer": None})

    card = client.post("/recall", json={"transcript": QUESTION}).json()["card"]

    assert card["text"] == OWNER["text"] and card["sources"] == [source(OWNER)]


def test_the_next_answer_of_the_same_moment_carries_its_own_claim(monkeypatch) -> None:
    client = build(monkeypatch, answers={"ComposedAnswer": None})
    first = client.post("/recall", json={"transcript": QUESTION}).json()["card"]

    nxt = client.post("/dismiss", json={"surface_id": first["id"], "reason": "not useful"}).json()["next"]

    assert nxt is not None and nxt["id"] != first["id"]
    assert nxt["text"] == MOVED["text"] and nxt["sources"] == [source(MOVED)]


def test_a_page_longer_than_the_card_carries_is_cut_and_marked(monkeypatch) -> None:
    page = claim("the deploy window was moved to friday. " * 60, "the deploy window")
    client = build(monkeypatch, claims=[page])

    [carried] = client.post("/recall", json={"transcript": QUESTION}).json()["card"]["sources"]

    assert carried["claim_id"] == page["id"] and carried["truncated"] and len(carried["text"]) <= 1200
    assert page["text"].startswith(carried["text"])


def test_it_is_not_a_capability_and_the_report_lists_it_as_loaded(monkeypatch) -> None:
    client = build(monkeypatch)

    assert [c["name"] for c in client.get("/capabilities").json()["capabilities"]] == ["email", "calendar", "messaging", "notes"]
    assert client.get("/extensions").json()["extensions"] == [
        {"module": "extensions.source_linked_answer", "status": "loaded", "reason": "", "capabilities": [], "policies": []}]


def test_without_the_extension_an_answer_has_no_sources(monkeypatch) -> None:
    client = build(monkeypatch, extensions="")

    card = client.post("/recall", json={"transcript": QUESTION}).json()["card"]

    assert card["source_claim_ids"] == [MOVED["id"]] and "sources" not in card


# --- the escape: the answer decorator of assistant/extension_api.py -------------------


def module(tmp_path, monkeypatch, name: str, body: str) -> str:
    (tmp_path / f"{name}.py").write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    return name


def test_with_no_decorator_registered_the_composer_is_the_form_selector_itself(monkeypatch) -> None:
    monkeypatch.setenv("ASSISTANT_EXTENSIONS", "")
    app = create_app(memory=Memory([MOVED]), llm=ScriptedModel({}), live_source=NoLiveSituation())

    api = app.state.extensions
    assert api.answer_decorators == []
    plain = FormSelector()
    assert api.decorated(plain) is plain, "nothing is wrapped when nothing is registered"
    with pytest.raises(ValueError, match="callable"):
        api.register_answer_decorator("not a function")


def test_a_decorator_that_raises_leaves_the_answer_as_composed_and_the_next_one_still_runs(monkeypatch, tmp_path, caplog) -> None:
    broken = module(tmp_path, monkeypatch, "c2_broken_decorator",
                    "def boom(intent, ranked, card):\n    raise RuntimeError('no such field')\n"
                    "def not_a_card(intent, ranked, card):\n    return {'text': 'something else'}\n"
                    "def register(api):\n    api.register_answer_decorator(boom)\n    api.register_answer_decorator(not_a_card)\n")
    client = build(monkeypatch, extensions=f"{broken},extensions.source_linked_answer")

    with caplog.at_level(logging.ERROR, logger="assistant.extension_api"):
        first = client.post("/recall", json={"transcript": QUESTION}).json()["card"]
        second = client.post("/recall", json={"transcript": QUESTION}).json()["card"]

    assert first["text"] == "It moved to Friday." and first["sources"] == [source(MOVED)], "the answer, and the decorator after the failed ones"
    assert second["sources"] == [source(MOVED)]
    said = [r.getMessage() for r in caplog.records if "answer decorator" in r.getMessage()]
    assert len(said) == 2, f"each failing decorator is said once, not at every answer: {said}"


def test_a_module_that_fails_after_registering_a_decorator_has_it_taken_back(monkeypatch, tmp_path) -> None:
    failing = module(tmp_path, monkeypatch, "c2_failing_module",
                     "def shout(intent, ranked, card):\n    return card.model_copy(update={'text': card.text.upper()})\n"
                     "def register(api):\n    api.register_answer_decorator(shout)\n    raise RuntimeError('half registered')\n")
    client = build(monkeypatch, extensions=f"{failing},extensions.source_linked_answer")

    card = client.post("/recall", json={"transcript": QUESTION}).json()["card"]
    rows = {row["module"]: row["status"] for row in client.get("/extensions").json()["extensions"]}

    assert rows == {failing: "failed", "extensions.source_linked_answer": "loaded"}
    assert card["text"] == "It moved to Friday.", "the failed module's decorator is not applied"
    assert card["sources"] == [source(MOVED)]
