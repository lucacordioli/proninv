"""The assistant's ledger: the same shape the memory writes, in the same
file, with the cached slice and the provider's own cost (2026-09-23)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from pydantic import BaseModel

from assistant.pipeline.llm_tiers import LLMTiers


class Draft(BaseModel):
    text: str


def reply(content='{"text": "ok"}', prompt=1800, cached=1024, completion=40):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        ),
    )


@pytest.fixture
def wired(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSISTANT_LLM_CACHE_DIR", str(tmp_path / "assistant"))
    monkeypatch.delenv("MEMORY_LLM_CACHE_DIR", raising=False)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setattr(litellm, "completion", lambda **kw: reply())
    return tmp_path


def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_a_call_and_then_a_cache_hit_are_two_rows_in_one_shared_file(wired) -> None:
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano")
    assert tiers.structured(tiers.t1, "system", "user", Draft).text == "ok"
    assert tiers.structured(tiers.t1, "system", "user", Draft).text == "ok"   # served from disk

    # beside the memory's cache dir, not inside the assistant's own
    ledger = wired / "ledger.jsonl"
    assert ledger.exists() and not (wired / "assistant" / "ledger.jsonl").exists()
    paid, hit = rows(ledger)
    assert paid["who"] == "assistant" and paid["what"] == "Draft"
    assert paid["prompt_tokens"] == 1800 and paid["cached_tokens"] == 1024 and "usd" in paid
    assert hit["cache"] == "disk" and hit["prompt_tokens"] == 0


def test_the_memory_s_cache_dir_decides_where_the_one_ledger_lives(wired, monkeypatch) -> None:
    """In the app the two cache dirs are siblings, so "next to mine" is
    not enough: the memory's own dir is where the single file belongs."""
    monkeypatch.setenv("MEMORY_LLM_CACHE_DIR", str(wired / "llm"))
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano")
    tiers.structured(tiers.t1, "system", "another user", Draft)
    assert rows(wired / "llm" / "ledger.jsonl")[0]["what"] == "Draft"


def test_no_cache_dir_means_no_ledger(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASSISTANT_LLM_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)
    monkeypatch.setattr(litellm, "completion", lambda **kw: reply())
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano")
    tiers.structured(tiers.t1, "system", "user", Draft)
    assert list(tmp_path.rglob("ledger.jsonl")) == []


def test_the_answer_step_leads_with_the_pages_so_a_prefix_can_be_cached() -> None:
    """The overview heads the pages and is identical press after press;
    a per-press transcript in front of it would defeat the cache."""
    from conftest import FakeLLM, make_claim, situation  # noqa: F401
    from datetime import datetime, timezone

    from assistant.models import Intent, RankedClaim, Situation
    from assistant.recall.form_selector import ComposedAnswer, FormSelector

    seen = {}

    class Spy(FakeLLM):
        def structured(self, tier, system, user, schema, cache_if=None):
            seen["user"] = user
            return super().structured(tier, system, user, schema)

    moment = Situation(as_of=datetime.now(timezone.utc), recent_transcript="what were the numbers again")
    llm = Spy({ComposedAnswer: ComposedAnswer(found=True, answer="39 bits per second.", source="bandwidth", form="value")})
    FormSelector(llm=llm, context=lambda: "MITA, taught by Mirna Sartori.")(
        Intent(kind="recall", situation=moment),
        [RankedClaim(claim={**make_claim(text="speech is about 39 bits per second"), "subject": "bandwidth"}, score=1.0, rank=1)],
    )
    assert seen["user"].startswith("Pages:")
    assert seen["user"].index("course overview") < seen["user"].index("Conversation:")


# -- what is worth remembering ----------------------------------------


def test_an_answer_the_model_could_not_find_is_not_cached(wired, monkeypatch) -> None:
    """The reasoning models are pinned to temperature 1, so "I found
    nothing" is one sample, not a fact about the input.

    2026-09-22: a press about the four kinds of error answered "not
    found" once and replayed it forever, while the answer was sitting in
    the first page the model had been given.
    """
    calls: list[int] = []

    def answer(**kw):
        calls.append(1)
        # Not found the first time, found the second.
        return reply('{"text": ""}' if len(calls) == 1 else '{"text": "the four error types"}')

    monkeypatch.setattr(litellm, "completion", answer)
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano")
    worth_keeping = lambda d: bool(d.text.strip())  # noqa: E731

    first = tiers.structured(tiers.t1, "system", "user", Draft, cache_if=worth_keeping)
    assert first.text == ""
    second = tiers.structured(tiers.t1, "system", "user", Draft, cache_if=worth_keeping)

    assert len(calls) == 2, "the empty answer must not have been served from disk"
    assert second.text == "the four error types"

    # And now that there is a real answer, it is kept.
    third = tiers.structured(tiers.t1, "system", "user", Draft, cache_if=worth_keeping)
    assert len(calls) == 2 and third.text == "the four error types"


def test_without_a_predicate_everything_is_still_cached(wired) -> None:
    tiers = LLMTiers(t1_model="azure/gpt-5-nano", t2_model="azure/gpt-5-nano")
    assert tiers.structured(tiers.t1, "system", "u2", Draft).text == "ok"
    ledger = wired / "ledger.jsonl"   # beside the cache dir, not inside it
    before = len(rows(ledger))
    tiers.structured(tiers.t1, "system", "u2", Draft)
    after = rows(ledger)
    assert len(after) == before + 1 and after[-1]["cache"] == "disk"
