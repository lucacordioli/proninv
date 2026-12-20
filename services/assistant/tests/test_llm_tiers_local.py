"""A local model answers through ollama's own API with the schema as
`format` (2026-09-27). Through litellm the ollama_chat route has no schema
support, the schema was pasted into the prompt, and gemma3:4b echoed the
schema itself ("properties", "description") instead of an instance -- so no
local model could fill a slot or judge an uplift (seen in the bundle smoke).
"""
from __future__ import annotations

import io
import json

import litellm
import pytest
from pydantic import BaseModel

from assistant.pipeline.llm_tiers import LLMTiers


class Verdict(BaseModel):
    uplift: bool
    what: str = ""


class _Resp(io.StringIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def no_cache(monkeypatch):
    monkeypatch.delenv("ASSISTANT_LLM_CACHE_DIR", raising=False)
    monkeypatch.delenv("MEMORY_LLM_CACHE_DIR", raising=False)


def test_a_local_model_is_asked_through_ollama_with_the_schema_as_format(monkeypatch, no_cache) -> None:
    sent: list[dict] = []

    def fake_urlopen(req, timeout=None):
        sent.append(json.loads(req.data))
        assert req.full_url.endswith("/api/chat")
        return _Resp(json.dumps({"message": {"content": '{"uplift": true, "what": "the deadline"}'}, "prompt_eval_count": 120, "eval_count": 9}))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(litellm, "completion", lambda **k: (_ for _ in ()).throw(AssertionError("litellm must not be used for a local model")))
    monkeypatch.setenv("MEMORY_OLLAMA_NUM_CTX", "8192")

    tiers = LLMTiers(t1_model="ollama_chat/gemma3:4b", t2_model="ollama_chat/gemma3:4b", temperature=0.0, timeout=5.0)
    out = tiers.structured(tiers.t2, "judge", "is the deadline in these notes?", Verdict)

    assert out == Verdict(uplift=True, what="the deadline")
    body = sent[0]
    assert body["model"] == "gemma3:4b" and body["think"] is False and body["stream"] is False
    assert body["format"]["required"] == ["uplift", "what"], "every field required, so a minimal object cannot validate as an answer"
    assert body["options"]["num_ctx"] == 8192 and body["options"]["temperature"] == 0.0
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "Respond with JSON matching" not in body["messages"][1]["content"], "no pasted schema: the format constrains the decode"


def test_a_local_model_that_fails_hands_over_to_the_next_in_the_chain(monkeypatch, no_cache) -> None:
    calls: list[str] = []

    def fake_urlopen(req, timeout=None):
        raise ConnectionRefusedError("ollama down")

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        from types import SimpleNamespace as NS
        return NS(choices=[NS(message=NS(content='{"uplift": false, "what": ""}'))], usage=None, model=kwargs["model"])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "supports_response_schema", lambda model: False)

    tiers = LLMTiers(t1_model="ollama_chat/gemma3:4b,azure/gpt-5-nano", t2_model="ollama_chat/gemma3:4b,azure/gpt-5-nano", temperature=0.0, timeout=5.0)
    out = tiers.structured(tiers.t1, "judge", "q", Verdict)
    assert out == Verdict(uplift=False, what="")
    assert calls == ["azure/gpt-5-nano"], "the cloud model behind it answered"


def test_a_cut_prompt_or_a_capped_reply_is_said_out_loud(caplog) -> None:
    """The reply is checked against what was asked (AGENTS.md)."""
    import logging
    from assistant.pipeline.llm_tiers import _check_reply
    with caplog.at_level(logging.WARNING, logger="assistant.pipeline.llm_tiers"):
        _check_reply("ollama_chat/gemma3:4b", prompt_chars=40000, prompt_tokens=3000, finish_reason="stop")   # ~7.5k tokens sent, 3k read
        _check_reply("azure/gpt-5-nano", prompt_chars=2000, prompt_tokens=400, finish_reason="length")
        _check_reply("azure/gpt-5-nano", prompt_chars=2000, prompt_tokens=400, finish_reason="stop")          # fine
    msgs = [r.message for r in caplog.records]
    assert any("part of it was cut" in m for m in msgs) and any("hit the token cap" in m for m in msgs)
    assert len(msgs) == 2
