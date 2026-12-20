"""Enforces the repo rule for this suite: no real network calls, ever.

`memory-api` now defaults to the real `LLMClaimExtractor` -- the live
path should do what the diagram says. That makes it possible for a test
that closes an episode to reach a paid API without anyone noticing, so
this fixture removes the possibility rather than relying on every test
remembering to inject a stub.

A test that legitimately exercises the extractor mocks
`litellm.completion` itself, exactly as services/memory's suite does.
"""

from __future__ import annotations

import litellm
import pytest


@pytest.fixture(autouse=True)
def no_real_llm_calls(monkeypatch):
    def _refuse(*args, **kwargs):
        raise AssertionError(
            "A test reached litellm.completion(). No test may make a real LLM "
            "call -- pass claim_extractor=StubClaimExtractor() to create_app(), "
            "or mock litellm.completion explicitly."
        )

    monkeypatch.setattr(litellm, "completion", _refuse)
