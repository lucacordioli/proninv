"""The shared contract every head must satisfy, unmodified.

Same idea as services/memory/tests/test_store_contract.py: one set of
assertions, parametrized over every implementation, so no implementation
can quietly diverge. There the implementations are MemoryStore backends;
here they are the recall path and the action path.

This suite is the evidence for the design claim -- that recall and action
are one pipeline with different stages plugged in. The heads are defined
in conftest.py, so adding one never touches this file: nothing below was
edited when the action head landed. A head that needs its own assertions
to pass is a head that has left the shared spine, and that is a finding,
not a test to loosen.

Where the heads genuinely differ, that difference stays OUT of this
file rather than being forced into a shared shape. The clearest example:
when an LLM stage times out, recall fails **open** (show the card -- a
bad card costs one dismissal) and action fails **closed** (propose
nothing -- section 9 forbids a proposal memory did not inform). Both are
correct, and no single assertion covers them, so each is tested in its
own head's file. A contract that papered over that would be measuring
nothing.
"""

from __future__ import annotations

from datetime import datetime, timezone

from conftest import FakeMemory, make_claim


def test_an_empty_situation_produces_nothing(head, situation) -> None:
    """Neither path has anything to ground itself in without a moment.
    For action specifically, section 9's whole distinction -- an action
    "the user could not have produced correctly from a blank reminder" --
    is meaningless with no conversation to be correct about.
    """
    empty = situation.model_copy(update={"recent_transcript": "   "})

    result = _run(head, empty, [])

    assert result.surfaceable is None
    assert result.trace.stopped_at == "trigger"


def test_an_empty_memory_keeps_no_candidate_and_still_records_the_query(head, situation) -> None:
    """What both heads still share when memory returns nothing. What they
    do next stopped being shared on 2026-09-23: recall stops -- a card
    with no claim is nothing -- while a user-initiated action drafts from
    the request and the conversation. Per this module's rule that
    difference lives in each head's own file, not here.
    """
    result = _run(head, situation, [])

    assert result.trace.candidates_returned == 0
    assert result.trace.candidates_after_gate == 0
    assert result.trace.query_text, "the query is recorded even when nothing comes back"


def test_a_gate_that_suppresses_everything_keeps_no_candidate(head, situation) -> None:
    """Same divergence: both heads run the gate and record its verdict,
    but only recall (and a proactive action) treats an empty gate as the
    end of the run. See each head's file for what follows.
    """
    stages = head.stages(head.happy_llm())
    stages["gate"] = lambda intent, ranked: []

    from assistant.pipeline import run

    result = run(situation, memory=FakeMemory([make_claim()]), **stages)

    assert result.trace.candidates_returned == 1
    assert result.trace.candidates_after_gate == 0
    assert result.trace.timings_ms["gate"] >= 0, "the gate ran and was timed either way"


def test_a_surviving_candidate_becomes_a_surfaceable(head, situation) -> None:
    result = _run(head, situation, [make_claim()])

    assert result.surfaceable is not None
    assert result.trace.stopped_at is None
    assert result.intent is not None
    assert result.surfaceable.intent_id == result.intent.id


def test_every_surfaceable_names_the_claims_it_came_from(head, situation) -> None:
    """Section 9 requires a proposal to show the units it was drawn from,
    and a card costs nothing to hold the same provenance. Without it
    nothing downstream can mark a claim as surfaced, or explain itself.
    """
    result = _run(head, situation, [make_claim()])

    assert result.surfaceable is not None
    assert result.surfaceable.source_claim_ids


def test_every_surfaceable_expires(head, situation) -> None:
    """Section 7: a surface "expires on its own, so a card for a moment
    that has passed is withdrawn rather than left on screen".
    """
    result = _run(head, situation, [make_claim()])

    assert result.surfaceable is not None
    assert result.surfaceable.expires_at > datetime.now(timezone.utc)


def test_the_head_never_searches_the_store_itself(head, situation) -> None:
    """Section 6: recall and action prepare queries, they do not search,
    and never see a vector. One query, sent to the Memory API.
    """
    memory = FakeMemory([make_claim()])
    _run(head, situation, memory=memory)

    assert len(memory.queries) == 1
    query = memory.queries[0]
    assert isinstance(query.text, str) and query.text.strip()
    assert "embedding" not in query.filters and "vector" not in query.filters


def test_a_stopped_run_always_says_where_and_why(head, situation) -> None:
    result = _run(head, situation.model_copy(update={"recent_transcript": ""}), [])

    assert result.trace.stopped_at is not None
    assert result.trace.reason, "a silent path must be distinguishable from a broken one"


def _run(head, situation, claims=None, memory=None, llm=None):
    from assistant.pipeline import run

    return run(
        situation,
        memory=memory if memory is not None else FakeMemory(claims or []),
        **head.stages(llm or head.happy_llm()),
    )


def test_trace_carries_a_timing_per_stage_and_a_total() -> None:
    """A slow recall must be explainable from its trace: every stage that ran
    has a wall-clock entry, and `total` covers them all."""
    from assistant.pipeline.orchestrator import run
    from assistant.models import Intent, MemoryQuery, RankedClaim, Situation
    from datetime import datetime, timezone
    situation = Situation(as_of=datetime.now(timezone.utc), recent_transcript="the deploy moves to friday")
    claim = {"id": "c1", "text": "the deploy is friday", "type": "decision"}
    result = run(
        situation,
        trigger=lambda s: Intent(kind="recall", situation=s),
        query_builder=lambda i: MemoryQuery(text="deploy"),
        memory=type("M", (), {"search": lambda self, q: [claim]})(),
        ranker=lambda i, claims, *_: [RankedClaim(claim=c, score=1.0, rank=n + 1) for n, c in enumerate(claims)],
        gate=lambda i, ranked: ranked,
        composer=lambda i, kept: None,
    )
    timings = result.trace.timings_ms
    assert set(timings) == {"trigger", "query", "memory", "rank", "gate", "compose", "total"}
    assert timings["total"] >= max(timings[k] for k in timings if k != "total")
    assert result.trace.stopped_at == "composer"
