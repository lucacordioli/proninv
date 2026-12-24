"""The single run() both heads call.

This is the shared spine. Recall and action are the same seven steps with
different implementations plugged in; nothing in this module knows or
asks which head it is running.

    trigger -> (None? stop)
      -> query builder
      -> Memory API search
      -> candidate ranking
      -> gate            -> (empty? stop)
      -> composer        -> (None? stop)
      -> Surfaceable

Three of those steps can decide to produce nothing, and that is the
normal outcome, not an error path: architecture.md section 8 ("silence is
the correct output most of the time") and the action diagram's explicit
"no action -> stop".

The exception, since 2026-09-23: a *user-initiated* run whose composer
can work without memory goes on to compose even with nothing retrieved
and nothing kept. Silence is the right answer to a moment nobody asked
about; it is the wrong answer to a button the user just pressed.

`RunTrace` records which step stopped and why. Without it a path that
surfaces nothing is indistinguishable from a broken one -- the same
argument section 9 makes for recording every proposal's outcome.
"""

from __future__ import annotations

import contextvars
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from pydantic import BaseModel

from ..models import Intent, RankedClaim, Situation, Surfaceable
from .stages import Composer, Gate, MemorySearch, QueryBuilder, Ranker, Trigger

logger = logging.getLogger(__name__)

StoppedAt = Optional[str]


class RunTrace(BaseModel):
    """Why this run produced what it produced. Attached to every result,
    surfaced by the console, and the reason a silent path is debuggable.
    """

    stopped_at: StoppedAt = None
    reason: str = ""
    query_text: str = ""
    candidates_returned: int = 0
    candidates_after_gate: int = 0
    # Wall-clock per stage, milliseconds. Every stage but `rank` and
    # `compose` may spend model calls (the query builder's T1, the wiki's
    # index read inside memory-api, the novelty gate's T2 per candidate),
    # so a slow recall is explained here rather than guessed at.
    timings_ms: dict[str, float] = {}
    # What the gate did to each candidate, in rank order ("kept",
    # "suppressed: already said", ...). Empty when the run stopped earlier.
    gate_decisions: list[str] = []
    # The hybrid memory's account of the search: horizon, keywords, how
    # many candidates each store gave and how long it took (hybrid_memory.py).
    memory_sources: dict[str, Any] = {}


class RunResult(BaseModel):
    surfaceable: Optional[Surfaceable] = None
    intent: Optional[Intent] = None
    ranked: list[RankedClaim] = []
    trace: RunTrace = RunTrace()


# Overlaps the gate with the composer (see run).
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="compose")


def run(
    situation: Situation,
    *,
    trigger: Trigger,
    query_builder: QueryBuilder,
    memory: MemorySearch,
    ranker: Ranker,
    gate: Gate,
    composer: Composer,
) -> RunResult:
    timings: dict[str, float] = {}
    started = time.perf_counter()

    def timed(stage: str, fn):
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            timings[stage] = round((time.perf_counter() - t0) * 1000, 1)

    def finish(trace: RunTrace) -> RunTrace:
        timings["total"] = round((time.perf_counter() - started) * 1000, 1)
        trace.timings_ms = dict(timings)
        logger.info("run: %s -- " + ", ".join(f"{k}={v:.0f}ms" for k, v in timings.items()),
                    f"stopped at {trace.stopped_at}" if trace.stopped_at else "surfaced")
        return trace

    intent = timed("trigger", lambda: trigger(situation))
    if intent is None:
        return RunResult(trace=finish(RunTrace(stopped_at="trigger", reason="no intent in this moment")))

    query = timed("query", lambda: query_builder(intent))
    logger.info("run: intent=%s kind=%s query=%r", intent.id, intent.kind, query.text)

    claims = timed("memory", lambda: memory.search(query))
    ranked = timed("rank", lambda: ranker(intent, claims, query))
    trace = RunTrace(query_text=query.text, candidates_returned=len(ranked))
    trace.memory_sources = dict(getattr(memory, "last_stats", {}) or {})

    # 2026-09-23: what the user asked for is answered even when memory
    # contributes nothing -- the course tour produced no draft at all for
    # "ask Mirna for the paper she cited", and silence is the one answer a
    # pressed button must not give. Still head-agnostic: the spine asks the
    # composer whether it can compose without memory, not which head it is.
    # A draft can be; a recall card with no claim is nothing.
    compose_anyway = intent.user_initiated and bool(getattr(composer, "composes_without_memory", False))

    if not ranked and not compose_anyway:
        trace.stopped_at = "ranking"
        trace.reason = "memory returned nothing above the floor"
        return RunResult(intent=intent, trace=finish(trace))

    # The gate still runs and its judgement is still recorded, even when it
    # no longer decides the run: "memory added nothing" is what the card
    # shows instead of what it suppresses.
    # The gate and the composer overlap when the gate says it may
    # (2026-09-29, latency): the composer starts on everything ranked while
    # the gate judges it, and its card is used only when the gate kept every
    # candidate -- in 48 presses of logs it never suppressed one. Otherwise
    # the card is composed again from what was kept, exactly as before, so
    # the answer is the same and only the wait changes. A gate whose verdict
    # the composer reads (the blank-reminder gate's uplift) never overlaps.
    speculative = None
    if getattr(gate, "parallel_with_compose", False) and ranked:
        # With this press's context: the user's rules ride on a ContextVar,
        # which a worker thread does not inherit.
        speculative = _POOL.submit(contextvars.copy_context().run, composer, intent, list(ranked))
    kept = timed("gate", lambda: gate(intent, ranked))
    trace.candidates_after_gate = len(kept)
    trace.gate_decisions = list(getattr(gate, "decisions", []))
    if not kept and not compose_anyway:
        trace.stopped_at = "gate"
        trace.reason = "every candidate was suppressed"
        return RunResult(intent=intent, ranked=ranked, trace=finish(trace))

    def compose():
        if speculative is not None:
            made = speculative.result()
            if [c.claim_id for c in kept] == [c.claim_id for c in ranked]:
                return made
            logger.info("run: the gate suppressed a candidate -- composing again from what it kept")
        return composer(intent, kept)

    surfaceable = timed("compose", compose)
    if surfaceable is None:
        trace.stopped_at = "composer"
        trace.reason = "nothing composable from the kept candidates"
        return RunResult(intent=intent, ranked=kept, trace=finish(trace))

    return RunResult(surfaceable=surfaceable, intent=intent, ranked=kept, trace=finish(trace))
