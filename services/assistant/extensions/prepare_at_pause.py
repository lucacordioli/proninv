"""The **Prepare at a pause** preparation policy (scenario Q1 of
`validation/SCENARIOS-v2.md`): one policy of the *Proactive loop* box
(assistant-architecture.svg; architecture.md section 8; architecture v2).

Unasked help is prepared only when nobody has spoken for a while: while words
keep arriving the loop reads nothing, and at the first pause one reading
covers everything said meanwhile (the loop's catch-up). The work moves to the
moments the person does not need the machine (Oh et al. 2026, "processing
timing"). What the person asks for is prepared at once: the core never asks a
preparation policy about it.

Setting, read in `register`:

- `ASSISTANT_PREPARE_AFTER_QUIET_SECONDS`: how long nobody must have spoken
  (default 20). A value that is not a number from 0 up raises, so the core
  leaves the policy out and says so.
"""

from __future__ import annotations

import os

from assistant.extension_api import PreparationContext, PreparationDecision


class PrepareAtPause:
    name = "prepare_at_pause"

    def __init__(self, quiet_seconds: float = 20.0) -> None:
        if not quiet_seconds >= 0:
            raise ValueError(f"the quiet time is a number of seconds from 0 up, not {quiet_seconds!r}")
        self.quiet_seconds = quiet_seconds

    def decide(self, ctx: PreparationContext) -> PreparationDecision:
        if ctx.last_heard is None:
            return PreparationDecision.passes()
        quiet = (ctx.now - ctx.last_heard).total_seconds()
        if quiet < self.quiet_seconds:
            return PreparationDecision.skip(f"someone spoke {quiet:.0f} s ago; preparing after {self.quiet_seconds:.0f} s of quiet")
        return PreparationDecision.passes()


def register(api) -> None:
    raw = os.environ.get("ASSISTANT_PREPARE_AFTER_QUIET_SECONDS", "").strip()
    api.register_preparation_policy(PrepareAtPause(float(raw) if raw else 20.0))
