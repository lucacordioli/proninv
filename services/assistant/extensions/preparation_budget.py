"""The **Preparation budget** preparation policy (scenario Q2 of
`validation/SCENARIOS-v2.md`, held-out): one policy of the *Proactive loop*
box (assistant-architecture.svg; architecture.md section 8; architecture v2).

At most N unasked readings in any hour: once the loop has read N times in the
last sixty minutes, it reads nothing more until the oldest of those readings
is an hour old. What is said meanwhile is read then (the loop's catch-up), and
what the person asks for is answered at once: the core never asks a
preparation policy about it. Compute is spent where it was allotted
(Oh et al. 2026, "temporal allocation").

Setting, read in `register`:

- `ASSISTANT_PREPARATIONS_PER_HOUR`: N (default 6). Not a whole number from
  1 up: raises, so the core leaves the policy out and says so.
"""

from __future__ import annotations

import os
from datetime import timedelta

from assistant.extension_api import PreparationContext, PreparationDecision

HOUR = timedelta(hours=1)


class PreparationBudget:
    name = "preparation_budget"

    def __init__(self, per_hour: int = 6) -> None:
        if not isinstance(per_hour, int) or isinstance(per_hour, bool) or per_hour < 1:
            raise ValueError(f"the budget is a whole number of readings per hour from 1 up, not {per_hour!r}")
        self.per_hour = per_hour

    def decide(self, ctx: PreparationContext) -> PreparationDecision:
        recent = sorted(at for at in ctx.readings if ctx.now - at < HOUR)
        if len(recent) >= self.per_hour:
            free_at = recent[-self.per_hour] + HOUR
            return PreparationDecision.skip(f"{len(recent)} readings in the last hour; the next one from "
                                            f"{(free_at - ctx.now).total_seconds() / 60:.0f} min")
        return PreparationDecision.passes()


def register(api) -> None:
    raw = os.environ.get("ASSISTANT_PREPARATIONS_PER_HOUR", "").strip()
    api.register_preparation_policy(PreparationBudget(int(raw) if raw else 6))
