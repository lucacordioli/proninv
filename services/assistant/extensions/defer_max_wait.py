"""The **Defer with a maximum wait** initiative policy (scenario P5 of
`validation/SCENARIOS.md`): one policy of the *Queue + pause gate* box
(assistant-architecture.svg; architecture.md section 8, "one at a time").

A card nobody asked for waits for a pause in the talk, but never longer than
a set time: at the first pause it is shown; if no pause comes it is shown
when the maximum wait is over, while someone is still talking. While it
waits it is kept alive, so a maximum wait longer than a card's lifetime ends
in a late card, not in an expired one.

**A pause** is the core's `quiet_seconds` signal (the seconds since the
transcript last changed) at or above this policy's own quiet seconds.
**The wait** is counted from when the card was offered to the queue
(`ctx.waiting_since`), on the context's clock.

Settings, read in `register`:

- `ASSISTANT_DEFER_MAX_WAIT_SECONDS`: the maximum wait. Empty: no maximum,
  the policy holds and releases nothing (what is left is the built-in pause)
  and says so once. Anything but a positive number raises, so the core leaves
  the policy out and says so (`GET /extensions`, an error in the log).
- `ASSISTANT_DEFER_QUIET_SECONDS`: how long a silence is a pause. Empty: the
  built-in pause's own `ASSISTANT_PAUSE_QUIET_SECONDS`, else 4.

Asked before the built-in pause (`before="pause"`): at the deadline its
RELEASE ends the asking, the only way past a pause policy that still holds.
For the same reason it releases past every policy asked after it: one that
must hold beyond the maximum wait (a time window, do not disturb) is listed
before `defer`. The study's hold is asked before it and still holds.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from assistant.extension_api import Decision, InitiativeContext

logger = logging.getLogger(__name__)

DEFAULT_QUIET_SECONDS = 4.0


class Defer:
    name = "defer"

    def __init__(self, max_wait_seconds: Optional[float], quiet_seconds: float = DEFAULT_QUIET_SECONDS) -> None:
        self.max_wait_seconds, self.quiet_seconds = max_wait_seconds, quiet_seconds

    def decide(self, ctx: InitiativeContext) -> Decision:
        if self.max_wait_seconds is None:
            return Decision.passes()
        if (ctx.now - ctx.waiting_since).total_seconds() >= self.max_wait_seconds:
            return Decision.release(f"it waited {self.max_wait_seconds:g} s for a pause")
        quiet = ctx.signals.get("quiet_seconds")
        if quiet is not None and quiet < self.quiet_seconds:
            return Decision.hold("someone is talking", keep_alive=True)
        return Decision.passes()


def seconds(name: str, default: Optional[float]) -> Optional[float]:
    """The variable as a positive number of seconds; `default` when empty."""
    text = os.environ.get(name, "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0.0 < value < float("inf"):
        raise ValueError(f"{name} must be a positive number of seconds, not {text!r}")
    return value


def register(api) -> None:
    max_wait = seconds("ASSISTANT_DEFER_MAX_WAIT_SECONDS", None)
    quiet = seconds("ASSISTANT_DEFER_QUIET_SECONDS", None)
    if quiet is None:
        try:
            quiet = float(os.environ.get("ASSISTANT_PAUSE_QUIET_SECONDS", "") or DEFAULT_QUIET_SECONDS)
        except ValueError:
            quiet = DEFAULT_QUIET_SECONDS
    if max_wait is None:
        logger.warning("defer: ASSISTANT_DEFER_MAX_WAIT_SECONDS is empty; there is no maximum wait and the policy holds nothing")
    api.register_policy(Defer(max_wait, quiet), before="pause")
