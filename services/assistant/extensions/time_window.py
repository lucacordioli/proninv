"""The **Time window** initiative policy (scenario P1 of
`validation/SCENARIOS.md`): one policy of the *Queue + pause gate* box
(assistant-architecture.svg; architecture.md section 8, "one at a time").

Outside the configured hours of the day nothing unasked is shown. The card is
still made when its moment comes; the queue keeps it past its lifetime and
shows it as it was made when the hours open, with no second model call or
memory search, or earlier when the key is pressed. What the person asks for is
answered at any hour: that is the core's rule, not this policy's.

Settings, read in `register`:

- `ASSISTANT_UNASKED_HOURS`: from-until in local time, `09:00-18:00`, or
  `22:00-06:00` for a window that crosses midnight. Empty: no hours, the
  policy holds nothing. A value that is not two times raises, so the core
  leaves the policy out and says so (`GET /extensions`, an error in the log).
- `ASSISTANT_TIMEZONE`: the zone the hours are read in (the app passes the
  Mac's); empty or unknown: the process's own.

Asked first (`before="study_hold"`): its hold is the one that keeps a card
alive and lets the key bring it up, whoever else would hold it too.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from datetime import time as time_of_day
from datetime import tzinfo
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from assistant.extension_api import Decision, InitiativeContext

logger = logging.getLogger(__name__)

Hours = tuple[time_of_day, time_of_day]
_HOURS = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


def daily_hours(text: str) -> Optional[Hours]:
    """"09:00-18:00" as (from, until); None for an empty value (no hours).
    A value that is not two times raises: a typo must not read as "always"."""
    if not (text or "").strip():
        return None
    m = _HOURS.match(text)
    if m is None or int(m.group(1)) > 23 or int(m.group(3)) > 23 or int(m.group(2)) > 59 or int(m.group(4)) > 59:
        raise ValueError(f"ASSISTANT_UNASKED_HOURS must look like 09:00-18:00, not {text!r}")
    return time_of_day(int(m.group(1)), int(m.group(2))), time_of_day(int(m.group(3)), int(m.group(4)))


def zone(name: str) -> Optional[tzinfo]:
    """The IANA zone `name`; None (the process's own zone) when empty or unknown."""
    if not (name or "").strip():
        return None
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("time_window: unknown ASSISTANT_TIMEZONE %r; the hours are read in the process's own zone", name)
        return None


class TimeWindow:
    name = "time_window"

    def __init__(self, hours: Optional[Hours], zone: Optional[tzinfo] = None) -> None:
        self.hours, self.zone = hours, zone

    def outside(self, now: datetime) -> bool:
        """Whether `now` is outside the hours (never, with none set). From
        and until alike mean the whole day."""
        if self.hours is None:
            return False
        start, until = self.hours
        at = now.astimezone(self.zone).time()
        inside = (start <= at < until) if start < until else (at >= start or at < until)
        return not inside

    def decide(self, ctx: InitiativeContext) -> Decision:
        if self.outside(ctx.now):
            return Decision.hold("outside the daily hours", keep_alive=True, key_releasable=True)
        return Decision.passes()


def register(api) -> None:
    hours = daily_hours(os.environ.get("ASSISTANT_UNASKED_HOURS", ""))
    api.register_policy(TimeWindow(hours, zone(os.environ.get("ASSISTANT_TIMEZONE", ""))), before="study_hold")
