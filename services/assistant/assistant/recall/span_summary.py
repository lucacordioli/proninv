"""The **Span summary** box -- beside the Form selector on the recall
diagram (not yet drawn; the spec is in SERVICES.md, "Diagram changes
needed"), architecture.md §8.

"Give me a brief summary of what I did yesterday" (2026-09-28) came back
as a refusal: the recall spine searches for pages about a topic and asks
for one settled value from the top three, and a day is neither a topic nor
a value. "Yesterday" never even became a date -- the search ran over all
time. This box is the other kind of recall: a span of time, summarised.

Two parts. `summary_span` is pure: it decides whether the words ask for a
summary and which span of local time they mean ("yesterday", "this
morning", "last week", "on Monday", "the last 3 hours"). `SpanSummary`
reads every episode of that span from memory-api (`GET /episodes`: the
time, the apps and window titles, what was said -- not the screen's menus)
and makes one T2 call that writes a short title and a few points in the
order they happened. The reply is checked against what was asked: points
that read as a refusal, or a title that names the kind of card, are
refused.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, tzinfo
from typing import Any, Optional

from pydantic import BaseModel, Field

from ..models import Surfaceable
from ..pipeline.card_layout import _WORD, title_is_wrong
from ..pipeline.llm_tiers import LLMTiers
from .recall_card import RecallCard

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """You summarise what a person did during a span of time, from the log their computer kept.

Each log line is one stretch of time: when, the apps and window titles in front, what the person said ("you said") and what was playing or heard from the computer ("heard": a video, a call, a lecture). Write what the person did, for them to read at a glance.

Rules:
- found=true whenever the log has lines: even a day of browsing and videos is worth a summary. found=false only for an empty log.
- title: two to six words naming the main thing of the span ("Thesis press and banner fixes", "Affective computing lecture"). Never "Summary", "Recap", "Yesterday" or the kind of card.
- points: three to six, each one short sentence, in the order things happened. Name the concrete things the log shows -- projects, files, pages, courses, people, topics. Group repeated activity into one point.
- Ignore menus, toolbars and boilerplate. A game, a video or a chat app is worth a point only if it took a real part of the span.
- "heard" is media or other people: say the person watched or listened to it, never that they discussed or worked on it.
- What the person asked an assistant ("give me a summary", "add one more bullet") is not an activity; leave it out.
- Use only what the log shows. Never invent a result, a decision or a name.
- Write about the person in the second person ("You worked on …"), without times unless they help."""


class SpanDigest(BaseModel):
    found: bool
    title: str = Field(default="", max_length=80)
    points: list[str] = Field(default_factory=list, max_length=8)


# --- the span ----------------------------------------------------------------

_CUE = re.compile(
    r"\b(summar(y|ise|ize)|recap|overview|brief me|catch me up"
    r"|what (did|have|had) (i|we) (do|done|did|work(ed)? on|been doing)"
    r"|what i('ve| have)? (did|done|worked on)|what (was|got) done|what happened)\b",
    re.IGNORECASE,
)
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


@dataclass
class Span:
    start: datetime
    end: datetime
    label: str


def summary_span(text: str, now: datetime, tz: tzinfo) -> Optional[Span]:
    """The span of local time a summary request means, or None when the
    words do not ask for a summary. A summary with no time named is today."""
    t = " ".join((text or "").lower().split())
    if not _CUE.search(t):
        return None
    local = now.astimezone(tz)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)

    def day(offset: int, label: str) -> Span:
        start = midnight + timedelta(days=offset)
        return Span(start, min(start + timedelta(days=1), local), label)

    if "day before yesterday" in t:
        return day(-2, "the day before yesterday")
    if "yesterday" in t:
        return day(-1, "yesterday")
    if m := re.search(r"\b(?:last|past) (\d{1,2}) hours?\b", t):
        n = int(m.group(1))
        return Span(local - timedelta(hours=n), local, f"the last {n} hours")
    if re.search(r"\b(?:last|past) hour\b", t):
        return Span(local - timedelta(hours=1), local, "the last hour")
    for part, (a, b) in (("this morning", (6, 12)), ("this afternoon", (12, 18)), ("this evening", (18, 24)), ("tonight", (18, 24))):
        if part in t:
            return Span(midnight + timedelta(hours=a), min(midnight + timedelta(hours=b), local), part)
    if "last week" in t:
        this_monday = midnight - timedelta(days=local.weekday())
        return Span(this_monday - timedelta(days=7), this_monday, "last week")
    if "this week" in t:
        return Span(midnight - timedelta(days=local.weekday()), local, "this week")
    for i, name in enumerate(_WEEKDAYS):
        if re.search(rf"\b{name}\b", t):
            back = (local.weekday() - i) % 7 or 7          # the most recent past one, never today
            return day(-back, name.capitalize())
    return day(0, "today")


# --- the log the model reads ---------------------------------------------------

MAX_LOG_CHARS = 14000


def _hhmm(raw: str, tz: tzinfo) -> str:
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(tz).strftime("%H:%M")
    except ValueError:
        return "?"


def render_log(episodes: list[dict[str, Any]], tz: tzinfo, max_chars: int = MAX_LOG_CHARS) -> str:
    """One line per stretch; consecutive episodes with the same apps and
    windows and nothing said are merged into one stretch. Longest spans
    are thinned evenly rather than cut at the end, so the evening is not
    lost to the morning."""
    stretches: list[dict[str, Any]] = []
    for e in episodes:
        key = (tuple(e.get("apps") or []), tuple(e.get("windows") or []))
        if "you_said" in e or "heard" in e:
            mine, heard = (e.get("you_said") or "").strip(), (e.get("heard") or "").strip()
        else:  # a digest from before the split: all of it counts as said
            mine, heard = (e.get("said") or e.get("text") or "").strip(), ""
        said = mine or heard
        if stretches and stretches[-1]["key"] == key and not said and not stretches[-1]["said"]:
            stretches[-1]["end"] = e.get("end_time", stretches[-1]["end"])
            continue
        stretches.append({"key": key, "start": e.get("start_time", ""), "end": e.get("end_time", ""), "said": said,
                          "mine": mine, "heard": heard, "apps": list(key[0]), "windows": list(key[1])})
    lines = []
    for s in stretches:
        where = ", ".join(s["apps"]) or "?"
        if s["windows"]:
            where += " — " + " | ".join(s["windows"])
        line = f"{_hhmm(s['start'], tz)}–{_hhmm(s['end'], tz)} · {where}"
        if s["mine"]:
            line += f" · you said: {s['mine']}"
        if s["heard"]:
            line += f" · heard: {s['heard']}"
        lines.append(line)
    text = "\n".join(lines)
    if len(text) <= max_chars or not lines:
        return text
    keep = max(1, int(len(lines) * max_chars / len(text)))
    step = len(lines) / keep
    return "\n".join(lines[int(i * step)] for i in range(keep))


_REFUSAL = re.compile(r"^(the (log|sources?|notes|pages?)\b[^.]{0,80}\b(do|does|did) not|there (is|was) no|no (activity|record|information)|i (cannot|could not|can't))", re.I)


def check_digest(d: SpanDigest) -> Optional[str]:
    if not d.found:
        return None
    points = [p.strip() for p in d.points if p and p.strip()]
    if not points:
        return "found but no points"
    if any(_REFUSAL.match(p) for p in points):
        return "a point reads as a refusal"
    words = {w.lower().rstrip("s") for p in points for w in _WORD.findall(p)}
    if d.title and title_is_wrong(d.title, words):
        return f"title: {title_is_wrong(d.title, words)}"
    return None


# --- the box ------------------------------------------------------------------

@dataclass
class SummaryResult:
    card: Optional[RecallCard] = None
    title: str = ""
    points: list[str] = field(default_factory=list)
    reason: str = ""
    episodes: int = 0
    elapsed_ms: float = 0.0


class SpanSummary:
    def __init__(self, memory: Any, llm: Optional[LLMTiers], tz: tzinfo, ttl_seconds: float = 300.0) -> None:
        self.memory = memory
        self.llm = llm
        self.tz = tz
        self.ttl_seconds = ttl_seconds

    def __call__(self, span: Span, intent_id) -> SummaryResult:
        started = time.monotonic()
        try:
            episodes = list(self.memory.episodes(span.start, span.end))
        except Exception as exc:  # the memory is down: say so, never "nothing happened"
            logger.info("SpanSummary: could not read %s: %s", span.label, exc)
            return SummaryResult(reason=f"could not read the memory for {span.label}")
        if not episodes:
            return SummaryResult(reason=f"nothing captured {span.label}")
        if self.llm is None:
            return SummaryResult(reason="no model", episodes=len(episodes))
        log = render_log(episodes, self.tz)
        user = f"Span: {span.label} ({span.start:%a %d %b %H:%M} – {span.end:%H:%M})\n\nLog:\n{log}"
        reply = self.llm.structured(self.llm.t2, SUMMARY_PROMPT, user, SpanDigest)
        wrong = check_digest(reply) if reply is not None else "no reply"
        stretches = log.count("\n") + 1 if log else 0
        if reply is not None and not reply.found and stretches >= 5:
            # found=false is for an empty or pure-noise log. A day of many
            # stretches is never that; it is a sample (temperature 1), and the
            # 2026-09-28 replay drew it once on a 219-episode day.
            logger.info("SpanSummary: 'nothing' on %d stretches; asking again", stretches)
            reply = self.llm.structured(self.llm.t2, SUMMARY_PROMPT,
                                        user + f"\n\nThe log above holds {stretches} stretches: summarise what the person did in them.", SpanDigest)
            wrong = check_digest(reply) if reply is not None else "no reply"
        if wrong and reply is not None:
            logger.info("SpanSummary: refused -- %s; asking again", wrong)
            reply = self.llm.structured(self.llm.t2, SUMMARY_PROMPT, user + f"\n\nYour previous reply was refused: {wrong}.", SpanDigest)
            wrong = check_digest(reply) if reply is not None else "no reply"
        elapsed = round((time.monotonic() - started) * 1000, 1)
        if reply is None or wrong:
            return SummaryResult(reason=f"the summary could not be written ({wrong})", episodes=len(episodes), elapsed_ms=elapsed)
        if not reply.found:
            return SummaryResult(reason=f"nothing worth summarising {span.label}", episodes=len(episodes), elapsed_ms=elapsed)
        points = [p.strip() for p in reply.points if p and p.strip()][:6]
        card = RecallCard(
            intent_id=intent_id, expires_at=Surfaceable.expiry(self.ttl_seconds), form="frame",
            text="\n".join(points), source_summary=f"{span.label} · {len(episodes)} stretches",
        )
        logger.info("SpanSummary: %s -- %d episodes, %d points in %.0f ms", span.label, len(episodes), len(points), elapsed)
        return SummaryResult(card=card, title=reply.title.strip(), points=points, episodes=len(episodes), elapsed_ms=elapsed)
