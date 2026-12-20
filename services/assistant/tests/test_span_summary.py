"""The Span summary box: "what did I do yesterday" (2026-09-28)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4
from zoneinfo import ZoneInfo

from conftest import FakeLLM

from assistant.recall.span_summary import SpanDigest, SpanSummary, check_digest, render_log, summary_span

ROME = ZoneInfo("Europe/Istanbul")
NOW = datetime(2026, 9, 28, 11, 38, tzinfo=timezone.utc)   # 14:38 local, a Monday


def test_the_words_decide_whether_it_is_a_summary_and_of_which_span() -> None:
    y = summary_span("Give me a brief summary of what I've done yesterday.", NOW, ROME)
    assert y.label == "yesterday"
    assert y.start == datetime(2026, 9, 27, tzinfo=ROME) and y.end == datetime(2026, 9, 28, tzinfo=ROME)
    assert summary_span("what did I do this morning", NOW, ROME).label == "this morning"
    assert summary_span("recap the last 3 hours", NOW, ROME).start == NOW.astimezone(ROME) - timedelta(hours=3)
    lw = summary_span("summarize last week", NOW, ROME)
    assert lw.start == datetime(2026, 9, 21, tzinfo=ROME) and lw.end == datetime(2026, 9, 28, tzinfo=ROME)
    fri = summary_span("what did we work on on friday", NOW, ROME)
    assert fri.start == datetime(2026, 9, 25, tzinfo=ROME), "the most recent past Friday"
    mon = summary_span("what happened on monday", NOW, ROME)
    assert mon.start == datetime(2026, 9, 21, tzinfo=ROME), "a named weekday is never today"
    assert summary_span("give me a summary", NOW, ROME).label == "today"
    assert summary_span("what did she say about bandwidth", NOW, ROME) is None
    assert summary_span("how many action units are there", NOW, ROME) is None


def _ep(h: int, m: int, mins: int, apps, windows=(), said=""):
    start = datetime(2026, 9, 27, h, m, tzinfo=ROME)
    return {"start_time": start.isoformat(), "end_time": (start + timedelta(minutes=mins)).isoformat(),
            "apps": list(apps), "windows": list(windows), "said": said}


def test_the_log_merges_quiet_repeats_and_keeps_what_was_said() -> None:
    log = render_log([
        _ep(9, 0, 10, ["Code"], ["press_window.py — thesis"]),
        _ep(9, 10, 10, ["Code"], ["press_window.py — thesis"]),
        _ep(9, 20, 5, ["Code"], ["press_window.py — thesis"], said="make the press wait for the words"),
        _ep(14, 0, 30, ["Brave Browser"], ["Affective computing — POLIMI"]),
    ], ROME)
    lines = log.splitlines()
    assert len(lines) == 3, "two quiet stretches of the same window are one"
    assert lines[0].startswith("09:00–09:20 · Code — press_window.py — thesis")
    assert "said: make the press wait for the words" in lines[1]
    long = render_log([_ep(9, i % 60, 1, [f"App{i}"], [f"window {i} " + "x" * 80]) for i in range(400)], ROME, max_chars=3000)
    assert len(long) <= 3200, "held to the budget"
    kept = [int(l.split("· App")[1].split(" ")[0]) for l in long.splitlines()]
    assert kept[0] == 0 and kept[-1] > 350, "thinned evenly across the span, not cut at the end"


def test_a_summary_is_written_from_the_span_and_checked() -> None:
    class Memory:
        def __init__(self): self.asked = []
        def episodes(self, since, until):
            self.asked.append((since, until))
            return [_ep(9, 0, 60, ["Code"], ["press_window.py — thesis"], said="make the press wait for the words"),
                    _ep(14, 0, 90, ["Brave Browser"], ["Affective computing — POLIMI"])]

    good = SpanDigest(found=True, title="Thesis press and a lecture",
                      points=["You made the press wait for the transcribed words in press_window.py.", "You read the affective computing course page."])
    mem = Memory()
    span = summary_span("what did I do yesterday", NOW, ROME)
    made = SpanSummary(mem, FakeLLM({SpanDigest: good}), tz=ROME)(span, uuid4())

    assert mem.asked == [(span.start, span.end)]
    assert made.card is not None and made.title == "Thesis press and a lecture"
    assert made.card.text.splitlines() == good.points
    assert made.episodes == 2


def test_a_refusal_or_a_kind_title_is_refused_and_nothing_captured_is_said() -> None:
    assert check_digest(SpanDigest(found=True, title="Summary", points=["You worked on the thesis."])) is not None
    assert check_digest(SpanDigest(found=True, title="Thesis work", points=["The log does not contain a clear record."])) == "a point reads as a refusal"
    assert check_digest(SpanDigest(found=True, title="Thesis work", points=[])) == "found but no points"
    assert check_digest(SpanDigest(found=True, title="Thesis work", points=["You worked on the thesis press."])) is None

    class Empty:
        def episodes(self, since, until): return []

    class Down:
        def episodes(self, since, until): raise RuntimeError("memory-api down")

    span = summary_span("what did I do yesterday", NOW, ROME)
    assert SpanSummary(Empty(), FakeLLM(), tz=ROME)(span, uuid4()).reason == "nothing captured yesterday"
    assert "could not read" in SpanSummary(Down(), FakeLLM(), tz=ROME)(span, uuid4()).reason


def test_the_log_says_what_the_person_said_apart_from_what_was_heard() -> None:
    e = _ep(17, 0, 30, ["Brave Browser"], ["YouTube"])
    e.update({"you_said": "let's fix the banner", "heard": "breathe in, breathe out"})
    log = render_log([e], ROME)
    assert "you said: let's fix the banner" in log and "heard: breathe in, breathe out" in log


def test_nothing_on_a_long_log_is_asked_again() -> None:
    class Many:
        def episodes(self, since, until):
            return [_ep(9 + i // 6, (i * 10) % 60, 5, [f"App{i}"], [f"window {i}"]) for i in range(12)]

    class Sampled:
        def __init__(self, replies):
            self.replies = list(replies); self.users = []
            self.t2 = FakeLLM().t2
        def structured(self, tier, system, user, schema, cache_if=None):
            self.users.append(user); return self.replies.pop(0)

    llm = Sampled([SpanDigest(found=False), SpanDigest(found=True, title="Many apps day", points=["You moved through twelve apps."])])
    made = SpanSummary(Many(), llm, tz=ROME)(summary_span("what did I do yesterday", NOW, ROME), uuid4())
    assert made.card is not None and len(llm.users) == 2 and "holds 12 stretches" in llm.users[1]
