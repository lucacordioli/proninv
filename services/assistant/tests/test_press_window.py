"""The press window: what follows the press (09-10), with a scripted
turn feed and a scripted clock -- no sleeping, no network."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import respx

from assistant.models import Situation
from assistant.pipeline.press_window import PressWindow, TurnsClient

T0 = datetime(2026, 9, 12, 10, 0, 0, tzinfo=timezone.utc)


def turn(start: float, end: float, text: str, speaker: int = 1) -> dict:
    return {
        "start_time": (T0 + timedelta(seconds=start)).isoformat(),
        "end_time": (T0 + timedelta(seconds=end)).isoformat(),
        "speaker_id": speaker,
        "speaker_label": f"SPEAKER_0{speaker}",
        "text": text,
    }


class ScriptedFeed:
    """What memory-api would answer at each poll: pages[i] is the list
    visible on the i-th call (the capture chain delivers with lag)."""

    def __init__(self, *pages: list[dict]) -> None:
        self.pages = list(pages)
        self.calls = 0

    def since(self, when: datetime) -> list[dict]:
        page = self.pages[min(self.calls, len(self.pages) - 1)]
        self.calls += 1
        return [t for t in page if datetime.fromisoformat(t["start_time"]) > when]


class Clock:
    """Wall clock and calendar advance together, one second per poll."""

    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t

    def now(self) -> datetime:
        return T0 + timedelta(seconds=self.t)

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def window(feed, fallback=None) -> tuple[PressWindow, Clock]:
    clock = Clock()
    return PressWindow(
        feed, fallback=fallback, clock=clock.monotonic, sleep=clock.sleep, now=clock.now,
        pause_seconds=2.5, max_seconds=8.0, deadline_seconds=25.0, poll_seconds=1.0,
    ), clock


def test_the_window_closes_at_the_pause_after_the_speaker_stops() -> None:
    # One turn spoken 1-3 s after the press, delivered on the 4th poll; nothing follows.
    feed = ScriptedFeed([], [], [], [turn(1, 3, "what did we decide on the battery")])
    w, clock = window(feed)

    result = w.collect(T0)

    assert result.stopped_by == "pause"
    assert result.turns == 1
    assert result.situation is not None
    assert result.situation.recent_transcript == "SPEAKER_01: what did we decide on the battery"
    assert result.situation.as_of == T0
    assert result.situation.active_speaker_ids == [1]
    assert "after the press: 1 turn" in result.source
    # Closed 2.5 s after the turn's end (t=3), not before.
    assert clock.t >= 5.5


def test_the_window_is_cut_at_the_speech_cap() -> None:
    long = [turn(1, 4, "so about the battery"), turn(4, 7, "the kinetic one"), turn(7, 10, "or the standard ones")]
    feed = ScriptedFeed([], long)
    w, _ = window(feed)

    result = w.collect(T0)

    assert result.stopped_by == "cap"
    assert result.turns == 3
    assert result.speech_seconds == 9.0
    assert result.situation.recent_transcript.count("\n") == 2


def test_what_was_said_before_the_press_is_the_question() -> None:
    """2026-09-23: the press used to discard everything before it and wait
    45 s for speech that never came. You hear something, you do not catch
    it, you press -- the AirPods stem always read it that way and the
    hotkey did not."""
    feed = ScriptedFeed([turn(-5, -2, "what did she say the rate was"), turn(1, 2, "after")])
    w, _ = window(feed)

    result = w.collect(T0)

    assert result.situation.recent_transcript == "SPEAKER_01: what did she say the rate was"
    assert result.stopped_by == "before the press"


def test_pressing_then_talking_still_works() -> None:
    """09-10's model: press and keep talking. With nothing behind the
    press there is nothing to look back at, so it waits as it always did."""
    feed = ScriptedFeed([], [], [], [turn(1, 3, "so what was the deadline")])
    w, _ = window(feed)

    result = w.collect(T0)

    assert result.situation.recent_transcript == "SPEAKER_01: so what was the deadline"
    assert result.stopped_by == "pause"


def test_nothing_within_the_deadline_falls_back_to_before_the_press() -> None:
    before = Situation(as_of=T0, recent_transcript="we were talking about the remote")
    w, clock = window(ScriptedFeed([]), fallback=lambda: before)

    result = w.collect(T0)

    assert result.stopped_by == "deadline"
    assert result.turns == 0
    assert result.situation is before
    assert result.source.startswith("before the press")
    assert clock.t >= 25.0


def test_nothing_at_all_is_no_situation() -> None:
    w, _ = window(ScriptedFeed([]), fallback=lambda: None)

    result = w.collect(T0)

    assert result.situation is None
    assert "nothing said" in result.source


def test_a_turn_arriving_at_the_deadline_still_counts() -> None:
    pages = [[]] * 25 + [[turn(20, 24, "late but said")]]
    w, _ = window(ScriptedFeed(*pages))

    result = w.collect(T0)

    assert result.stopped_by == "deadline"
    assert result.turns == 1


def test_a_turn_without_a_label_is_rendered_by_speaker_id() -> None:
    t = turn(1, 2, "hello")
    t["speaker_label"] = None
    w, _ = window(ScriptedFeed([], [], [], [], [t]))
    assert w.collect(T0).situation.recent_transcript == "speaker 1: hello"


BASE = "http://memory-api:8000"


@respx.mock
def test_the_turns_client_asks_memory_api_since_the_press() -> None:
    route = respx.get(f"{BASE}/turns").mock(
        return_value=httpx.Response(200, json={"since": T0.isoformat(), "turns": [turn(1, 2, "hi")]})
    )
    turns = TurnsClient(base_url=BASE).since(T0)
    assert [t["text"] for t in turns] == ["hi"]
    assert route.calls.last.request.url.params["since"] == T0.isoformat()


@respx.mock
def test_a_failed_turns_call_is_an_empty_list_not_an_error() -> None:
    respx.get(f"{BASE}/turns").mock(return_value=httpx.Response(500))
    assert TurnsClient(base_url=BASE).since(T0) == []


def test_speech_still_arriving_when_you_press_is_waited_for_not_cut() -> None:
    """You stop talking and press straight away, so the tail of what you
    said is still coming down the capture chain (window-buffer poll, then
    the forwarder). Answering on the first fragment would cut the question
    in half, so the window gives it `settle_seconds` (2026-09-23)."""
    # Delivered in pieces, all of it spoken BEFORE the press.
    feed = ScriptedFeed(
        [turn(-6, -4, "what did she say")],
        [turn(-6, -4, "what did she say"), turn(-4, -1, "about the reading rate")],
    )
    w, clock = window(feed)

    result = w.collect(T0)

    assert result.stopped_by == "before the press"
    assert "about the reading rate" in result.situation.recent_transcript
    assert clock.t >= 1, "it waited for the tail rather than answering the first fragment"


def test_speech_that_finished_a_while_ago_answers_at_once() -> None:
    """Nothing is in flight for something said and finished half a minute
    ago, so there is nothing to wait for."""
    feed = ScriptedFeed([turn(-30, -25, "she said thirty-nine bits per second")])
    w, clock = window(feed)

    result = w.collect(T0)

    assert result.stopped_by == "before the press"
    # It still gives the chain its settle window -- something said three
    # seconds ago could be in flight -- but seconds, not the old 45.
    assert clock.t <= 4
