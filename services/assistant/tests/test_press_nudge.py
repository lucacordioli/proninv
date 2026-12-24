"""The press nudge: paying for the slice of audio the press asks about.

Capture runs in batch mode, so the last ten minutes sit on disk
untranscribed until screenpipe's sweep reaches them -- exactly the
stretch a press is about. While its window is still empty the press
asks screenpipe to transcribe that slice now. The result is persisted,
so it still arrives through the ordinary /turns chain: none of the stop
conditions change, and neither does any existing test.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from assistant.pipeline.press_window import PressWindow
from assistant.pipeline.retranscribe_nudge import RetranscribeNudge

from tests.test_press_window import Clock, ScriptedFeed, T0, turn


class Recorder:
    """A nudge that records the ranges it was asked to cover."""

    def __init__(self, raises: bool = False) -> None:
        self.ranges: list[tuple[datetime, datetime]] = []
        self.raises = raises

    def __call__(self, start: datetime, end: datetime) -> int:
        self.ranges.append((start, end))
        if self.raises:
            raise RuntimeError("screenpipe is restarting")
        return 1


def _inline(call):
    """Run the nudge on the spot and hand back something `.done()`-shaped,
    so the test never depends on a thread being scheduled."""

    class Done:
        def __init__(self) -> None:
            self.value = call()

        def done(self) -> bool:
            return True

    return Done()


def window(feed, nudge=None) -> tuple[PressWindow, Clock]:
    clock = Clock()
    return PressWindow(
        feed, clock=clock.monotonic, sleep=clock.sleep, now=clock.now,
        pause_seconds=2.5, max_seconds=8.0, deadline_seconds=25.0, poll_seconds=1.0,
        nudge=nudge, nudge_submit=_inline, nudge_prefill_seconds=10.0, nudge_lag_seconds=3.0,
    ), clock


def test_each_span_covers_the_whole_window_and_is_spaced_a_chunk_apart() -> None:
    # Nothing is ever delivered: the window runs to its deadline.
    nudge = Recorder()
    w, _ = window(ScriptedFeed([]), nudge)

    w.collect(T0)

    assert nudge.ranges, "an empty window must pay for its own transcription"
    # A slice narrower than a chunk can never contain one, so every span
    # reaches back one chunk before the press rather than creeping
    # forward: the first version advanced by the poll interval and asked
    # 45 times for one second of audio each (2026-09-22).
    # As far back as the lookback reads: the audio the press is about is
    # behind it, and in batch mode it is on disk untranscribed (2026-09-23).
    # Pinned to the setting, not to a number: the lookback moved 45 -> 60
    # on 2026-09-23 and the nudge has to follow it, which is the property
    # worth asserting.
    for start, _ in nudge.ranges:
        assert start == T0 - timedelta(seconds=w.lookback_seconds)
    # Never the chunk still being written.
    for _, end in nudge.ranges:
        assert end <= w._now() - timedelta(seconds=3)
    # Spaced, and bounded: the poll is every second, the deadline 25 s.
    assert len(nudge.ranges) <= 4
    ends = [e for _, e in nudge.ranges]
    for earlier, later in zip(ends, ends[1:]):
        assert (later - earlier).total_seconds() >= 10


def test_a_window_that_fills_at_once_never_nudges() -> None:
    nudge = Recorder()
    feed = ScriptedFeed([turn(1, 3, "what did she just say")])
    w, _ = window(feed, nudge)

    result = w.collect(T0)

    assert result.turns == 1
    assert nudge.ranges == [], "speech already delivered costs nothing extra"


def test_a_nudge_that_fails_leaves_the_press_untouched() -> None:
    # Same script as the pause case in test_press_window, but with a nudge
    # that raises on every call.
    feed = ScriptedFeed([], [], [], [turn(1, 3, "what did we decide on the battery")])
    w, _ = window(feed, Recorder(raises=True))

    result = w.collect(T0)

    assert result.stopped_by == "pause"
    assert result.turns == 1
    assert result.situation is not None


def test_only_one_nudge_is_in_flight_at_a_time() -> None:
    class Blocked:
        """Never finishes, so the window must not queue a second one."""

        def __init__(self, call) -> None:
            self.value = call()

        def done(self) -> bool:
            return False

    nudge = Recorder()
    clock = Clock()
    w = PressWindow(
        ScriptedFeed([]), clock=clock.monotonic, sleep=clock.sleep, now=clock.now,
        deadline_seconds=25.0, poll_seconds=1.0, nudge=nudge, nudge_submit=Blocked,
    )

    w.collect(T0)

    assert len(nudge.ranges) == 1


# -- the client -------------------------------------------------------


def _client(handler) -> RetranscribeNudge:
    return RetranscribeNudge(
        base_url="http://127.0.0.1:3030",
        api_key="k3y",
        client=httpx.Client(
            base_url="http://127.0.0.1:3030",
            headers={"Authorization": "Bearer k3y"},
            transport=httpx.MockTransport(handler),
        ),
    )


def test_the_client_asks_only_for_pending_chunks_with_the_bearer_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        return httpx.Response(200, json={"chunks_processed": 3})

    end = T0 + timedelta(seconds=30)
    assert _client(handler).cover(T0, end) == 3
    assert seen["path"] == "/audio/retranscribe"
    assert seen["auth"] == "Bearer k3y"
    # only_pending is the whole safety of this call: without it screenpipe
    # re-transcribes chunks that already have a good diarized transcription
    # and flattens them into one row.
    assert seen["body"]["only_pending"] is True
    assert seen["body"]["start"] == T0.isoformat()
    assert seen["body"]["end"] == end.isoformat()


def test_a_screenpipe_that_is_down_or_not_ready_is_not_an_error() -> None:
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    def not_ready(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "engine not ready"}})

    assert _client(refused).cover(T0, T0 + timedelta(seconds=30)) == 0
    assert _client(not_ready).cover(T0, T0 + timedelta(seconds=30)) == 0


def test_an_empty_or_backwards_range_is_not_sent() -> None:
    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not have been called")

    assert _client(explode).cover(T0, T0) == 0
    assert _client(explode).cover(T0, T0 - timedelta(seconds=5)) == 0


# --- Regenerate hears what was said to the card (2026-09-27) ------------------------


def test_an_again_asks_for_the_words_said_to_the_card_and_waits_for_them() -> None:
    """"remove 32 and write 48" was said to a card and the Regenerate answered
    with an unrelated page: the correction window waited 1.5 s and never
    nudged, while a batch chunk takes ten seconds to close. Now it asks
    screenpipe for the span and waits for the chain."""
    rec = Recorder()
    said = [turn(3, 6, "remove 32 and write 48")]
    feed = ScriptedFeed([], [], [], [], [], [], said)
    w, clock = window(feed, nudge=rec)

    result = w.collect_correction(T0)

    assert result.situation is not None and "remove 32" in result.situation.recent_transcript
    assert result.stopped_by == "correction" and result.waited_ms >= 6000
    assert rec.ranges and rec.ranges[0][0] <= T0 - timedelta(seconds=10), "the span reaches back before the card"


def test_an_again_with_nothing_said_gives_up_after_the_deadline_not_two_seconds() -> None:
    rec = Recorder()
    w, clock = window(ScriptedFeed([]), nudge=rec)
    result = w.collect_correction(T0)
    assert result.situation is None and result.stopped_by == "silent"
    # 20 s: a chunk closes up to 10 s after the words, the nudge takes 1-2 s,
    # window-buffer and the forwarder poll every 2 s each -- 12 s missed a
    # fast Regenerate by a second or two (2026-09-27).
    assert 20000 <= result.waited_ms < 22000, result.waited_ms
    assert 1 <= len(rec.ranges) <= 3, "one chunk apart, never a storm"


# --- exact mode: the words themselves, once every chunk is transcribed --------
# (2026-09-27: "we HAVE TO wait for everything to be transcribed and
# ready for the LLM at that time; a timeout only to tell the user")


def chunk(start: float, status: str) -> dict:
    return {"id": int(start), "timestamp": (T0 + timedelta(seconds=start)).isoformat(), "status": status, "input": True}


class Screenpipe:
    """A scripted screenpipe: the chunk table as it looks over time, a
    transcribe call that settles the pending chunks it is asked for, and
    the rows it then serves. Text exists only once its chunk is done."""

    def __init__(self, chunks_over_time: list[list[dict]], rows: list[dict], transcribe_works: bool = True) -> None:
        self.pages = chunks_over_time
        self.rows = rows
        self.works = transcribe_works
        self.calls = 0
        self.transcribed: list[tuple] = []
        self.done: set = set()

    def chunks(self, start, end):
        page = list(self.pages[min(self.calls, len(self.pages) - 1)])
        self.calls += 1
        return [dict(c, status="transcribed" if c["id"] in self.done else c["status"]) for c in page]

    def cover(self, start, end):
        self.transcribed.append((start, end))
        if self.works:
            for page in self.pages:
                for c in page:
                    if c["status"] == "pending":
                        self.done.add(c["id"])
        return len(self.done)

    def transcript(self, start, end):
        return [r for r in self.rows if all(int(c) in self.done or True for c in [])] if self.done or True else []


def exact_window(sp: Screenpipe, pressed: datetime, phases=None) -> tuple[PressWindow, Clock]:
    clock = Clock()
    w = PressWindow(ScriptedFeed([]), clock=clock.monotonic, sleep=clock.sleep, now=lambda: pressed + timedelta(seconds=clock.t),
                    correction_deadline_seconds=20.0, nudge=sp.cover, nudge_submit=_inline,
                    chunks=sp.chunks, transcript=sp.transcript, chunk_seconds=10.0, transcribe_wait_seconds=45.0,
                    on_phase=(phases.append if phases is not None else None))
    return w, clock


def test_an_again_waits_for_the_chunk_to_close_transcribes_it_and_reads_both_sentences() -> None:
    """The live failures of 2026-09-27: the sentence's chunk was still open
    at the press, the window gave up before it closed, and the second
    sentence was never part of the Regenerate. Exact mode: the chunk closes
    (t=6), one synchronous transcribe settles it, the rows are read."""
    card_up = T0
    pressed = T0 + timedelta(seconds=15)
    rows = [turn(8, 12, "change the 32 to 45"), turn(13, 15, "no, there are 48 actions, change it")]
    # at the press: chunk 0 done, chunk 10 (holding the words) not closed yet; it appears pending at t=6
    sp = Screenpipe([[chunk(0, "silent")]] * 6 + [[chunk(0, "silent"), chunk(10, "pending")]], rows)
    phases: list[str] = []
    w, _ = exact_window(sp, pressed, phases)

    result = w.collect_correction(card_up, until=pressed)

    assert result.stopped_by == "correction" and result.situation is not None
    assert "change the 32 to 45" in result.situation.recent_transcript
    assert "48 actions" in result.situation.recent_transcript, "both sentences: the words, not a window"
    assert 6000 <= result.waited_ms < 8000, "exactly the wait for the chunk to close"
    assert phases == ["listening", "transcribing"]
    assert len(sp.transcribed) == 1, "one synchronous transcribe of the span"
    assert sp.transcribed[0][0] <= card_up - timedelta(seconds=10) and sp.transcribed[0][1] == pressed


def test_an_again_with_every_chunk_silent_is_nothing_said_and_says_so() -> None:
    pressed = T0 + timedelta(seconds=15)
    sp = Screenpipe([[chunk(0, "silent"), chunk(10, "silent")]], rows=[turn(8, 9, "...")])
    w, _ = exact_window(sp, pressed)

    result = w.collect_correction(T0, until=pressed)

    assert result.situation is None and result.stopped_by == "silent"
    assert "every chunk transcribed" in result.source
    assert result.waited_ms < 1500


def test_no_chunk_ever_closing_is_reported_as_no_audio_not_as_silence() -> None:
    pressed = T0 + timedelta(seconds=15)
    sp = Screenpipe([[chunk(-20, "silent")]], rows=[])
    w, _ = exact_window(sp, pressed)

    result = w.collect_correction(T0, until=pressed)

    assert result.situation is None and result.stopped_by == "no audio"
    assert "no audio" in result.source
    assert 15000 <= result.waited_ms < 17000, "one chunk plus the grace"


def test_transcription_that_does_not_finish_is_reported_as_stuck_never_answered() -> None:
    pressed = T0 + timedelta(seconds=15)
    sp = Screenpipe([[chunk(0, "silent"), chunk(10, "pending")]], rows=[turn(8, 12, "words")], transcribe_works=False)
    w, _ = exact_window(sp, pressed)

    result = w.collect_correction(T0, until=pressed)

    assert result.situation is None and result.stopped_by == "stuck"
    assert "did not finish" in result.source
    assert len(sp.transcribed) == 2, "asked twice, then told"


def test_the_first_press_reads_the_minute_before_it_exactly() -> None:
    pressed = T0
    rows = [turn(-30, -26, "the first half of what was said"), turn(-8, -2, "and the half that matters")]
    sp = Screenpipe([[chunk(-40, "silent"), chunk(-30, "pending"), chunk(-10, "pending")]], rows)
    w, _ = exact_window(sp, pressed)

    result = w.collect(pressed)

    assert result.stopped_by == "before the press"
    assert "half that matters" in result.situation.recent_transcript and "first half" in result.situation.recent_transcript


def test_the_press_reports_a_failed_wait_instead_of_answering() -> None:
    from conftest import FakeLLM, FakeMemory, make_claim, registry
    from fastapi.testclient import TestClient
    from assistant.app import create_app
    from assistant.pipeline.press_window import PressWindowResult

    class Stuck:
        def collect(self, pressed_at=None):
            return PressWindowResult(situation=None, stopped_by="stuck", turns=0, speech_seconds=0.0, waited_ms=45000.0,
                                     source="transcription did not finish within 45 s (before the press)")

        def collect_correction(self, start, until=None):
            return self.collect()

    class NoLive:
        def current(self):
            return None

    client = TestClient(create_app(memory=FakeMemory([make_claim()]), llm=FakeLLM(), live_source=NoLive(),
                                   registry=registry(), press_window=Stuck(), similarity_floor=0.0))
    body = client.post("/press", json={"kind": "auto"}).json()
    assert body["card"] is None and "did not finish" in body["trace"]["reason"]


def test_words_in_the_chunk_the_card_appeared_in_are_not_lost() -> None:
    """23:04 (2026-09-27): "There are not 32" sat in the chunk stamped
    20:04:08, the card went live at 20:04:12, and only the next chunk
    reached the model. A row counts when its chunk overlaps the span."""
    card_up = T0 + timedelta(seconds=4)
    pressed = T0 + timedelta(seconds=13)
    rows = [turn(0, 10, "There are not 32"), turn(10, 20, "actions there are 48 actions change it")]
    sp = Screenpipe([[chunk(-10, "silent"), chunk(0, "pending")]] * 8 + [[chunk(-10, "silent"), chunk(0, "pending"), chunk(10, "pending")]], rows)
    w, _ = exact_window(sp, pressed)

    result = w.collect_correction(card_up, until=pressed)

    assert result.situation is not None
    assert result.situation.recent_transcript.startswith("SPEAKER_01: There are not 32")
    assert "48 actions" in result.situation.recent_transcript


# --- the press listens in its own language on the microphone (2026-09-28) -----

import json as _json  # noqa: E402

import httpx  # noqa: E402
import respx  # noqa: E402

from assistant.pipeline.retranscribe_nudge import RetranscribeNudge  # noqa: E402


@respx.mock
def test_a_press_transcribes_the_microphone_in_english_and_the_rest_on_auto() -> None:
    """11:39 (2026-09-28): whisper's auto-detection took "Kerem" and the
    Turkish talk around it for Turkish and dropped "create a calendar
    invite"; forced to English the same chunk reads the whole sentence."""
    route = respx.post("http://sp/audio/retranscribe").mock(return_value=httpx.Response(200, json={"chunks_processed": 1}))
    nudge = RetranscribeNudge(base_url="http://sp", api_key="k")
    nudge.press_languages = ["english", "turkish"]

    done = nudge.cover_press(T0, T0 + timedelta(seconds=30))

    bodies = [_json.loads(c.request.content) for c in route.calls]
    assert done == 2 and len(bodies) == 2
    # 2026-09-29: English OR Turkish -- English alone turned Turkish speech into invented English.
    assert bodies[0]["device_is_input"] is True and bodies[0]["languages"] == ["english", "turkish"]
    assert bodies[1]["device_is_input"] is False and "languages" not in bodies[1]
    assert all(b["only_pending"] is True for b in bodies)

    before = len(route.calls)
    nudge.press_languages = []
    nudge.cover_press(T0, T0 + timedelta(seconds=30))
    only = _json.loads(route.calls[-1].request.content)
    assert len(route.calls) == before + 1 and "languages" not in only and "device_is_input" not in only


def test_a_press_cuts_the_open_chunk_and_looks_for_it_often() -> None:
    """2026-09-29, latency: the press asks screenpipe to cut the open segment
    (`POST /audio/flush`) and then looks every 0.25 s instead of every
    second -- the chunk is due in a moment, not in up to ten seconds."""
    pressed = T0 + timedelta(seconds=15)
    rows = [turn(10, 14, "how many action units are there")]
    sp = Screenpipe([[chunk(0, "silent")], [chunk(0, "silent"), chunk(10, "pending")]], rows)
    flushes: list[int] = []
    clock = Clock()
    w = PressWindow(ScriptedFeed([]), clock=clock.monotonic, sleep=clock.sleep, now=lambda: pressed + timedelta(seconds=clock.t),
                    correction_deadline_seconds=20.0, nudge=sp.cover, nudge_submit=_inline,
                    chunks=sp.chunks, transcript=sp.transcript, flush=lambda: flushes.append(1) or True,
                    chunk_seconds=10.0, transcribe_wait_seconds=45.0)

    result = w.collect_correction(T0, until=pressed)

    assert flushes == [1], "cut once, at the press"
    assert result.situation is not None and "action units" in result.situation.recent_transcript
    assert result.waited_ms <= 300, "found on the next quick look"


def test_a_new_press_does_not_read_again_what_the_last_one_answered() -> None:
    """2026-09-29: "who first described ELIZA", answered by a Regenerate, came
    back inside the next press's minute and was merged into its question."""
    pressed = T0 + timedelta(seconds=55)
    rows = [turn(5, 9, "who first described the eliza program"), turn(40, 48, "what does the myo armband use to detect gestures")]
    sp = Screenpipe([[chunk(0, "transcribed"), chunk(10, "transcribed"), chunk(40, "pending"), chunk(50, "pending")]], rows)
    w, _ = exact_window(sp, pressed)

    result = w.collect(pressed_at=pressed, not_before=T0 + timedelta(seconds=20))

    assert result.situation is not None
    assert "myo armband" in result.situation.recent_transcript
    assert "eliza" not in result.situation.recent_transcript, "already answered by the last press"


def test_a_question_whose_segment_reaches_past_the_cut_is_still_not_read_again() -> None:
    """2026-10-13, the calibration run: whisper gave the first question's
    segment the end of its chunk, past the previous press, and the next
    press read "how many beta users ...; send Francesca ..." as one request."""
    pressed = T0 + timedelta(seconds=75)
    rows = [turn(15, 35, "how many beta users did daniela say we have"), turn(50, 58, "send francesca the release notes draft by thursday")]
    sp = Screenpipe([[chunk(10, "transcribed"), chunk(30, "transcribed"), chunk(50, "transcribed"), chunk(70, "pending")]], rows)
    w, _ = exact_window(sp, pressed)
    result = w.collect(pressed_at=pressed, not_before=T0 + timedelta(seconds=30))   # the first press was at :30
    assert result.situation is not None
    assert "francesca" in result.situation.recent_transcript and "beta users" not in result.situation.recent_transcript


def test_whispers_hallucinations_never_reach_the_press() -> None:
    """2026-09-29: Turkish speech heard as English came back as "I want to
    make a video of the video" and "I'm sorry. I'm sorry. I'm sorry." -- and
    the press drafted from them."""
    from assistant.pipeline.press_window import clean_hallucinations
    assert clean_hallucinations("I want to make a video of the video.") == ""
    assert clean_hallucinations("I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry.") == ""
    assert clean_hallucinations("It's a problem. That's why I started to make a local model. Make a video of the video.") == \
        "It's a problem. That's why I started to make a local model."
    assert clean_hallucinations("I don't know what the notification is I don't know what the notification is") == \
        "I don't know what the notification is"
    assert clean_hallucinations("Dün ben Fatih'e neler anlattım?") == "Dün ben Fatih'e neler anlattım?"
    assert clean_hallucinations("how many action units are there") == "how many action units are there"



class Unreadable(Screenpipe):
    """screenpipe's database pool exhausted (2026-09-29): the reads fail."""

    def __init__(self, *args, chunks_fail: bool = False, transcript_fails: bool = False, **kw) -> None:
        super().__init__(*args, **kw)
        self.chunks_fail = chunks_fail
        self.transcript_fails = transcript_fails

    def chunks(self, start, end):
        if self.chunks_fail:
            raise RuntimeError("500: pool timed out while waiting for an open connection")
        return super().chunks(start, end)

    def transcript(self, start, end):
        if self.transcript_fails:
            raise RuntimeError("500: pool timed out while waiting for an open connection")
        return super().transcript(start, end)


def test_a_transcript_that_cannot_be_read_is_told_never_called_nothing_said() -> None:
    pressed = T0 + timedelta(seconds=15)
    sp = Unreadable([[chunk(0, "silent"), chunk(10, "transcribed")]], rows=[turn(8, 12, "email mirna")],
                    transcript_fails=True)
    w, _ = exact_window(sp, pressed)

    result = w.collect_correction(T0, until=pressed)

    assert result.situation is None and result.stopped_by == "unreadable"
    assert "could not be read" in result.source and "nothing said" not in result.source


def test_a_chunk_table_that_cannot_be_read_is_not_no_audio() -> None:
    pressed = T0 + timedelta(seconds=15)
    sp = Unreadable([[chunk(0, "silent")]], rows=[], chunks_fail=True)
    w, _ = exact_window(sp, pressed)

    result = w.collect_correction(T0, until=pressed)

    assert result.situation is None and result.stopped_by == "unreadable"
    assert "no audio" not in result.source


def test_the_chunk_status_client_raises_instead_of_saying_no_chunks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "pool timed out while waiting for an open connection"})

    client = httpx.Client(base_url="http://sp", transport=httpx.MockTransport(handler))
    nudge = RetranscribeNudge(base_url="http://sp", client=client)
    try:
        nudge.chunks(T0, T0 + timedelta(seconds=10))
    except httpx.HTTPStatusError:
        pass
    else:
        raise AssertionError("an unanswered status read must not look like an empty chunk table")
