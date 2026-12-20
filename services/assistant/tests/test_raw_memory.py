"""RawMemoryClient: screenpipe asked one word at a time plus the recent
window, cache-busting timestamps, and failures that never break a press."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import respx

from assistant.models import MemoryQuery
from assistant.pipeline.raw_memory import RawMemoryClient

BASE = "http://sp:3030"
NOW = datetime(2026, 9, 21, 13, 40, 0, 123456, tzinfo=timezone.utc)


def item_ocr(frame_id, text, minutes_ago, app="Asphalt 8"):
    ts = (NOW - timedelta(minutes=minutes_ago)).isoformat()
    return {"type": "OCR", "content": {"frame_id": frame_id, "text": text, "timestamp": ts, "app_name": app, "window_name": app}}


def item_audio(chunk_id, text, minutes_ago, label="Mirna"):
    ts = (NOW - timedelta(minutes=minutes_ago)).isoformat()
    return {"type": "Audio", "content": {"chunk_id": chunk_id, "transcription": text, "timestamp": ts, "start_time": 0.0, "end_time": 3.0, "speaker_label": label, "device_type": "Output"}}


def client(**kw):
    return RawMemoryClient(base_url=BASE, api_key="k3y", now=lambda: NOW, timeout=1.0, **kw)


@respx.mock
def test_one_call_per_keyword_plus_the_window_with_a_bearer_and_second_precision_times() -> None:
    route = respx.get(f"{BASE}/search").mock(return_value=httpx.Response(200, json={"data": [], "pagination": {}}))

    out = client().search(MemoryQuery(text="the racing game", keywords=["asphalt", "racing", "game"]))

    assert out == [] and route.call_count == 5, "the window twice (audio, screen; 2026-10-13) and one call per keyword"
    reqs = [c.request for c in route.calls]
    assert sorted(r.url.params["content_type"] for r in reqs[:2]) == ["audio", "ocr"]
    assert all(r.headers["authorization"] == "Bearer k3y" for r in reqs)
    qs = sorted(r.url.params.get("q", "") for r in reqs)
    assert qs == ["", "", "asphalt", "game", "racing"]
    windows = [r for r in reqs if "q" not in r.url.params]
    assert sorted(w.url.params["content_type"] for w in windows) == ["audio", "ocr"]
    for window in windows:
        assert window.url.params["start_time"] == (NOW - timedelta(minutes=20)).replace(microsecond=0).isoformat()
        assert window.url.params["end_time"] == NOW.replace(microsecond=0).isoformat()
        assert window.url.params["limit"] == "100"
    kw = next(r for r in reqs if r.url.params.get("q") == "asphalt")
    assert kw.url.params["limit"] == "50" and kw.url.params["start_time"] == (NOW - timedelta(hours=24)).replace(microsecond=0).isoformat()


@respx.mock
def test_rows_from_both_kinds_of_call_are_united_deduped_and_flagged() -> None:
    def answer(request):
        q = request.url.params.get("q")
        if q is None:
            return httpx.Response(200, json={"data": [item_ocr(1, "Asphalt 8 Gauntlet beat your rival's ghost", 5), item_audio(9, "the deadline is next friday at noon", 2)]})
        if q == "asphalt":
            return httpx.Response(200, json={"data": [item_ocr(1, "Asphalt 8 Gauntlet beat your rival's ghost", 5), item_ocr(2, "Asphalt 8 legends season challenge rewards", 300)]})
        return httpx.Response(200, json={"data": []})
    respx.get(f"{BASE}/search").mock(side_effect=answer)

    c = client()
    out = c.search(MemoryQuery(text="the asphalt game", keywords=["asphalt", "game"]))

    ids = [x["id"] for x in out]
    assert ids.count("sp:ocr:1") == 1 and "sp:ocr:2" in ids and "sp:audio:9:0.0" in ids
    recent = next(x for x in out if x["id"] == "sp:ocr:1")
    assert recent["in_recent_window"] is True and recent["keyword_hits"] == 1
    old = next(x for x in out if x["id"] == "sp:ocr:2")
    assert old["in_recent_window"] is False
    assert c.last_stats["ocr"] == 2 and c.last_stats["audio"] == 1 and c.last_stats["failed_calls"] == 0


@respx.mock
def test_a_failed_call_is_empty_for_that_call_only_and_everything_failing_is_an_empty_list() -> None:
    def answer(request):
        if request.url.params.get("q") == "game":
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"data": [item_ocr(1, "Asphalt 8 Gauntlet beat your rival's ghost", 5)]})
    respx.get(f"{BASE}/search").mock(side_effect=answer)
    c = client()
    assert [x["id"] for x in c.search(MemoryQuery(text="x", keywords=["game"]))] == ["sp:ocr:1"]
    assert c.last_stats["failed_calls"] == 1

    respx.get(f"{BASE}/search").mock(return_value=httpx.Response(500))
    assert client().search(MemoryQuery(text="x", keywords=["game"])) == []


@respx.mock
def test_the_turns_feed_fills_the_window_when_screenpipe_does_not_answer() -> None:
    respx.get(f"{BASE}/search").mock(side_effect=httpx.ConnectError("off"))

    class Feed:
        def __init__(self):
            self.asked = []

        def since(self, when):
            self.asked.append(when)
            return [{"event_id": "e1", "start_time": (NOW - timedelta(minutes=1)).isoformat(), "end_time": (NOW - timedelta(seconds=55)).isoformat(), "speaker_id": 1, "speaker_label": "Mirna", "text": "the deadline is friday"}]

    feed = Feed()
    c = client(turns=feed)
    out = c.search(MemoryQuery(text="deadline", keywords=["deadline"]))
    assert [x["id"] for x in out] == ["mem:turn:e1"] and out[0]["in_recent_window"] is True
    assert feed.asked == [NOW - timedelta(minutes=20)] and c.last_stats["turns_fallback"] is True


@respx.mock
def test_nothing_captured_after_the_press_is_an_answer() -> None:
    respx.get(f"{BASE}/search").mock(return_value=httpx.Response(200, json={"data": [
        item_audio(1, "what did she say about the deadline", -1), item_audio(2, "the deadline is next friday", 2)]}))
    out = client().search(MemoryQuery(text="deadline", not_after=NOW))
    assert [x["id"] for x in out] == ["sp:audio:2:0.0"]


@respx.mock
def test_at_most_max_keywords_are_asked() -> None:
    route = respx.get(f"{BASE}/search").mock(return_value=httpx.Response(200, json={"data": []}))
    client(max_keywords=2).search(MemoryQuery(text="x", keywords=["a", "b", "c", "d"]))
    assert route.call_count == 4   # the two window calls and two keywords


@respx.mock
def test_screenpipe_down_is_one_warning_per_press_not_one_per_call(caplog) -> None:
    """With capture off every press wrote six identical "connection refused"
    warnings (2026-09-27). The calls run concurrently; the summary comes
    after them, once, and says how many failed."""
    import logging
    respx.get(f"{BASE}/search").mock(side_effect=httpx.ConnectError("Connection refused"))
    c = client()
    with caplog.at_level(logging.DEBUG, logger="assistant.pipeline.raw_memory"):
        assert c.search(MemoryQuery(text="x", keywords=["game", "ghost", "asphalt"])) == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "RawMemoryClient" in r.message]
    assert len(warnings) == 1, [r.message for r in warnings]
    assert "5 of 5" in warnings[0].message and "capture off?" in warnings[0].message
    assert sum(1 for r in caplog.records if r.levelno == logging.DEBUG and "failed against" in r.message) == 5, "the detail is still there at DEBUG"


@respx.mock
def test_rows_outside_the_requested_window_are_reported_once(caplog) -> None:
    """A /search that ignores start_time/end_time is a server not honouring
    the request (screenpipe once served a cached page for a minute)."""
    import logging
    from assistant.pipeline.raw_memory import RawMemoryClient
    RawMemoryClient._window_warned = False
    old = item_ocr(9, "a frame from last week", 60 * 24 * 7)
    respx.get(f"{BASE}/search").mock(return_value=httpx.Response(200, json={"data": [old], "pagination": {}}))
    c = client()
    with caplog.at_level(logging.WARNING, logger="assistant.pipeline.raw_memory"):
        c.search(MemoryQuery(text="x", keywords=["frame"]))
        c.search(MemoryQuery(text="x", keywords=["frame"]))
    warnings = [r.message for r in caplog.records if "outside the requested window" in r.message]
    assert len(warnings) == 1 and "not honouring" in warnings[0]
    RawMemoryClient._window_warned = False


def test_the_persons_own_words_of_this_moment_are_not_evidence() -> None:
    """2026-09-28: the top hit was "said by you at 15:27", the question itself."""
    import httpx as _httpx
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    from assistant.models import MemoryQuery
    from assistant.pipeline.raw_memory import RawMemoryClient
    now = _dt(2026, 9, 28, 12, 30, tzinfo=_tz.utc)

    def row(ago, text, device):
        return {"type": "Audio", "content": {"chunk_id": abs(hash(text)) % 10**6, "transcription": text, "text": text,
                "timestamp": (now - _td(seconds=ago)).isoformat(), "start_time": 0.0, "end_time": 8.0,
                "device_name": "mic" if device == "Input" else "System Audio", "device_type": device}}

    rows = [row(20, "okay add one more bullet about bandwidth and write 32", "Input"),
            row(40, "the bandwidth of speech is about 39 bits per second", "Output"),
            row(3600, "remember the bandwidth numbers for the exam", "Input")]
    client = _httpx.Client(base_url="http://sp", transport=_httpx.MockTransport(lambda r: _httpx.Response(200, json={"data": rows})))
    raw = RawMemoryClient(client=client, now=lambda: now)
    got = raw.search(MemoryQuery(text="bandwidth", keywords=["bandwidth"], not_after=now, exclude_own_since=now - _td(seconds=60)))
    texts = " ".join(c["text"] for c in got)
    assert "add one more bullet" not in texts, "the question itself is not evidence"
    assert "39 bits" in texts, "what was heard in the moment stays"
    assert "remember the bandwidth numbers" in texts, "the person's earlier words stay"
