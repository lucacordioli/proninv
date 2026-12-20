"""Every poll must be its own /search cache key.

screenpipe caches a /search response for 60 s keyed on every parameter
(server.rs:553). While the cursor is stuck -- which is exactly what a
deferred transcription batch looks like -- `start_time` never moves, so
without an `end_time` that ticks, each poll repeats one key and screenpipe
serves a stale empty answer for up to a minute however fast we poll.
"""

from datetime import datetime, timedelta, timezone

import httpx

from turn_assembler.client import ScreenpipeClient


def _recording_client(seen: list[dict]) -> ScreenpipeClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"data": [], "pagination": {"total": 0}})

    c = ScreenpipeClient(base_url="http://127.0.0.1:3030")
    c._client = httpx.Client(
        base_url="http://127.0.0.1:3030", transport=httpx.MockTransport(handler)
    )
    return c


def test_audio_and_ocr_polls_send_end_time_at_second_precision() -> None:
    seen: list[dict] = []
    cursor = datetime(2026, 9, 22, 18, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 9, 22, 18, 5, 7, 123456, tzinfo=timezone.utc)
    with _recording_client(seen) as c:
        c.new_audio_rows(cursor, end_time=end)
        c.new_ocr_rows(cursor, end_time=end)

    assert len(seen) == 2
    for params in seen:
        # Truncated to the second: sub-second noise would make the key move
        # for the wrong reason and is not what defeats the cache.
        assert params["end_time"] == "2026-09-22T18:05:07+00:00"


def test_a_stuck_cursor_still_produces_a_new_key_each_poll() -> None:
    seen: list[dict] = []
    cursor = datetime(2026, 9, 22, 18, 0, 0, tzinfo=timezone.utc)
    base = datetime(2026, 9, 22, 18, 5, 0, tzinfo=timezone.utc)
    with _recording_client(seen) as c:
        for tick in range(3):
            c.new_audio_rows(cursor, end_time=base + timedelta(seconds=2 * tick))

    assert [p["start_time"] for p in seen] == [cursor.isoformat()] * 3
    assert len({p["end_time"] for p in seen}) == 3


def test_end_time_is_omitted_when_not_given() -> None:
    seen: list[dict] = []
    with _recording_client(seen) as c:
        c.new_audio_rows(datetime(2026, 9, 22, 18, 0, 0, tzinfo=timezone.utc))
    assert "end_time" not in seen[0]
