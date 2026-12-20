from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import respx

from turn_assembler.assemble import run_once
from turn_assembler.client import ScreenpipeClient
from turn_assembler.cursor import CursorState
from turn_assembler.models import Modality

FIXTURES = Path(__file__).parent / "fixtures"
BASE_URL = "http://screenpipe.test"


def _load(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text())


def _envelope(rows: list[dict]) -> dict:
    return {"data": rows, "pagination": {"limit": 200, "offset": 0, "total": len(rows)}}


def _row_ts(row: dict) -> datetime:
    return datetime.fromisoformat(row["content"]["timestamp"].replace("Z", "+00:00"))


def _filter_by_time(rows: list[dict], params: dict) -> list[dict]:
    """Mimics screenpipe's real server-side start_time/end_time filtering
    (inclusive >=, inclusive <=), so the mock behaves like the actual API
    instead of unconditionally returning everything.
    """
    start = params.get("start_time")
    end = params.get("end_time")
    result = rows
    if start is not None:
        start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        result = [r for r in result if _row_ts(r) >= start_dt]
    if end is not None:
        end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
        result = [r for r in result if _row_ts(r) <= end_dt]
    return result


def _mock_router(route: respx.MockRouter, ocr_rows: list[dict], audio_rows: list[dict]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        content_type = params.get("content_type")
        if content_type == "audio":
            return httpx.Response(200, json=_envelope(_filter_by_time(audio_rows, params)))
        if content_type == "ocr":
            return httpx.Response(200, json=_envelope(_filter_by_time(ocr_rows, params)))
        return httpx.Response(400, json={"error": "unexpected content_type"})

    route.get("/search").mock(side_effect=handler)


@respx.mock
def test_run_once_orders_across_modalities_and_attaches_frame_ref() -> None:
    ocr_rows = _load("ocr_rows.json")
    audio_rows = _load("audio_rows.json")
    _mock_router(respx, ocr_rows, audio_rows)

    with ScreenpipeClient(base_url=BASE_URL) as client:
        turns, new_cursor = run_once(BASE_URL, CursorState(), client=client)

    assert [t.modality for t in turns] == [
        Modality.SCREEN,
        Modality.SPEECH,
        Modality.SCREEN,
    ]
    # ascending by start_time
    assert turns[0].start_time < turns[1].start_time < turns[2].start_time

    speech_turn = turns[1]
    assert speech_turn.speaker_label == "SPEAKER_00"
    assert speech_turn.transcript == "let's check the diarization output next"
    assert speech_turn.frame_ref == 101  # attached via nearest-frame lookup

    assert new_cursor.last_ocr_ts == datetime(2026, 8, 22, 10, 0, 4, tzinfo=timezone.utc)
    assert new_cursor.last_audio_ts == datetime(2026, 8, 22, 10, 0, 2, tzinfo=timezone.utc)
    assert new_cursor.seen_frame_ids_at_cursor == frozenset({103})
    assert new_cursor.seen_audio_keys_at_cursor == frozenset({("MacBook Pro", "2026-08-22T10:00:02Z")})


@respx.mock
def test_run_once_resume_skips_already_seen_boundary_rows() -> None:
    """Simulates the API's inclusive `start_time >=` semantics: re-polling
    with the previous cursor would return the same last row again. The
    cursor's dedup set must skip it rather than re-emit a duplicate turn.
    """
    ocr_rows = _load("ocr_rows.json")
    audio_rows = _load("audio_rows.json")
    _mock_router(respx, ocr_rows, audio_rows)

    cursor = CursorState(
        last_ocr_ts=datetime(2026, 8, 22, 10, 0, 4, tzinfo=timezone.utc),
        last_audio_ts=datetime(2026, 8, 22, 10, 0, 2, tzinfo=timezone.utc),
        seen_frame_ids_at_cursor=frozenset({103}),
        seen_audio_keys_at_cursor=frozenset({("MacBook Pro", "2026-08-22T10:00:02Z")}),
    )

    with ScreenpipeClient(base_url=BASE_URL) as client:
        turns, new_cursor = run_once(BASE_URL, cursor, client=client)

    assert turns == []
    assert new_cursor == cursor


@respx.mock
def test_run_once_picks_up_only_new_rows_after_cursor_advances() -> None:
    ocr_rows = _load("ocr_rows.json")
    _mock_router(respx, ocr_rows, audio_rows=[])

    # Cursor already past the first OCR row (101 @ 10:00:00).
    cursor = CursorState(
        last_ocr_ts=datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc),
        seen_frame_ids_at_cursor=frozenset({101}),
    )

    with ScreenpipeClient(base_url=BASE_URL) as client:
        turns, new_cursor = run_once(BASE_URL, cursor, client=client)

    assert len(turns) == 1
    assert turns[0].frame_ref == 103
    assert new_cursor.last_ocr_ts == datetime(2026, 8, 22, 10, 0, 4, tzinfo=timezone.utc)


@respx.mock
def test_segments_of_one_chunk_are_placed_at_their_offsets() -> None:
    """screenpipe returns one row per diarized segment, all with the chunk's
    `timestamp` and their own `start_time`/`end_time` offsets. A turn is
    placed at chunk time + offset, so the segments keep their order and
    spacing (a 60 s chunk is not sixty seconds of "the same moment")."""
    base = _load("audio_rows.json")[0]
    chunk = "2026-08-22T10:00:00Z"

    def seg(start: float, end: float, text: str, speaker: int) -> dict:
        row = json.loads(json.dumps(base))
        row["content"].update({"timestamp": chunk, "start_time": start, "end_time": end,
                               "transcription": text, "text": text, "speaker": {"id": speaker, "name": None}})
        return row

    audio_rows = [seg(38.0, 39.5, "bit for a second", 3), seg(2.0, 6.0, "process in terms of words", 2), seg(0.0, 2.0, "information that we can", 1)]
    _mock_router(respx, [], audio_rows)

    with ScreenpipeClient(base_url=BASE_URL) as client:
        turns, _ = run_once(BASE_URL, CursorState(), client=client)

    assert [t.transcript for t in turns] == ["information that we can", "process in terms of words", "bit for a second"]
    assert turns[0].start_time == datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)
    assert turns[1].start_time == datetime(2026, 8, 22, 10, 0, 2, tzinfo=timezone.utc)
    assert turns[1].end_time == datetime(2026, 8, 22, 10, 0, 6, tzinfo=timezone.utc)
    assert turns[2].start_time == datetime(2026, 8, 22, 10, 0, 38, tzinfo=timezone.utc)


@respx.mock
def test_backlog_is_drained_oldest_first_with_both_streams_on_one_clock() -> None:
    """A replayed course leaves thousands of rows behind the cursor. Screenpipe
    pages newest-first, so the client asks for the oldest page; and a page of
    frames spans minutes while a page of speech spans hours, so a round only
    emits what both streams have reached. Every row comes out exactly once,
    in time order across rounds."""
    ocr_base = _load("ocr_rows.json")[0]
    audio_base = _load("audio_rows.json")[0]
    t0 = datetime(2026, 2, 26, 8, 6, 0, tzinfo=timezone.utc)

    def ocr(i: int) -> dict:
        row = json.loads(json.dumps(ocr_base))
        row["content"].update({"frame_id": 1000 + i, "timestamp": (t0 + timedelta(seconds=10 * i)).isoformat(),
                               "text": f"slide {i // 30}"})
        return row

    def audio(i: int) -> dict:
        row = json.loads(json.dumps(audio_base))
        row["content"].update({"timestamp": (t0 + timedelta(seconds=60 * i)).isoformat(), "start_time": 0.0,
                               "end_time": 59.0, "transcription": f"chunk {i}", "text": f"chunk {i}",
                               "speaker": {"id": 7, "name": "Mirna Sartori"}})
        return row

    ocr_rows = [ocr(i) for i in range(500)]      # 83 min of frames
    audio_rows = [audio(i) for i in range(300)]  # 5 h of speech: runs far ahead of the frames

    def paged(rows: list[dict], params: dict) -> dict:
        hits = sorted(_filter_by_time(rows, params), key=_row_ts, reverse=True)
        limit, offset = int(params.get("limit", 200)), int(params.get("offset", 0))
        return {"data": hits[offset:offset + limit], "pagination": {"limit": limit, "offset": offset, "total": len(hits)}}

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        rows = audio_rows if params.get("content_type") == "audio" else ocr_rows
        return httpx.Response(200, json=paged(rows, params))

    respx.get("/search").mock(side_effect=handler)

    emitted: list = []
    cursor = CursorState()
    with ScreenpipeClient(base_url=BASE_URL) as client:
        for _ in range(60):
            turns, cursor = run_once(BASE_URL, cursor, client=client, limit=200)
            if not turns:
                break
            emitted.extend(turns)

    starts = [t.start_time for t in emitted]
    assert starts == sorted(starts), "rows of a later round came out before rows of an earlier one"
    frames = [t.frame_ref for t in emitted if t.modality == Modality.SCREEN]
    assert sorted(frames) == [1000 + i for i in range(500)] and len(frames) == 500
    speech = [t.transcript for t in emitted if t.modality == Modality.SPEECH]
    assert len(speech) == 300 and len(set(speech)) == 300
