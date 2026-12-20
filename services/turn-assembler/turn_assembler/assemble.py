"""The Turn assembler's core entry point.

`run_once` takes an explicit cursor in and returns (turns, new_cursor)
out — no hidden global state, which is exactly what let the loop around
it live somewhere else: services/window-buffer/window_buffer/daemon.py's
`run_forever()` calls this on an interval, feeds each batch into its own
window/situation tracking, and persists the cursor. This module stays a
one-shot call on purpose — the loop is a window-buffer concern, not a
turn_assembler one.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .client import DEFAULT_SEARCH_LIMIT, ScreenpipeClient
from .cursor import CursorState
from .models import Modality, ScreenTurn, SpeechTurn, Turn, turn_sort_key


def _parse_ts(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _ocr_row_to_turn(row: dict) -> tuple[ScreenTurn, int]:
    ts = _parse_ts(row["timestamp"])
    turn = ScreenTurn(
        device_name=row["device_name"],
        start_time=ts,
        end_time=ts,
        frame_ref=row.get("frame_id"),
        text=row["text"],
        app_name=row["app_name"],
        window_name=row["window_name"],
        text_source=row.get("text_source"),
        browser_url=row.get("browser_url"),
        focused=row.get("focused"),
    )
    return turn, row["frame_id"]


def _audio_row_to_turn(row: dict, client: ScreenpipeClient) -> tuple[SpeechTurn, tuple[str, str]]:
    # AudioContent carries an absolute `timestamp` (the capture time of the
    # audio chunk) and relative `start_time`/`end_time` floats: the segment's
    # offsets within that chunk (seen in screenpipe's own rows, 2026-09-12:
    # one 60 s chunk holds a dozen segments at 0.0-2.0, 2.0-6.0, ...). The
    # turn is placed at chunk time + offset, so segments of one chunk keep
    # their order and their real spacing -- the lecture segmenter cuts on
    # slide changes between them, and a card cites the right moment.
    chunk_ts = _parse_ts(row["timestamp"])
    ts = chunk_ts + timedelta(seconds=float(row.get("start_time") or 0.0))
    end_ts = chunk_ts + timedelta(seconds=float(row.get("end_time") or row.get("start_time") or 0.0))
    frame_ref = client.nearest_frame_id(ts)
    speaker = row.get("speaker") or {}
    device_type = row.get("device_type")
    turn = SpeechTurn(
        device_name=row["device_name"],
        device_type=str(device_type).lower() if device_type is not None else None,
        start_time=ts,
        end_time=max(end_ts, ts),
        frame_ref=frame_ref,
        speaker_id=speaker.get("id"),
        speaker_label=row.get("speaker_label"),
        speaker_name=speaker.get("name") or None,
        speaker_source=row.get("speaker_source"),
        speaker_provisional=bool(row.get("speaker_provisional", False)),
        transcript=row["transcription"],
        diarization_confidence=row.get("speaker_confidence"),
        provider=row.get("provider"),
        model=row.get("model"),
        engine=row.get("transcription_engine"),
        meeting_id=row.get("meeting_id"),
    )
    dedup_key = (row["device_name"], row["timestamp"])
    return turn, dedup_key


def _row_ts(row: dict) -> datetime:
    return _parse_ts(row["timestamp"])


def _align_streams(ocr_rows: list[dict], audio_rows: list[dict], limit: int) -> tuple[list[dict], list[dict]]:
    """Keep the two streams on the same clock through a backlog.

    Live, both cursors sit near "now" and a page holds a few rows. Draining
    a replayed course, a page of frames spans half an hour while a page of
    speech rows spans two lectures, so speech ran a lecture ahead of its
    slides and the segmenter downstream paired them wrong. A full page
    means its stream has more rows past its last timestamp; nothing from
    the other stream beyond that timestamp is emitted in this round.
    """
    bound: datetime | None = None
    for rows in (ocr_rows, audio_rows):
        if len(rows) >= limit and rows:
            last = max(_row_ts(r) for r in rows)
            bound = last if bound is None or last < bound else bound
    if bound is None:
        return ocr_rows, audio_rows
    return (
        [r for r in ocr_rows if _row_ts(r) <= bound],
        [r for r in audio_rows if _row_ts(r) <= bound],
    )


def run_once(
    base_url: str,
    cursor: CursorState,
    client: ScreenpipeClient | None = None,
    limit: int = DEFAULT_SEARCH_LIMIT,
) -> tuple[list[Turn], CursorState]:
    """Fetch everything new since `cursor`, return (ordered turns, new cursor).

    Safe to call repeatedly: rows already emitted at the exact cursor
    timestamp are skipped via the cursor's dedup sets.
    """
    owns_client = client is None
    client = client or ScreenpipeClient(base_url=base_url)
    try:
        # `now` closes every window so each poll is its own cache key --
        # see the note in client._search (2026-09-22). It must be read once
        # and shared, or the two calls could straddle a second boundary and
        # disagree about where "now" is.
        now = datetime.now(timezone.utc)
        ocr_rows = client.new_ocr_rows(cursor.last_ocr_ts, limit=limit, end_time=now)
        audio_rows = client.new_audio_rows(cursor.last_audio_ts, limit=limit, end_time=now)
        ocr_rows, audio_rows = _align_streams(ocr_rows, audio_rows, limit)

        screen_turns: list[ScreenTurn] = []
        max_ocr_ts = cursor.last_ocr_ts
        seen_frame_ids = cursor.seen_frame_ids_at_cursor
        new_seen_frame_ids: set[int] = set()

        for row in ocr_rows:
            turn, frame_id = _ocr_row_to_turn(row)
            if turn.start_time == cursor.last_ocr_ts and frame_id in seen_frame_ids:
                continue
            screen_turns.append(turn)
            if turn.start_time > max_ocr_ts:
                max_ocr_ts = turn.start_time
                new_seen_frame_ids = {frame_id}
            elif turn.start_time == max_ocr_ts:
                new_seen_frame_ids.add(frame_id)

        speech_turns: list[SpeechTurn] = []
        max_audio_ts = cursor.last_audio_ts
        seen_audio_keys = cursor.seen_audio_keys_at_cursor
        new_seen_audio_keys: set[tuple[str, str]] = set()

        for row in audio_rows:
            turn, key = _audio_row_to_turn(row, client)
            if turn.start_time == cursor.last_audio_ts and key in seen_audio_keys:
                continue
            speech_turns.append(turn)
            if turn.start_time > max_audio_ts:
                max_audio_ts = turn.start_time
                new_seen_audio_keys = {key}
            elif turn.start_time == max_audio_ts:
                new_seen_audio_keys.add(key)

        merged: list[Turn] = sorted(screen_turns + speech_turns, key=turn_sort_key)

        new_cursor = CursorState(
            last_ocr_ts=max_ocr_ts,
            last_audio_ts=max_audio_ts,
            seen_frame_ids_at_cursor=frozenset(new_seen_frame_ids or seen_frame_ids),
            seen_audio_keys_at_cursor=frozenset(new_seen_audio_keys or seen_audio_keys),
        )
        return merged, new_cursor
    finally:
        if owns_client:
            client.close()


__all__ = ["run_once", "Modality"]
