"""Thin HTTP client for screenpipe's (unmodified) /search API.

Response shape, confirmed from capture/screenpipe/crates/screenpipe-engine/
src/routes/{search,content}.rs:

    GET /search -> {"data": [{"type": "OCR"|"Audio"|..., "content": {...}}],
                    "pagination": {...}}

`ContentItem` is adjacently tagged (`#[serde(tag = "type", content =
"content")]`), so each row is `{"type": ..., "content": ...}` rather than
`{"OCR": {...}}`. Field names below match `OCRContent`/`AudioContent` in
routes/content.rs exactly.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Optional

import httpx

# How many rows one /search asks for, and how long to wait. Both are
# deployment settings, not facts about screenpipe: a busy desktop
# produces more rows per poll interval than a quiet one, and the poll
# loop is only correct while a single page covers one interval's output.
DEFAULT_SEARCH_LIMIT = int(os.environ.get("SCREENPIPE_SEARCH_LIMIT", "") or 200)
DEFAULT_TIMEOUT_SECONDS = float(os.environ.get("SCREENPIPE_TIMEOUT_SECONDS", "") or 10.0)

logger = logging.getLogger(__name__)


class ScreenpipeClient:
    def __init__(
        self,
        base_url: str = "http://localhost:3030",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        # screenpipe (0.4.15+) wants `Authorization: Bearer <key>` on every
        # call, localhost included; the key is whatever SCREENPIPE_API_KEY it
        # was started with (proninv mints one per install).
        headers = {}
        if key := os.environ.get("SCREENPIPE_API_KEY", "").strip():
            headers["Authorization"] = f"Bearer {key}"
        self.base_url = base_url
        self._client = httpx.Client(base_url=base_url, timeout=timeout, headers=headers)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ScreenpipeClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _search(
        self,
        content_type: str,
        start_time: Optional[datetime],
        end_time: Optional[datetime] = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
        app_name: Optional[str] = None,
        window_name: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "content_type": content_type,
            "limit": limit,
            "offset": 0,
        }
        if start_time is not None:
            params["start_time"] = start_time.isoformat()
        if end_time is not None:
            # Second precision, deliberately: screenpipe caches a /search
            # response for 60 s keyed on every parameter (server.rs:553).
            # While the cursor is stuck -- exactly what a deferred batch
            # looks like -- start_time never moves, so without an end_time
            # that ticks, every poll repeats one cache key and a stale empty
            # answer is served for up to a minute however fast we poll
            # (2026-09-22). The raw-memory client already does this
            # (assistant/pipeline/raw_memory.py); this one never got it.
            params["end_time"] = end_time.isoformat(timespec="seconds")
        if app_name is not None:
            params["app_name"] = app_name
        if window_name is not None:
            params["window_name"] = window_name

        resp = self._client.get("/search", params=params)
        resp.raise_for_status()
        body = resp.json()
        # Screenpipe's /search returns the newest rows first and ignores its
        # `order` parameter on this route. The cursor advances to the newest
        # timestamp of the page it gets, so a backlog larger than one page (a
        # replayed course: thousands of rows) would lose everything but its
        # last page. Take the OLDEST page of the backlog instead: it sits at
        # offset total - limit.
        total = int((body.get("pagination") or {}).get("total") or 0)
        if total > limit:
            params["offset"] = total - limit
            resp = self._client.get("/search", params=params)
            resp.raise_for_status()
            body = resp.json()
        return body["data"]

    def new_ocr_rows(
        self,
        start_time: Optional[datetime],
        limit: int = DEFAULT_SEARCH_LIMIT,
        end_time: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        """Rows are `{"type": "OCR", "content": OCRContent}`, ascending by timestamp."""
        rows = self._search("ocr", start_time, end_time=end_time, limit=limit)
        return [r["content"] for r in rows if r.get("type") == "OCR"]

    def new_audio_rows(
        self,
        start_time: Optional[datetime],
        limit: int = DEFAULT_SEARCH_LIMIT,
        end_time: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        """Rows are `{"type": "Audio", "content": AudioContent}`, ascending by timestamp."""
        rows = self._search("audio", start_time, end_time=end_time, limit=limit)
        return [r["content"] for r in rows if r.get("type") == "Audio"]

    def retranscribe(
        self,
        start: datetime,
        end: datetime,
        only_pending: bool = True,
        device_is_input: Optional[bool] = None,
    ) -> int:
        """Transcribe the untranscribed chunks in [start, end] now.

        Capture runs in batch mode: chunks land on disk immediately but
        whisper only sees them when screenpipe's sweep gets to them, and
        the sweep leaves the last ten minutes alone. That keeps the
        machine cool and leaves raw memory blind to the recent past
        during a long session, so the buffer pays for a bounded slice of
        it on a cadence (2026-09-22).

        `only_pending` is not optional in spirit: without it screenpipe
        re-transcribes chunks that already have a good diarized
        transcription and flattens them into one row.

        Chunks processed, or 0 -- including on every failure. A capture
        buffer must not die because screenpipe is restarting or its
        whisper has not loaded yet (it answers 503 until then).
        """
        if end <= start:
            return 0
        body: dict[str, Any] = {
            "start": start.replace(microsecond=0).isoformat(),
            "end": end.replace(microsecond=0).isoformat(),
            "only_pending": only_pending,
        }
        if device_is_input is not None:
            body["device_is_input"] = device_is_input
        try:
            resp = self._client.post("/audio/retranscribe", json=body)
            resp.raise_for_status()
            return int(resp.json().get("chunks_processed", 0))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            logger.info("retranscribe: %s: %s", self.base_url, exc)
            return 0

    def nearest_frame_id(self, around: datetime, window_seconds: float = 5.0) -> Optional[int]:
        """Best-effort frame_ref for a speech turn: closest OCR frame within
        `window_seconds` of `around`. Costs one extra request per speech
        turn; screenpipe has no direct "nearest frame by timestamp" route,
        so this composes the existing /search endpoint instead of adding
        anything to the vendored crate.
        """
        from datetime import timedelta

        start = around - timedelta(seconds=window_seconds)
        end = around + timedelta(seconds=window_seconds)
        rows = self._search("ocr", start, end_time=end, limit=50)
        candidates = [r["content"] for r in rows if r.get("type") == "OCR"]
        if not candidates:
            return None

        def _distance(row: dict[str, Any]) -> float:
            ts = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            return abs((ts - around).total_seconds())

        closest = min(candidates, key=_distance)
        return closest.get("frame_id")
