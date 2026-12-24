"""Ask screenpipe to transcribe a stretch of audio *now*.

The capture pipeline runs in batch mode: chunks are written to disk at
once, but whisper only sees them when the reconciliation sweep gets to
them, and the sweep deliberately leaves the last ten minutes alone
(`RECONCILIATION_FRESHNESS_DELAY_SECS`). That is the right trade for the
machine -- one merged long-form pass instead of a padded 30 s encoder
window per VAD segment -- and the wrong one for a press, which is asking
about the last few seconds.

So a press nudges: `POST /audio/retranscribe` over just the window it
cares about, with `only_pending` so chunks that already have a good
diarized transcription are left alone (without it the route flattens
them into a single row). The result is *persisted*, so it reaches the
card the ordinary way -- window-buffer picks it up, the forwarder posts
it, `GET /turns` returns it. Nothing here parses transcripts.

A failure is never an exception. Same rule the rest of this package
follows: a press must not break because capture is off, screenpipe is
restarting, or its whisper has not finished loading (it answers 503
until then).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


class RetranscribeNudge:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.base_url = base_url or os.environ.get("SCREENPIPE_BASE_URL", "http://127.0.0.1:3030")
        key = (api_key if api_key is not None else os.environ.get("SCREENPIPE_API_KEY", "")).strip()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        # 60 s, not 20 (2026-09-29): a minute of speech takes whisper longer
        # than 20 s, and a press that gave up asked again while screenpipe
        # was still on the first call -- six calls in two minutes, which took
        # every database connection. screenpipe now runs one at a time.
        self.timeout = timeout if timeout is not None else _env_float("ASSISTANT_NUDGE_TIMEOUT_SECONDS", 60.0)
        # The language a press listens for on the microphone (2026-09-28): the
        # person talks to the assistant in it, and whisper's auto-detection
        # took a Turkish name for Turkish and dropped "create a calendar
        # invite". Empty = auto, as the background sweep always is.
        # The languages the microphone is heard in: detection is restricted to
        # these (2026-09-29). "english" alone turned Turkish speech into
        # invented English ("I want to make a video of the video") that the
        # press then acted on.
        self.press_languages = [x.strip() for x in os.environ.get("ASSISTANT_PRESS_LANGUAGE", "english,turkish").split(",") if x.strip()]
        self._client = client or httpx.Client(base_url=self.base_url, timeout=self.timeout, headers=headers)
        # The study's remote participant (pipeline/voice_map.py, 2026-10-14):
        # set by the app; None everywhere else.
        self.voice = None

    def close(self) -> None:
        self._client.close()

    def flush(self) -> bool:
        """Ask screenpipe to cut every open audio segment now (`POST
        /audio/flush`, thesis route, 2026-09-29): the words said before a
        press are persisted at once instead of when their 10 s chunk would
        have closed. False when screenpipe cannot (an older build, capture
        off) -- the press then waits for the chunk as before."""
        try:
            response = self._client.post("/audio/flush")
            return response.status_code < 300
        except httpx.HTTPError as exc:
            logger.info("audio flush: %s: %s", self.base_url, exc)
            return False

    def chunks(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        """The chunks in [start, end] and their status (`pending`,
        `transcribed`, `silent`, `failed`), from `GET /audio/chunks`
        (2026-09-27). Raises when screenpipe does not answer (2026-09-29):
        an empty list here means "no chunk", and a failed read taken for
        that told the person there was no audio."""
        if end <= start:
            return []
        params = {"start": start.replace(microsecond=0).isoformat(), "end": end.replace(microsecond=0).isoformat()}
        try:
            response = self._client.get("/audio/chunks", params=params)
            response.raise_for_status()
            return list(response.json().get("chunks", []))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            logger.info("chunk status: %s: %s", self.base_url, exc)
            raise

    def transcript(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        """The audio rows of [start, end] straight from screenpipe's
        `GET /search` -- the source of truth, no chain in between -- as
        turns ({start_time, end_time, speaker_id, speaker_label, text}).
        Exact mode reads these once every chunk of the span is transcribed
        (2026-09-27). `[]` on failure, and the caller says so."""
        if end <= start:
            return []
        params = {
            "content_type": "audio", "limit": 200, "offset": 0,
            "start_time": start.replace(microsecond=0).isoformat(),
            "end_time": end.replace(microsecond=0).isoformat(),
        }
        response = self._client.get("/search", params=params)
        response.raise_for_status()
        turns: list[dict[str, Any]] = []
        for item in response.json().get("data", []):
            c = item.get("content") or {}
            ts = c.get("timestamp")
            if not ts:
                continue
            base = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            begin = base + timedelta(seconds=float(c.get("start_time") or 0.0))
            finish = base + timedelta(seconds=float(c.get("end_time") or c.get("start_time") or 0.0))
            speaker = c.get("speaker") if isinstance(c.get("speaker"), dict) else None
            turns.append({
                "start_time": begin.isoformat(), "end_time": max(begin, finish).isoformat(),
                "speaker_id": speaker.get("id") if speaker else None,
                "speaker_label": c.get("speaker_label") or (speaker.get("name") if speaker else None),
                "text": str(c.get("transcription") or c.get("text") or ""),
                "device_type": str(c.get("device_type") or "").lower(),
            })
        return self.voice.turns(turns) if self.voice is not None else turns

    def running_inputs(self) -> list[str]:
        """The microphones screenpipe is recording now (`GET /audio/device/status`).
        Screenpipe follows the Mac's default input by itself, so a session that
        switched the microphone off can still find the AirPods running
        (2026-10-14). [] on failure."""
        try:
            response = self._client.get("/audio/device/status")
            response.raise_for_status()
            rows = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("audio device status: %s", exc)
            return []
        return [str(d.get("name")) for d in rows if isinstance(d, dict) and d.get("is_running") and str(d.get("name", "")).endswith("(input)")]

    def running_devices(self) -> Optional[list[str]]:
        """Every device screenpipe is recording now, inputs and outputs
        (`GET /audio/device/status`); None when screenpipe did not answer
        (the experimenter's pause must not mistake silence for "stopped")."""
        try:
            response = self._client.get("/audio/device/status")
            response.raise_for_status()
            rows = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("audio device status: %s", exc)
            return None
        return [str(d.get("name")) for d in rows if isinstance(d, dict) and d.get("is_running")]

    def start_device(self, device_name: str) -> bool:
        """Start one capture device again (screenpipe `POST
        /audio/device/start`): the experimenter's resume (2026-10-20). True
        when screenpipe took it."""
        try:
            response = self._client.post("/audio/device/start", json={"device_name": device_name})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("audio device start %r failed: %s", device_name, exc)
            return False
        logger.info("audio device started: %s", device_name)
        return True

    def stop_device(self, device_name: str) -> bool:
        """Stop one capture device (screenpipe `POST /audio/device/stop`): the
        study's proactive block captures nothing after the call (2026-10-14).
        True when screenpipe took it."""
        try:
            response = self._client.post("/audio/device/stop", json={"device_name": device_name})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("audio device stop %r failed: %s", device_name, exc)
            return False
        logger.info("audio device stopped: %s", device_name)
        return True

    def screen(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        """The screen text of [start, end] from screenpipe's `GET /search`
        (content_type ocr): frames ({start_time, app_name, window_name,
        text}), oldest first. `[]` on failure. The proactive loop reads it
        beside the speech (2026-10-13: "use as much data as we can";
        a chat message on screen is a cue the microphone never carries)."""
        if end <= start:
            return []
        params = {
            "content_type": "ocr", "limit": 100, "offset": 0,
            "start_time": start.replace(microsecond=0).isoformat(),
            "end_time": end.replace(microsecond=0).isoformat(),
        }
        response = self._client.get("/search", params=params)
        response.raise_for_status()
        frames: list[dict[str, Any]] = []
        for item in response.json().get("data", []):
            c = item.get("content") or {}
            ts = c.get("timestamp")
            if not ts:
                continue
            frames.append({
                "start_time": datetime.fromisoformat(str(ts).replace("Z", "+00:00")).isoformat(),
                "app_name": str(c.get("app_name") or ""), "window_name": str(c.get("window_name") or ""),
                "text": str(c.get("text") or ""),
            })
        frames.sort(key=lambda f: f["start_time"])
        return frames

    def cover_press(self, start: datetime, end: datetime, timeout_seconds: Optional[float] = None) -> int:
        """`cover` for a press: the microphone in the press languages
        (detection restricted to them), the rest (system audio: a lecture, a
        call) on auto. One call when none is set. `timeout_seconds` for a
        span longer than a press's: a six-minute call takes whisper about a
        minute (2026-10-12), past the 60 s a press waits."""
        if self.voice is not None:
            # Remote participant: their voice is system audio, heard in the press
            # languages; the microphone is the experimenter and is not transcribed.
            return self.cover(start, end, device_is_input=False, languages=self.press_languages or None, timeout_seconds=timeout_seconds)
        if not self.press_languages:
            return self.cover(start, end, timeout_seconds=timeout_seconds)
        return (self.cover(start, end, device_is_input=True, languages=self.press_languages or None, timeout_seconds=timeout_seconds)
                + self.cover(start, end, device_is_input=False, timeout_seconds=timeout_seconds))

    def cover(self, start: datetime, end: datetime, device_is_input: Optional[bool] = None,
              languages: Optional[list[str]] = None, timeout_seconds: Optional[float] = None) -> int:
        """Transcribe the untranscribed chunks in [start, end]. Chunks
        processed, or 0 -- including on every failure."""
        if end <= start:
            return 0
        body: dict[str, Any] = {
            # Second precision: screenpipe parses these into chunk
            # timestamps, and sub-second noise buys nothing.
            "start": start.replace(microsecond=0).isoformat(),
            "end": end.replace(microsecond=0).isoformat(),
            "only_pending": True,
        }
        if device_is_input is not None:
            body["device_is_input"] = device_is_input
        if languages:
            body["languages"] = languages
        try:
            response = (self._client.post("/audio/retranscribe", json=body, timeout=timeout_seconds) if timeout_seconds
                        else self._client.post("/audio/retranscribe", json=body))
            response.raise_for_status()
            done = int(response.json().get("chunks_processed", 0))
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            logger.info("retranscribe nudge: %s: %s", self.base_url, exc)
            return 0
        # Always say what it did. This is a new mechanism on the path a
        # press depends on, and "nothing in the log" read the same way
        # whether it had transcribed nothing or never run at all.
        logger.info("retranscribe nudge: %d chunk(s) for %s..%s", done, body["start"], body["end"])
        return done
