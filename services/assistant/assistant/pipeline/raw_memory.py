"""The raw store: screenpipe's own database, asked at press time.

The wiki is written from these same captures, but later and rarely; the
raw store is fresh to the minute and free, and it is where "what was that
game I was playing" and "what did she just say" live. This client asks
screenpipe's `GET /search` (127.0.0.1:3030, bearer token) for two things
at once and unions them:

  * the recent window -- everything captured in the last `recent_minutes`,
    no query text (an empty `q` is a plain time-range scan);
  * one call per keyword over the last `lookback_hours` -- screenpipe's
    FTS5 layer double-quotes every whitespace token and ANDs them, so a
    sentence matches nothing and OR cannot be expressed; single words can.

`end_time` is sent at second precision so screenpipe's 60 s response
cache (keyed by every parameter) never serves a stale window. A failed
call is an empty list for that call, never an exception: a press must not
break because capture is off. When the window call fails and a turns feed
is given, memory-api's `/turns` (the speech the capture chain already
delivered) fills the window instead.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Protocol

import httpx

from ..models import MemoryQuery
from .raw_rows import dedupe_ocr, group_audio, keyword_hits, parse_ts, row_to_claim, turn_to_claim

logger = logging.getLogger(__name__)


class TurnFeed(Protocol):
    def since(self, when: datetime) -> list[dict[str, Any]]: ...


class RawSearch(Protocol):
    def search(self, query: MemoryQuery) -> list[dict]: ...


LEAK_SECONDS = 20.0


def without_leakage(claims: list[dict]) -> list[dict]:
    """The raw rows without the microphone's copy of the speakers: a speech
    row from the microphone that says what a system-audio row says within
    LEAK_SECONDS is the laptop hearing itself, and twice the same chunk took
    both raw slots from the call's decision line (2026-10-13). The
    system-audio row stays; the copy goes."""
    outputs = [c for c in claims if c.get("kind") == "speech" and c.get("device_type") == "output"]
    kept: list[dict] = []
    for c in claims:
        if c.get("kind") == "speech" and c.get("device_type") == "input":
            at = parse_ts(c.get("timestamp"))
            if at is not None and any(
                    (o_at := parse_ts(o.get("timestamp"))) is not None and abs((at - o_at).total_seconds()) <= LEAK_SECONDS
                    and same_words(str(c.get("text") or ""), str(o.get("text") or ""), 0.5) for o in outputs):
                continue
        kept.append(c)
    return kept


def same_words(a: str, b: str, floor: float = 0.6) -> bool:
    """Two utterances that are the same request as speech recognition wrote
    them twice: three in five of their words shared (Jaccard). Pure."""
    wa = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    wb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not wa or not wb:
        return False
    return len(wa & wb) / len(wa | wb) >= floor


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


class RawMemoryClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        recent_minutes: Optional[float] = None,
        keyword_limit: Optional[int] = None,
        window_limit: Optional[int] = None,
        max_keywords: Optional[int] = None,
        lookback_hours: float = 24.0,
        client: Optional[httpx.Client] = None,
        turns: Optional[TurnFeed] = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.base_url = base_url or os.environ.get("SCREENPIPE_BASE_URL", "http://127.0.0.1:3030")
        key = (api_key if api_key is not None else os.environ.get("SCREENPIPE_API_KEY", "")).strip()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.timeout = timeout if timeout is not None else _env_float("ASSISTANT_RAW_TIMEOUT_SECONDS", 3.0)
        self.recent_minutes = recent_minutes if recent_minutes is not None else _env_float("ASSISTANT_RAW_RECENT_MINUTES", 20.0)
        self.keyword_limit = keyword_limit if keyword_limit is not None else int(_env_float("ASSISTANT_RAW_KEYWORD_LIMIT", 50))
        self.window_limit = window_limit if window_limit is not None else int(_env_float("ASSISTANT_RAW_WINDOW_LIMIT", 100))
        self.max_keywords = max_keywords if max_keywords is not None else int(_env_float("ASSISTANT_RAW_MAX_KEYWORDS", 4))
        self.lookback_hours = lookback_hours
        self.turns = turns
        self._now = now
        self._client = client or httpx.Client(base_url=self.base_url, timeout=self.timeout, headers=headers)
        self.last_stats: dict[str, Any] = {}
        self.voice = None   # the study's remote participant (pipeline/voice_map.py); set by the app

    _errors: list[str] = []

    def close(self) -> None:
        self._client.close()

    # -- one call ---------------------------------------------------------

    def _params(self, q: Optional[str], start: datetime, end: datetime, limit: int, content_type: str = "all") -> dict[str, Any]:
        params: dict[str, Any] = {
            "content_type": content_type,
            "limit": limit,
            "offset": 0,
            "start_time": start.replace(microsecond=0).isoformat(),
            "end_time": end.replace(microsecond=0).isoformat(),
        }
        if q:
            params["q"] = q
        return params

    def _call(self, params: dict[str, Any]) -> Optional[list[dict]]:
        """The items of one `/search`, or None when the call failed (as
        opposed to an empty answer, which is a list)."""
        try:
            response = self._client.get("/search", params=params)
            response.raise_for_status()
            data = response.json().get("data")
            rows = list(data) if isinstance(data, list) else []
            self._check_window(params, rows)
            return rows
        except (httpx.HTTPError, ValueError) as exc:
            # One line per PRESS, not per call (2026-09-27): with capture off
            # every press wrote six identical "connection refused" warnings.
            # The calls run concurrently, so `search` sums them up afterwards.
            self._errors.append(f"{params.get('q') or '(window)'}: {type(exc).__name__}: {str(exc)[:80]}")
            logger.debug("RawMemoryClient: /search %s failed against %s: %s", params.get("q", "(window)"), self.base_url, exc)
            return None

    _window_warned = False

    def _check_window(self, params: dict[str, Any], rows: list[dict]) -> None:
        """The reply is checked against what was asked (AGENTS.md): a
        /search that returns rows outside the requested time range is a
        server ignoring its parameters (screenpipe once served a cached
        page for a minute whatever the query said). Once per process."""
        if RawMemoryClient._window_warned or not rows:
            return
        try:
            lo = datetime.fromisoformat(str(params["start_time"]).replace("Z", "+00:00"))
            hi = datetime.fromisoformat(str(params["end_time"]).replace("Z", "+00:00")) + timedelta(seconds=1)
        except (KeyError, ValueError):
            return
        outside = 0
        for row in rows:
            ts = parse_ts((row.get("content") or {}).get("timestamp"))
            if ts is not None and not (lo <= ts <= hi):
                outside += 1
        if outside:
            RawMemoryClient._window_warned = True
            logger.warning("RawMemoryClient: %d of %d rows from /search lie outside the requested window (%s..%s) -- "
                           "screenpipe is not honouring start_time/end_time", outside, len(rows), params["start_time"], params["end_time"])

    # -- the search -------------------------------------------------------

    def search(self, query: MemoryQuery) -> list[dict]:
        now = self._now()
        end = now.replace(microsecond=0)
        keywords = [k for k in (query.keywords or []) if k][: self.max_keywords]
        # The window is asked for per content type (2026-10-13): one call for
        # everything, newest first, let the screen's frames fill the 400 rows
        # on a busy screen, and the call's audio fell out of the window (4
        # audio rows of 35 minutes). Speech and screen each get the window.
        calls: list[tuple[str, dict[str, Any]]] = [
            ("(window)", self._params(None, now - timedelta(minutes=self.recent_minutes), end, self.window_limit, "audio")),
            ("(window)", self._params(None, now - timedelta(minutes=self.recent_minutes), end, self.window_limit, "ocr")),
        ]
        for kw in keywords:
            calls.append((kw, self._params(kw, now - timedelta(hours=self.lookback_hours), end, self.keyword_limit)))

        self._errors = []
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            answers = list(pool.map(lambda c: self._call(c[1]), calls))
        if self._errors:
            logger.warning("RawMemoryClient: %d of %d /search calls failed against %s (%s)%s",
                           len(self._errors), len(calls), self.base_url, self._errors[0],
                           " -- capture off?" if len(self._errors) == len(calls) else "")

        window_failed = answers[0] is None and answers[1] is None
        by_id: dict[str, dict] = {}
        counts = {"ocr": 0, "audio": 0, "window_rows": 0, "keyword_rows": 0, "failed_calls": sum(1 for a in answers if a is None)}
        for (label, _), items in zip(calls, answers):
            for item in items or []:
                claim = row_to_claim(item, keywords=keywords)
                if claim is None:
                    continue
                claim["in_recent_window"] = label == "(window)"
                if label == "(window)":
                    counts["window_rows"] += 1
                else:
                    counts["keyword_rows"] += 1
                had = by_id.get(claim["id"])
                if had is None:
                    by_id[claim["id"]] = claim
                else:
                    had["in_recent_window"] = had["in_recent_window"] or claim["in_recent_window"]

        turns_used = False
        if window_failed and self.turns is not None:
            try:
                for turn in self.turns.since(now - timedelta(minutes=self.recent_minutes)):
                    claim = turn_to_claim(turn, keywords=keywords)
                    if claim is not None and claim["id"] not in by_id:
                        claim["in_recent_window"] = True
                        by_id[claim["id"]] = claim
                        turns_used = True
            except Exception as exc:  # the feed is a fallback; it must not fail the press
                logger.warning("RawMemoryClient: turns fallback failed: %s", exc)

        claims = list(by_id.values())
        if self.voice is not None:
            # the study's remote participant (pipeline/voice_map.py)
            claims = self.voice.claims(claims)
        claims = without_leakage(claims)
        if query.exclude_own_since is not None:
            # The question is never its own answer (2026-09-28).
            own = parse_ts(query.exclude_own_since)
            if own is not None:
                before = len(claims)
                claims = [c for c in claims if not (c.get("device_type") == "input" and (parse_ts(c["timestamp"]) or own) >= own)]
                counts["own_words_dropped"] = before - len(claims)
        if query.exclude_own_words:
            # The request said aloud is not its own evidence either, whenever
            # and on whichever stream it was heard (2026-10-13: the press's own
            # "update the project plan ..." took a raw slot from the call's
            # decision line, and a question that reached the raw store twice,
            # by the microphone and by the speakers, filled the composer's
            # top three with itself).
            before = len(claims)
            claims = [c for c in claims if not (c.get("kind") != "screen" and same_words(str(c.get("text") or ""), query.exclude_own_words))]
            counts["own_words_dropped"] = counts.get("own_words_dropped", 0) + before - len(claims)
        if query.not_after is not None:
            cut = parse_ts(query.not_after)
            if cut is not None:
                claims = [c for c in claims if (parse_ts(c["timestamp"]) or cut) <= cut]

        speech = group_audio(claims)
        screen = dedupe_ocr(claims)
        for c in speech + screen:
            c["keyword_hits"] = keyword_hits(c["text"], keywords)
        counts["ocr"], counts["audio"] = len(screen), len(speech)
        out = sorted(screen + speech, key=lambda c: c["timestamp"], reverse=True)
        self.last_stats = {**counts, "keywords": keywords, "calls": len(calls), "turns_fallback": turns_used, "merged": len(out)}
        return out
