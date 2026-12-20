"""Rows of screenpipe's own database, shaped as claims.

The raw store is what the capture engine wrote: one row per screen frame
(OCR text, app, window) and one per transcribed audio segment. Nothing
here calls anything; these are pure functions over the JSON rows that
`GET /search` returns (`{"type": "OCR"|"Audio", "content": {...}}`), so
the mapping is tested without a server. A row becomes a claim dict in the
shape the rest of the pipeline already reads (`RankedClaim.claim` is
untyped by design): `id`, `text`, `type`, `subject`, `timestamp`, plus
`source="raw"`, `kind`, and what the source line needs.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

_ALPHA = re.compile(r"[A-Za-z]{2,}")


def parse_ts(raw: Any) -> Optional[datetime]:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if not raw:
        return None
    try:
        when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


NEVER_READ_APPS = frozenset({"proninv", "quicktime player"})


def keyword_hits(text: str, keywords: Iterable[str]) -> int:
    low = text.lower()
    return sum(1 for k in keywords if k and k.lower() in low)


def trim_around(text: str, keywords: Iterable[str], chars: int = 600) -> str:
    """At most `chars` characters, centred on the first keyword the text
    holds; the head of the text when none does."""
    if len(text) <= chars:
        return text
    low = text.lower()
    at = -1
    for k in keywords:
        if k:
            at = low.find(k.lower())
            if at >= 0:
                break
    if at < 0:
        return text[:chars].rstrip() + "…"
    start = max(0, at - chars // 2)
    end = min(len(text), start + chars)
    start = max(0, end - chars)
    piece = text[start:end].strip()
    return ("…" if start > 0 else "") + piece + ("…" if end < len(text) else "")


def ocr_row_to_claim(row: dict, *, keywords: Iterable[str] = (), trim_chars: int = 600, min_chars: int = 12) -> Optional[dict]:
    """A screen frame. Too little text, no timestamp, or proninv's own
    window (excluded at capture too) -> None."""
    text = " ".join(str(row.get("text") or "").split())
    if len(text) < min_chars or len(_ALPHA.findall(text)) < 3:
        return None
    app = str(row.get("app_name") or "").strip()
    if app.lower() in NEVER_READ_APPS:
        # The assistant's own window and the study's call player hold
        # nothing to remember from the screen (2026-10-13).
        return None
    window = str(row.get("window_name") or "").strip()
    if "proninv" in f"{app} {window}".lower():
        return None
    ts = parse_ts(row.get("timestamp"))
    if ts is None:
        return None
    keywords = list(keywords)
    return {
        "id": f"sp:ocr:{row.get('frame_id')}",
        "text": trim_around(text, keywords, trim_chars),
        "type": "context",
        "subject": window or app or "screen",
        "timestamp": ts.isoformat(),
        "score": 0.0,
        "source": "raw",
        "kind": "screen",
        "app_name": app,
        "window_name": window,
        "browser_url": row.get("browser_url"),
        "keyword_hits": keyword_hits(text, keywords),
    }


def _speaker_of(row: dict) -> str:
    speaker = row.get("speaker") or {}
    name = (speaker.get("name") if isinstance(speaker, dict) else None) or row.get("speaker_label")
    if name:
        return str(name)
    if str(row.get("device_type") or "").lower() == "input":
        return "you"
    sid = speaker.get("id") if isinstance(speaker, dict) else None
    return f"speaker {sid}" if sid is not None else "someone"


def audio_row_to_claim(row: dict, *, keywords: Iterable[str] = (), min_words: int = 3) -> Optional[dict]:
    """A transcribed segment. Its moment is the chunk's capture time plus
    the segment's offset within the chunk (the arithmetic window-buffer
    uses, turn_assembler/assemble.py)."""
    text = " ".join(str(row.get("transcription") or row.get("text") or "").split())
    if len(text.split()) < min_words:
        return None
    chunk_ts = parse_ts(row.get("timestamp"))
    if chunk_ts is None:
        return None
    start = float(row.get("start_time") or 0.0)
    end = float(row.get("end_time") or start)
    ts = chunk_ts + timedelta(seconds=start)
    end_ts = max(ts, chunk_ts + timedelta(seconds=end))
    speaker = _speaker_of(row)
    return {
        "id": f"sp:audio:{row.get('chunk_id')}:{start:.1f}",
        "text": text,
        "type": "context",
        "subject": speaker,
        "timestamp": ts.isoformat(),
        "end_timestamp": end_ts.isoformat(),
        "score": 0.0,
        "source": "raw",
        "kind": "speech",
        "speaker": speaker,
        "device_type": str(row.get("device_type") or "").lower() or None,
        "keyword_hits": keyword_hits(text, list(keywords)),
    }


def turn_to_claim(turn: dict, *, keywords: Iterable[str] = ()) -> Optional[dict]:
    """A memory-api `/turns` row (speech the capture chain already
    delivered), the same shape; the fallback when screenpipe does not answer."""
    text = " ".join(str(turn.get("text") or "").split())
    ts = parse_ts(turn.get("start_time"))
    if not text or ts is None:
        return None
    end_ts = parse_ts(turn.get("end_time")) or ts
    label = turn.get("speaker_label") or (f"speaker {turn['speaker_id']}" if turn.get("speaker_id") is not None else "someone")
    return {
        "id": f"mem:turn:{turn.get('event_id')}",
        "text": text,
        "type": "context",
        "subject": str(label),
        "timestamp": ts.isoformat(),
        "end_timestamp": max(ts, end_ts).isoformat(),
        "score": 0.0,
        "source": "raw",
        "kind": "speech",
        "speaker": str(label),
        "device_type": None,
        "keyword_hits": keyword_hits(text, list(keywords)),
    }


def group_audio(claims: list[dict], gap_seconds: float = 15.0) -> list[dict]:
    """Consecutive segments of one speaker with at most `gap_seconds`
    between them become one utterance: the id and start of the first, the
    end of the last, the texts joined. A dozen two-second segments should
    not take a dozen candidate slots."""
    speech = sorted((c for c in claims if c.get("kind") == "speech"), key=lambda c: c["timestamp"])
    out: list[dict] = []
    for c in speech:
        prev = out[-1] if out else None
        if prev is not None and prev.get("speaker") == c.get("speaker"):
            prev_end = parse_ts(prev.get("end_timestamp") or prev["timestamp"])
            start = parse_ts(c["timestamp"])
            if prev_end is not None and start is not None and (start - prev_end).total_seconds() <= gap_seconds:
                prev["text"] = f"{prev['text']} {c['text']}".strip()
                prev["end_timestamp"] = max(prev.get("end_timestamp") or prev["timestamp"], c.get("end_timestamp") or c["timestamp"])
                prev["keyword_hits"] = max(int(prev.get("keyword_hits") or 0), int(c.get("keyword_hits") or 0))
                prev["in_recent_window"] = bool(prev.get("in_recent_window")) or bool(c.get("in_recent_window"))
                continue
        out.append(dict(c))
    return out


def dedupe_ocr(claims: list[dict], same_window_seconds: float = 60.0) -> list[dict]:
    """Newest first; the same text twice keeps the newer; frames of one
    window within `same_window_seconds` collapse to the longest text."""
    screen = sorted((c for c in claims if c.get("kind") == "screen"), key=lambda c: c["timestamp"], reverse=True)
    seen: set[str] = set()
    out: list[dict] = []
    for c in screen:
        key = " ".join(c["text"].lower().split())[:200]
        if key in seen:
            continue
        seen.add(key)
        prev = out[-1] if out else None
        if prev is not None and (prev.get("app_name"), prev.get("window_name")) == (c.get("app_name"), c.get("window_name")):
            t_prev, t_cur = parse_ts(prev["timestamp"]), parse_ts(c["timestamp"])
            if t_prev is not None and t_cur is not None and (t_prev - t_cur).total_seconds() <= same_window_seconds:
                if len(c["text"]) > len(prev["text"]):
                    prev["text"] = c["text"]
                prev["keyword_hits"] = max(int(prev.get("keyword_hits") or 0), int(c.get("keyword_hits") or 0))
                prev["in_recent_window"] = bool(prev.get("in_recent_window")) or bool(c.get("in_recent_window"))
                continue
        out.append(dict(c))
    return out


def row_to_claim(item: dict, *, keywords: Iterable[str] = ()) -> Optional[dict]:
    """One `/search` item, whichever type it is."""
    kind = str(item.get("type") or "").lower()
    content = item.get("content") or {}
    if kind == "ocr":
        return ocr_row_to_claim(content, keywords=keywords)
    if kind == "audio":
        return audio_row_to_claim(content, keywords=keywords)
    return None
