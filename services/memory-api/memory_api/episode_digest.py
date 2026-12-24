"""The **Episode digest** -- what `GET /episodes` returns for a span of time
(memory-architecture.svg, beside the Episode store; architecture.md §5).

"Give me a brief summary of what I did yesterday" (2026-09-28) cannot be
answered from the wiki's topic pages -- they are organised by subject, not
by day -- nor from the top three search hits. It needs every episode of
the day, briefly. An episode's `text` is its full rendering, mostly screen
OCR ("Hide sidebar / Back / Forward …"), so a day of it would drown the
model in menus. The digest keeps what says what the person was doing: the
time, the apps and window titles in front, and what was said. Pure; the
endpoint in app.py only fetches and orders.
"""

from __future__ import annotations

from typing import Any

from memory.models import Episode

# System surfaces that pass in front for a moment; not what the person was
# doing (the same list as apps/proninv/src/rules.rs::first_real_app).
OVERLAYS = {"windowmanager", "notification center", "dock", "siri", "control center", "spotlight", "loginwindow", "screencaptureui"}

MAX_WINDOWS = 4
MAX_SAID_CHARS = 400
MAX_FALLBACK_CHARS = 300


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _is_mine(record) -> bool:
    """The person's microphone, as opposed to system audio (a video, a
    call, a lecture playing). 2026-09-28: mixed together, a summary said the
    person had "extensive discussion about meditation" -- a video."""
    detail = getattr(record, "detail", None)
    if getattr(detail, "is_input_device", None) is not None:
        return bool(detail.is_input_device)
    return str(record.source.device_type or "").lower() == "input"


def digest(episode: Episode) -> dict[str, Any]:
    apps: list[str] = []
    windows: list[str] = []
    mine: list[str] = []
    heard: list[str] = []
    for r in episode.records:
        app = (r.context.app_name or "").strip()
        if app and app.lower() not in OVERLAYS and app not in apps:
            apps.append(app)
        win = (r.context.window_name or "").strip()
        if win and win.lower() not in OVERLAYS and win not in windows and len(windows) < MAX_WINDOWS:
            windows.append(_clip(win, 80))
        if r.modality == "speech":
            line = " ".join(r.text.split())
            if any(ch.isalnum() for ch in line):
                (mine if _is_mine(r) else heard).append(line)
    out: dict[str, Any] = {
        "id": str(episode.id),
        "start_time": episode.start_time.isoformat(),
        "end_time": episode.end_time.isoformat(),
        "apps": apps,
        "windows": windows,
        "you_said": _clip(" / ".join(mine), MAX_SAID_CHARS),
        "heard": _clip(" / ".join(heard), MAX_SAID_CHARS),
        # Both, for a reader that predates the split.
        "said": _clip(" / ".join(mine + heard), MAX_SAID_CHARS),
    }
    if not episode.records:
        # Old JSON without records: the rendering is all there is.
        out["text"] = _clip(episode.text, MAX_FALLBACK_CHARS)
    return out


def digests(episodes: list[Episode], limit: int = 300) -> list[dict[str, Any]]:
    """Oldest first, one per episode id, at most `limit`."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for e in sorted(episodes, key=lambda e: e.start_time):
        if str(e.id) in seen:
            continue
        seen.add(str(e.id))
        out.append(digest(e))
        if len(out) >= limit:
            break
    return out
