"""A stand-in for screenpipe's `GET /search`, fed from a JSON seed.

The tour (demo-course-tour.sh) runs the assistant in Docker, where no
screenpipe captures anything; scenarios marked `"raw": true` still need
a raw store to answer "what was that game I was playing" and "what did
she just say". This serves the seed rows the way screenpipe would:

  * `q`: every whitespace token must occur (FTS5 AND, case-insensitive,
    whole tokens) in the OCR text, app or window name, or in the
    transcription;
  * `content_type` ocr|audio|all, `start_time`/`end_time` inclusive on the
    row's timestamp, `limit`/`offset`, newest first, `pagination.total`;
  * 403 `{"error": "unauthorized"}` when SCREENPIPE_API_KEY is set and the
    bearer differs; rows of the "screenpipe" app are never returned.

Seed timestamps are relative ("-6m", "-90s", "-2h") to process start, so
"five minutes ago" is still five minutes ago whenever the tour runs;
absolute ISO timestamps are accepted too.

    python3 scripts/fake_screenpipe.py --seed <rows.json> [--port 3030]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Header, Query
from fastapi.responses import JSONResponse

DEFAULT_SEED = Path(__file__).resolve().parent.parent / "demo" / "course-tour" / "raw-seed.json"
_RELATIVE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(s|m|h|d)$")
_UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_TOKEN = re.compile(r"[^\W_]+")


def resolve_ts(raw: Any, started_at: datetime) -> datetime:
    m = _RELATIVE.match(str(raw).strip())
    if m:
        return started_at + timedelta(seconds=float(m.group(1)) * _UNIT[m.group(2)])
    when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _iso(when: datetime) -> str:
    return when.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_rows(seed_path: Path | str, started_at: datetime) -> list[dict]:
    seed = json.loads(Path(seed_path).read_text())
    rows = []
    for item in seed["rows"] if isinstance(seed, dict) else seed:
        content = dict(item["content"])
        content["timestamp"] = _iso(resolve_ts(content["timestamp"], started_at))
        rows.append({"type": item["type"], "content": content})
    rows.sort(key=lambda r: r["content"]["timestamp"], reverse=True)
    return rows


def _searchable(row: dict) -> str:
    c = row["content"]
    if row["type"].lower() == "ocr":
        return f"{c.get('text') or ''} {c.get('app_name') or ''} {c.get('window_name') or ''}"
    return str(c.get("transcription") or c.get("text") or "")


def _matches(row: dict, tokens: list[str]) -> bool:
    words = set(_TOKEN.findall(_searchable(row).lower()))
    return all(t in words for t in tokens)


def build_app(seed_path: Path | str = DEFAULT_SEED, started_at: Optional[datetime] = None) -> FastAPI:
    started_at = started_at or datetime.now(timezone.utc)
    rows = [r for r in load_rows(seed_path, started_at) if "screenpipe" not in str(r["content"].get("app_name") or "").lower()]
    app = FastAPI(title="fake screenpipe")
    app.state.rows, app.state.started_at = rows, started_at

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/search")
    def search(
        q: str = Query(""),
        content_type: str = Query("all"),
        start_time: Optional[str] = Query(None),
        end_time: Optional[str] = Query(None),
        limit: int = Query(20),
        offset: int = Query(0),
        authorization: Optional[str] = Header(None),
    ):
        key = os.environ.get("SCREENPIPE_API_KEY", "").strip()
        if key and authorization != f"Bearer {key}":
            return JSONResponse({"error": "unauthorized"}, status_code=403)
        kinds = {"ocr": {"ocr"}, "audio": {"audio"}}.get(content_type.lower(), {"ocr", "audio"})
        tokens = q.lower().split()
        lo = resolve_ts(start_time, started_at) if start_time else None
        hi = resolve_ts(end_time, started_at) if end_time else None
        hits = []
        for r in rows:
            ts = resolve_ts(r["content"]["timestamp"], started_at)
            if r["type"].lower() not in kinds or (lo and ts < lo) or (hi and ts > hi):
                continue
            if tokens and not _matches(r, tokens):
                continue
            hits.append(r)
        page = hits[offset: offset + max(0, limit)]
        return {"data": page, "pagination": {"limit": limit, "offset": offset, "total": len(hits)}}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", default=str(DEFAULT_SEED))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3030)
    args = ap.parse_args()
    import uvicorn

    app = build_app(args.seed)
    print(f"fake screenpipe: {len(app.state.rows)} rows from {args.seed}, now={_iso(app.state.started_at)}, on {args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
