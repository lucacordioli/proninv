"""The **hybrid memory**: two stores behind the one `MemorySearch` seam.

  * the wiki (memory-api `/search`): consolidated pages, written rarely
    and at idle -- the long-term memory;
  * the raw store (screenpipe's database, `raw_memory.py`): what was on
    the screen and what was said, fresh to the minute -- the short-term one.

Both are asked concurrently and their candidates merged into one list
that `CandidateRanking`, the gate and the composer read unchanged. The
wiki's deployed scores are flat (a model-selected page 1.0, a keyword
back-fill 0.9), so a raw row on the same scale would always lose; each
source is weighted by the query's horizon, a raw row is scored by how
recent it is and how many of the keywords it holds, raw rows are capped,
and the top three always hold at least one of each source when both have
something -- the gate checks three and the answer step reads three.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from ..models import MemoryQuery
from .raw_rows import parse_ts

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Weights:
    wiki: float
    raw: float
    tau_minutes: float = 20.0


WEIGHTS: dict[str, Weights] = {
    "recent": Weights(wiki=0.50, raw=1.00),
    "any": Weights(wiki=0.90, raw=0.80),
    "past": Weights(wiki=1.00, raw=0.70),
}
RAW_MAX_CANDIDATES = 6
SCREEN_MAX_RAW = 2        # screen frames among the raw candidates, in all (2026-10-13)
TOP_MIX = 3
OCR_DISCOUNT = 0.95
# A row without a keyword hit is worth at least this much when the question
# is recent: it was on the screen or said minutes ago.
WINDOW_FLOOR = 0.35
# ... and one that also holds a keyword is the strongest raw evidence there is.
WINDOW_HIT = 0.9
# How slowly a keyword-matching row outside the window fades (minutes).
KEYWORD_TAU_MINUTES = 120.0
# At most this many raw rows from one app: a notification burst must not
# take every slot the answer step reads.
PER_APP_MAX = 2


def _raw_blend(claim: dict, *, horizon: str, now: datetime, n_keywords: int, tau: float) -> float:
    """How much a raw row is worth before the horizon weight. A keyword hit
    outranks mere freshness: the freshest frames are whatever is in front
    right now (the editor, the chat), rarely the thing asked about."""
    ts = parse_ts(claim.get("timestamp"))
    age_min = max(0.0, (now - ts).total_seconds() / 60.0) if ts is not None else 24 * 60.0
    recency = math.exp(-age_min / tau)
    kw = min(1.0, int(claim.get("keyword_hits") or 0) / max(1, n_keywords))
    in_window = bool(claim.get("in_recent_window"))
    if in_window and kw > 0:
        blend = WINDOW_HIT + 0.1 * kw
    elif kw > 0:
        # Outside the window the keywords carry it, and how many of them
        # matched decides: one weak match hours ago must not outrank a row
        # that was on the screen two minutes ago (2026-09-23).
        blend = 0.35 + 0.45 * kw + 0.2 * math.exp(-age_min / KEYWORD_TAU_MINUTES)
    elif horizon == "recent" or in_window:
        blend = max(WINDOW_FLOOR, 0.6 * recency)
    else:
        blend = 0.3 * recency
    if claim.get("kind") == "screen":
        blend *= OCR_DISCOUNT
    return min(1.0, blend)


NEIGHBOUR_GAP_SECONDS = 12.0   # capture cuts speech into 10 s chunks: the one before and the one after


def with_neighbours(row: dict, rows: list[dict], gap_seconds: float = NEIGHBOUR_GAP_SECONDS) -> dict:
    """A speech row read with the chunks said just before and after it on
    the same stream, as one passage. A fact is said a chunk after its cue
    ("Thursday's outage. Daniela, give us the facts first." at :17, "47
    minutes of downtime" at :27 -- 2026-10-13, the first Phase 2 block), and
    a composer handed the cue alone answers nothing. The row keeps its id
    and score; `passage_of` names the chunks folded in. Screens are frames,
    not a stream, and stay as they are."""
    if row.get("kind") != "speech":
        return row
    ts = parse_ts(row.get("timestamp"))
    if ts is None:
        return row
    stream = row.get("device_type") or row.get("speaker")
    near: list[tuple[datetime, dict]] = [(ts, row)]
    for c in rows:
        if c is row or c.get("id") == row.get("id") or c.get("kind") != "speech":
            continue
        if (c.get("device_type") or c.get("speaker")) != stream:
            continue
        t = parse_ts(c.get("timestamp"))
        if t is not None and abs((t - ts).total_seconds()) <= gap_seconds:
            near.append((t, c))
    if len(near) == 1:
        return row
    near.sort(key=lambda x: x[0])
    out = dict(row)
    out["text"] = " ".join(str(c.get("text") or "").strip() for _, c in near if str(c.get("text") or "").strip())
    out["passage_of"] = [c.get("id") for _, c in near]
    return out


def merge(
    wiki: list[dict],
    raw: list[dict],
    *,
    horizon: str,
    now: datetime,
    n_keywords: int = 0,
    weights: dict[str, Weights] = WEIGHTS,
    raw_max: int = RAW_MAX_CANDIDATES,
    top_mix: int = TOP_MIX,
) -> list[dict]:
    w = weights.get(horizon, weights["any"])
    merged_wiki: list[dict] = []
    for c in wiki:
        c = dict(c)
        score = c.get("score")
        c["source"] = "wiki"
        c["source_score"] = float(score) if isinstance(score, (int, float)) else 1.0
        c["score"] = round(c["source_score"] * w.wiki, 4)
        merged_wiki.append(c)
    merged_raw: list[dict] = []
    for c in raw:
        c = dict(c)
        c["source"] = "raw"
        c["source_score"] = round(_raw_blend(c, horizon=horizon, now=now, n_keywords=n_keywords, tau=w.tau_minutes), 4)
        c["score"] = round(c["source_score"] * w.raw, 4)
        merged_raw.append(c)
    key = lambda c: (c["score"], str(c.get("timestamp") or ""))
    merged_raw.sort(key=key, reverse=True)
    per_app: dict[str, int] = {}
    capped: list[dict] = []
    for c in merged_raw:
        # 2026-09-23: `subject` used to close this chain, and for a screen
        # claim it falls back to the literal "screen" (raw_rows.py). Now
        # that capture declines to name an app when it cannot tell which
        # window the pixels were, every unattributed frame would land in
        # one bucket and the cap would keep two of them however many
        # unrelated moments they came from. They are not the same app.
        app = str(c.get("app_name") or c.get("speaker") or c.get("window_name") or "")
        if not app:
            app = f"unattributed:{c.get('id')}"
        # Speech is not a burst: every utterance of a call comes from the one
        # device, and capping them at two threw away the rest of a six-minute
        # call (2026-10-12, the study's first dry run). Screens stay capped.
        if c.get("kind") != "screen":
            capped.append(c)
            continue
        per_app[app] = per_app.get(app, 0) + 1
        if per_app[app] <= PER_APP_MAX:
            capped.append(c)
    all_raw = capped   # every raw row that survived the cap: a passage's neighbours come from here
    # Screen frames take at most SCREEN_MAX_RAW of the raw slots, in all, not
    # two per app: with the study's screen on, four frames of two windows
    # (the plan pane, the kiosk) that held the question's words outranked the
    # call's decision line, which never reached the draft (2026-10-13).
    screens = 0
    merged_raw: list[dict] = []
    overflow: list[dict] = []   # frames past the quota: they take only the slots speech leaves free
    for c in capped:
        if c.get("kind") == "screen" and screens >= SCREEN_MAX_RAW:
            overflow.append(c)
            continue
        if c.get("kind") == "screen":
            screens += 1
        merged_raw.append(c)
        if len(merged_raw) >= raw_max:
            break
    merged_raw = sorted(merged_raw + overflow[: max(0, raw_max - len(merged_raw))], key=key, reverse=True)
    merged = sorted(merged_wiki + merged_raw, key=key, reverse=True)
    # The top `top_mix` is what the gate checks and the answer step reads:
    # a recent question must see the raw store there, a past one the wiki,
    # an open one both -- when the store has anything at all.
    wanted = {"recent": {"raw"}, "past": {"wiki"}}.get(horizon, {"wiki", "raw"})
    # A row said or seen minutes ago that holds the question's words is
    # evidence whatever the horizon: "how long was the outage on Thursday"
    # reads as the past, and the answer was said in the call that just ended
    # (2026-10-12). It is placed in the top mix beside the wiki, not instead.
    raw_slots = 1
    if horizon in ("past", "any") and any(c.get("in_recent_window") and int(c.get("keyword_hits") or 0) for c in merged_raw):
        wanted = {"wiki", "raw"}
        # Two of them: the newest keyword hit is as often an aside ("Thursday
        # afternoon, he was calm") as the fact, and the wiki's pages all score
        # 1.0 against a question about what was just said (2026-10-13). "any"
        # too: "how many beta users did Daniela say we have" read as "any" and
        # composed nothing twice with the figure in a fresh row (13 Oct, the
        # 12:30 run).
        raw_slots = 2
    if merged_wiki and merged_raw and len(merged) > top_mix:
        need = {"raw": raw_slots if "raw" in wanted else 0, "wiki": 1 if "wiki" in wanted else 0}
        chosen: list[dict] = []
        for source, count in need.items():
            chosen += [c for c in merged if c["source"] == source and c not in chosen][:count]
        chosen += [c for c in merged if c not in chosen][: max(0, top_mix - len(chosen))]
        # The score too, not only the place: the ranker after this sorts by
        # score again, and a row left at 0.68 under three pages at 1.00 was
        # never read (2026-10-12). A pulled-up row takes the old mix's floor.
        floor = merged[top_mix - 1]["score"]
        for c in chosen:
            c["score"] = max(c["score"], floor)
        merged = sorted(chosen, key=key, reverse=True) + [c for c in merged if c not in chosen]
    for i, c in enumerate(merged[:top_mix]):
        if c["source"] == "raw":
            merged[i] = with_neighbours(c, all_raw)
    return merged


class HybridMemory:
    def __init__(
        self,
        wiki: Any,
        raw: Optional[Any],
        *,
        raw_max: int = RAW_MAX_CANDIDATES,
        weights: dict[str, Weights] = WEIGHTS,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.wiki = wiki
        self.raw = raw
        self.raw_max = raw_max
        self.weights = weights
        self._now = now
        self.last_stats: dict[str, Any] = {}

    def overview(self, *args: Any, **kwargs: Any) -> str:
        fn = getattr(self.wiki, "overview", None)
        return fn(*args, **kwargs) if callable(fn) else ""

    def episodes(self, *args: Any, **kwargs: Any) -> list[dict]:
        """The wiki side's episode digest for a span (memory-api owns the
        episodes); raises when there is no such side."""
        fn = getattr(self.wiki, "episodes", None)
        if fn is None:
            raise RuntimeError("this memory has no episodes")
        return fn(*args, **kwargs)

    def versions(self, ids: list[str]) -> dict[str, str]:
        """The wiki side's version of each claim (memory-api's
        `GET /versions`). A raw row is a capture, never rewritten, and has
        none."""
        fn = getattr(self.wiki, "versions", None)
        return fn(ids) if callable(fn) else {}

    def search(self, query: MemoryQuery) -> list[dict]:
        import time

        def timed(fn: Callable[[], list[dict]]) -> tuple[list[dict], float]:
            t0 = time.perf_counter()
            try:
                out = fn() or []
            except Exception as exc:  # one store failing must not silence the other
                logger.warning("HybridMemory: a store failed: %s", exc)
                out = []
            return out, round((time.perf_counter() - t0) * 1000, 1)

        if self.raw is None:
            wiki, wiki_ms = timed(lambda: self.wiki.search(query))
            raw, raw_ms = [], 0.0
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fw = pool.submit(timed, lambda: self.wiki.search(query))
                fr = pool.submit(timed, lambda: self.raw.search(query))
                (wiki, wiki_ms), (raw, raw_ms) = fw.result(), fr.result()
        now = self._now()
        merged = merge(wiki, raw, horizon=query.horizon, now=now, n_keywords=len(query.keywords or []), weights=self.weights, raw_max=self.raw_max)
        raw_stats = dict(getattr(self.raw, "last_stats", {}) or {}) if self.raw is not None else {}
        self.last_stats = {
            "horizon": query.horizon, "keywords": list(query.keywords or []),
            "wiki": len(wiki), "wiki_ms": wiki_ms, "raw": len(raw), "raw_ms": raw_ms,
            "raw_ocr": raw_stats.get("ocr", 0), "raw_audio": raw_stats.get("audio", 0),
            "turns_fallback": raw_stats.get("turns_fallback", False), "merged": len(merged),
        }
        top = ", ".join(f"{c['source']}:{_label(c)} {c['score']:.2f}" for c in merged[:3])
        logger.info(
            "search: hybrid horizon=%s keywords=%s wiki=%d (%.0fms) raw=%d ocr=%d audio=%d (%.0fms, turns_fallback=%s) merged=%d top=[%s]",
            query.horizon, list(query.keywords or []), len(wiki), wiki_ms, len(raw), raw_stats.get("ocr", 0), raw_stats.get("audio", 0),
            raw_ms, "yes" if raw_stats.get("turns_fallback") else "no", len(merged), top,
        )
        return merged


def _label(c: dict) -> str:
    if c.get("source") == "raw":
        ts = parse_ts(c.get("timestamp"))
        when = ts.astimezone().strftime("%H:%M") if ts else "?"
        who = c.get("app_name") or c.get("speaker") or c.get("subject") or "?"
        return f"{who}@{when}"
    return str(c.get("subject") or c.get("id") or "?")
