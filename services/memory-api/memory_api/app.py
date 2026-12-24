"""The Memory API — "the only way in or out" (memory-architecture.svg).

`POST /ingest` / `POST /situation` are the two client->server operations
architecture.md section 7 defines; `GET /search` is a thin passthrough
to whichever MemoryStore backend is configured (no Recall/Action
intelligence here yet — that's still explicitly out of scope).
`GET /situation/latest` and `GET /turns?since=` are what the assistant
reads the moment from: the situation before a moment, and the speech
after a button press (recent_turns.py).

Writing is decoupled from capture (2026-09-22): a closed episode goes
into a durable queue (write_queue.py) and the writer policy
(writer_policy.py) says when the model runs -- `live` after two quiet
minutes, `hourly`, or `nightly` (the default). `POST /drain` writes now,
`GET/POST /writer` read and switch the mode, `/activity.writer` shows
the queue and the next write.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone, tzinfo
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Callable, Optional

from fastapi import FastAPI, HTTPException
from memory.config import MemoryConfig
from memory.distill import ClaimExtractor, LLMClaimExtractor, PassthroughRoleBinder, RoleBinder
from memory.episode_store import EpisodeStore, FileEpisodeStore
from memory.models import Episode
from memory.segmenter import get_segmenter
from memory.store import MemoryStore, get_store

logger = logging.getLogger(__name__)
from memory.store_writer import distill_episode

from .dedup import load_latest_situation, load_seen_event_ids
from .live_segmenter import LiveSegmenter
from .outbox import append_ingest_log, append_situation_log
from .recent_turns import RecentTurns, parse_since
from .requests import IngestRequest, SituationRequest, to_record
from .write_queue import WriteQueue
from .episode_digest import digests
from .writer_policy import MODES, WriterPolicy


def capture_kind(modality: str, device_type: Optional[str]) -> str:
    """screen | mic | system | speech (a speech turn with no device type)."""
    if modality == "screen":
        return "screen"
    if device_type == "input":
        return "mic"
    if device_type == "output":
        return "system"
    return "speech"


def _iso(when: Optional[datetime]) -> Optional[str]:
    return when.isoformat() if when else None


def _later(a: Optional[datetime], b: Optional[datetime]) -> Optional[datetime]:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


class Activity:
    """Per kind of capture and over all: the newest capture time that
    reached this service (`captured`), when it arrived (`received`), when
    the wiki was last written from it (`written`, and `written_upto`: the
    newest capture time inside that episode)."""

    KINDS = ("screen", "mic", "system", "speech")

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self.captured: dict[str, Optional[datetime]] = {}
        self.received: dict[str, Optional[datetime]] = {}
        self.written: dict[str, Optional[datetime]] = {}
        self.written_upto: dict[str, Optional[datetime]] = {}
        self.episodes_written = 0

    @classmethod
    def load(cls, path: Path) -> "Activity":
        a = cls(path)
        try:
            raw = json.loads(path.read_text())
        except (OSError, ValueError):
            return a
        for field in ("captured", "received", "written", "written_upto"):
            for k, v in (raw.get(field) or {}).items():
                try:
                    getattr(a, field)[k] = datetime.fromisoformat(v)
                except (TypeError, ValueError):
                    pass
        a.episodes_written = int(raw.get("episodes_written") or 0)
        return a

    def _save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({
                "captured": {k: _iso(v) for k, v in self.captured.items()},
                "received": {k: _iso(v) for k, v in self.received.items()},
                "written": {k: _iso(v) for k, v in self.written.items()},
                "written_upto": {k: _iso(v) for k, v in self.written_upto.items()},
                "episodes_written": self.episodes_written,
            }))
        except OSError:
            # Best effort, but not silent: the freshness page and the
            # writer's "last drain" after a restart both read this file.
            if not getattr(self, "_warned", False):
                self._warned = True
                logger.warning("activity: could not write %s; the freshness page will go stale", self.path, exc_info=True)

    def received_turn(self, kind: str, end_time: datetime, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        end_time = end_time if end_time.tzinfo else end_time.replace(tzinfo=timezone.utc)
        self.captured[kind] = _later(self.captured.get(kind), end_time)
        self.received[kind] = now
        self._save()

    def on_received(self, turn, now: Optional[datetime] = None) -> None:
        self.received_turn(capture_kind(turn.modality, getattr(turn, "device_type", None)), turn.end_time, now=now)

    def last_written(self) -> Optional[datetime]:
        """When the wiki was last written, any kind; the writer policy's
        "last drain" after a restart."""
        vals = [v for v in self.written.values() if v]
        return max(vals) if vals else None

    def on_written(self, episode, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        for r in getattr(episode, "records", []) or []:
            kind = capture_kind(r.modality, r.source.device_type)
            end = r.end_time if r.end_time.tzinfo else r.end_time.replace(tzinfo=timezone.utc)
            self.written[kind] = now
            self.written_upto[kind] = _later(self.written_upto.get(kind), end)
        self.episodes_written += 1
        self._save()

    def view(self, pending_rows, writing: bool) -> dict:
        pending: dict[str, dict] = {}
        for r in pending_rows:
            kind = capture_kind(r.modality, r.source.device_type)
            p = pending.setdefault(kind, {"count": 0, "oldest": None, "newest": None})
            p["count"] += 1
            start = r.start_time if r.start_time.tzinfo else r.start_time.replace(tzinfo=timezone.utc)
            p["oldest"] = min(p["oldest"], start) if p["oldest"] else start
            p["newest"] = max(p["newest"], start) if p["newest"] else start
        kinds = sorted(set(self.KINDS) | set(self.captured) | set(pending))
        per = {
            k: {
                "captured": _iso(self.captured.get(k)),
                "received": _iso(self.received.get(k)),
                "written": _iso(self.written.get(k)),
                "written_upto": _iso(self.written_upto.get(k)),
                "pending": {"count": pending[k]["count"], "oldest": _iso(pending[k]["oldest"]), "newest": _iso(pending[k]["newest"])} if k in pending else {"count": 0, "oldest": None, "newest": None},
            }
            for k in kinds
        }
        def newest(d: dict) -> Optional[datetime]:
            vals = [v for v in d.values() if v]
            return max(vals) if vals else None
        pend_all = [p for p in pending.values()]
        return {
            "kinds": per,
            "all": {
                "captured": _iso(newest(self.captured)),
                "received": _iso(newest(self.received)),
                "written": _iso(newest(self.written)),
                "written_upto": _iso(newest(self.written_upto)),
                "pending": {
                    "count": sum(p["count"] for p in pend_all),
                    "oldest": _iso(min((p["oldest"] for p in pend_all), default=None)),
                    "newest": _iso(max((p["newest"] for p in pend_all), default=None)),
                },
                "episodes_written": self.episodes_written,
            },
            "writing": "on" if writing else "off",
        }


def create_app(
    config: Optional[MemoryConfig] = None,
    state_dir: Optional[Path] = None,
    claim_extractor: Optional[ClaimExtractor] = None,
    role_binder: Optional[RoleBinder] = None,
    store: Optional[MemoryStore] = None,
    episode_store: Optional[EpisodeStore] = None,
    stale_after_seconds: float = 60.0,
    background_flush_interval_seconds: Optional[float] = None,
    recent_turns_max: Optional[int] = None,
    clock: Optional[Callable[[], datetime]] = None,
    idle_seconds: Optional[float] = None,
    queue_max: Optional[int] = None,
    writer_mode: Optional[str] = None,
    nightly_at: Optional[str] = None,
    writer_tz: Optional[tzinfo] = None,
    idle_batch: Optional[int] = None,
    idle_cooldown_seconds: Optional[float] = None,
    # `idle` mode's system probe, injected so tests never shell out to
    # ioreg and a non-Mac never has to.
    system_idle: Optional[Callable[[], Optional[float]]] = None,
) -> FastAPI:
    """`background_flush_interval_seconds` left `None` (the default, and
    what every test uses) disables the periodic loop entirely -- tests
    call `flush_if_stale()`/`force_flush_all()`/`app.state.drain()`
    directly instead of waiting on a real background task. `server.py`
    passes a real interval for the actual long-running process.

    The writer knobs fall back to the environment: `MEMORY_API_WRITER_MODE`
    (nightly), `MEMORY_API_IDLE_SECONDS` (120), `MEMORY_API_NIGHTLY_AT`
    (03:00, local wall clock; `writer_tz` pins the zone for tests),
    `MEMORY_API_IDLE_BATCH` (10) and `MEMORY_API_IDLE_COOLDOWN_SECONDS`
    (120) for `idle` mode,
    `MEMORY_API_QUEUE_MAX` (500). `clock` is the writer's notion of now,
    aware UTC by default.
    """
    config = config or MemoryConfig.from_env()
    state_dir = state_dir or Path("./state")
    segmenter = get_segmenter(config.segmenter)
    store = store or get_store(config.store, config)
    # The real Claim extractor, not the stub: this is the live path, and
    # the stub treats a whole episode as one claim -- which would make the
    # deployed Claim extractor box a no-op. run_pipeline() keeps the stub
    # by default so a batch run over a corpus stays explicit about the
    # paid calls it is about to make; a live capture session is one call
    # per closed episode. Injectable, and every test passes a stub.
    claim_extractor = claim_extractor or LLMClaimExtractor(
        cache_dir=Path(cache_dir) if (cache_dir := os.environ.get("MEMORY_LLM_CACHE_DIR")) else None
    )
    role_binder = role_binder or PassthroughRoleBinder()
    episode_store = episode_store or FileEpisodeStore(config.episodes_dir)

    ingest_log_path = state_dir / "ingest_log.jsonl"
    situation_log_path = state_dir / "situation_log.jsonl"
    # Rebuilt from the durable logs on every startup, including after a
    # restart — see dedup.py for why no separate storage is needed.
    seen_event_ids = load_seen_event_ids(ingest_log_path, situation_log_path)

    # What was captured when, what reached this service when, what was
    # written to the wiki when, per kind of capture (screen, microphone,
    # system audio) and over all of them; the app shows it under the
    # capture switches. Kept in state_dir/activity.json across restarts.
    activity = Activity.load(state_dir / "activity.json")

    clock = clock or (lambda: datetime.now(timezone.utc))

    # A closed episode is not written on the spot: it waits in a durable
    # queue for the writer policy's window (nightly by default, live after
    # two quiet minutes), and a press pauses the writer whatever the mode
    # (the local model would fight whisper and the answer for the GPU).
    # Nothing is dropped: the queue survives a restart, oldest first.
    queue = WriteQueue(
        state_dir / "queue",
        max_size=queue_max if queue_max is not None else int(os.environ.get("MEMORY_API_QUEUE_MAX", "") or 500),
    )
    if n_loaded := queue.load():
        logger.info("write queue: %d episode(s) waiting from before the restart", n_loaded)
    mode = (writer_mode or os.environ.get("MEMORY_API_WRITER_MODE", "") or "nightly").strip().lower()
    if mode not in MODES:
        logger.warning("MEMORY_API_WRITER_MODE=%r is not one of %s; using nightly", mode, ", ".join(MODES))
        mode = "nightly"
    policy = WriterPolicy(
        mode=mode,
        idle_seconds=idle_seconds if idle_seconds is not None else float(os.environ.get("MEMORY_API_IDLE_SECONDS", "") or 120),
        nightly_at=nightly_at or os.environ.get("MEMORY_API_NIGHTLY_AT", "") or "03:00",
        idle_batch=idle_batch if idle_batch is not None else int(os.environ.get("MEMORY_API_IDLE_BATCH", "") or 10),
        idle_cooldown_seconds=(
            idle_cooldown_seconds if idle_cooldown_seconds is not None
            else float(os.environ.get("MEMORY_API_IDLE_COOLDOWN_SECONDS", "") or 120)
        ),
        system_idle=system_idle,
        clock=clock,
        tz=writer_tz,
    )
    # The last wiki write is the last drain as far as nightly/hourly are
    # concerned; without it every restart would open the window at once.
    if (last_written := activity.last_written()) is not None:
        policy.note_drained(last_written)

    drain_lock = threading.Lock()
    # The per-episode failure count lives in the queue (`failures.json`),
    # not here: a dict here was reset by every restart (2026-09-24).
    MAX_WRITE_FAILURES = 3

    def write(episode: Episode) -> None:
        distill_episode(episode, claim_extractor, role_binder, store, episode_store)
        activity.on_written(episode, now=clock())

    def closed(episode: Episode) -> None:
        queue.push(episode)
        logger.info("write queue: episode %s queued (%d waiting, writer=%s)", episode.id, len(queue), policy.mode)

    def drain(force: bool = False) -> int:
        """Write queued episodes, oldest first, while the policy allows
        (or all of them when forced) -- never while paused, forced or not.
        One drain at a time; a second caller returns 0 at once. When the
        queue is empty afterwards the wiki's special pages get their turn
        (the store decides whether their own cadence is due; `force` skips
        it). Returns how many episodes were written.

        `idle` mode caps one visit at `policy.batch_limit()` episodes and
        then leaves, so a user who comes back mid-drain waits for one
        episode rather than the rest of the queue (2026-09-23). A forced
        drain -- the Write now button -- ignores the cap: the user asked
        for all of it.
        """
        limit = None if force else policy.batch_limit()
        if not drain_lock.acquire(blocking=False):
            return 0
        written = 0
        # Episodes this pass has already tried and failed. They stay in the
        # queue for the next drain; skipping them is what keeps one bad
        # call from ending the run.
        skipped: set[str] = set()
        try:
            app.state.draining = True
            while not app.state.paused:
                episode = queue.peek(skipped)
                if episode is None:
                    break
                if not force and not policy.due(len(queue), False, clock()):
                    break
                if limit is not None and written >= limit:
                    logger.info("writer: batch of %d written, leaving the machine alone", limit)
                    break
                key = str(episode.id)
                try:
                    write(episode)
                except Exception:
                    strikes = queue.note_failure(episode.id)
                    if strikes < MAX_WRITE_FAILURES:
                        # Carry on with the rest of the queue. Until
                        # 2026-09-23 this was a `break`, so ONE transient
                        # ollama 500 ended a whole run: measured on the
                        # real machine, six failures, all of them "1/3",
                        # none ever dropped -- every one of those episodes
                        # wrote fine on the next attempt. Ending a
                        # sixty-episode drain over that is indefensible.
                        logger.exception("writer: episode %s failed (%d/%d); left in the queue, moving on", key, strikes, MAX_WRITE_FAILURES)
                        skipped.add(key)
                        continue
                    logger.exception("writer: episode %s failed %d times; quarantined", key, strikes)
                    # NOT `ack` -- that deletes it. See WriteQueue.quarantine.
                    queue.quarantine(episode.id)
                    continue
                queue.ack(episode.id)
                written += 1
            if written or force:
                policy.note_drained(clock())
            if not app.state.paused and len(queue) == 0:
                flush = getattr(store, "flush_special_pages", None)
                if callable(flush) and flush(force=force):
                    logger.info("writer: special pages rewritten%s", " (forced)" if force else "")
        finally:
            app.state.draining = False
            drain_lock.release()
        if written:
            logger.info("writer: wrote %d episode(s), %d still queued", written, len(queue))
        return written

    def drain_if_due() -> bool:
        """The periodic tick and every resume/mode change: start a drain in
        the background when the policy says so. A window that opens on an
        empty queue is consumed (the next one is a full period away)."""
        # The switch gates the scheduled writer, and only it: `/drain` with
        # force (the Write now button) still writes on demand (2026-09-23).
        if not app.state.writing:
            return False
        now = clock()
        if not policy.due(len(queue), app.state.paused, now):
            return False
        if len(queue) == 0:
            policy.note_drained(now)
            return False
        threading.Thread(target=drain, name="memory-api-drain", daemon=True).start()
        return True

    def writer_view() -> dict:
        now = clock()
        idle = policy.idle_seconds(now)
        return {
            "mode": policy.mode,
            "state": policy.state(len(queue), app.state.paused, app.state.draining),
            # Only meaningful in `idle` mode, and the only way to tell
            # "waiting for you to step away" from "waiting for a clock".
            "machine_idle_seconds": (
                round(v, 1) if (v := policy.machine_idle_seconds()) is not None else None
            ) if policy.mode == "idle" else None,
            "idle_seconds": round(idle, 1) if idle is not None else None,
            "idle_after_seconds": policy.idle_after_seconds,
            "queued": len(queue),
            "next_write_at": _iso(policy.next_write_at(now, queued=len(queue))),
        }

    live = LiveSegmenter(
        segmenter,
        on_closed_episode=closed,
        stale_after_seconds=stale_after_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if background_flush_interval_seconds is None:
            try:
                yield
            finally:
                live.force_flush_all()
            return

        async def flush_loop() -> None:
            while True:
                await asyncio.sleep(background_flush_interval_seconds)
                try:
                    live.flush_if_stale()
                    drain_if_due()
                except Exception:
                    logger.exception("writer: periodic tick failed")

        task = asyncio.create_task(flush_loop())
        try:
            yield
        finally:
            task.cancel()
            # Cheap and durable: the open episode goes into the queue. No
            # model call under the supervisor's stop grace.
            live.force_flush_all()

    app = FastAPI(title="memory-api", lifespan=lifespan)
    app.state.live_segmenter = live
    # The "write memory" switch (proninv). Off: every turn is still logged
    # and kept for `/turns` (a live press needs the last minute of speech),
    # but nothing is fed to the segmenter, so no episode closes and no page
    # is written. MEMORY_API_WRITING sets the value at start; POST /writing
    # flips it while running, with no restart.
    app.state.writing = os.environ.get("MEMORY_API_WRITING", "on").strip().lower() not in {"off", "0", "false", "no"}
    app.state.paused = False
    app.state.draining = False
    app.state.store = store
    app.state.write_queue = queue
    app.state.writer_policy = policy
    app.state.drain = drain
    app.state.drain_if_due = drain_if_due
    app.state.seen_event_ids = seen_event_ids
    # Rebuilt from the durable log at startup for the same reason the
    # dedup set is: a restart must not make the current situation vanish.
    app.state.latest_situation = load_latest_situation(situation_log_path)
    # The last minute of speech, for the button (recent_turns.py).
    recent_turns = RecentTurns.from_log(
        ingest_log_path,
        max_turns=recent_turns_max
        if recent_turns_max is not None
        else int(os.environ.get("MEMORY_API_RECENT_TURNS", "") or 500),
    )
    app.state.recent_turns = recent_turns

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> dict[str, str]:
        if request.event_id in seen_event_ids:
            return {"status": "duplicate"}

        append_ingest_log(request, ingest_log_path)
        seen_event_ids.add(request.event_id)
        recent_turns.add(request)
        now = clock()
        activity.on_received(request.turn, now=now)
        policy.note_received(now)
        # Segment always. The switch decides whether the WRITER runs on a
        # schedule, not whether the day is remembered at all: segmenting
        # is local and costs nothing (no model call), so with writing off
        # the episodes still close and queue, and "Write now" has
        # something to write whenever it is asked (2026-09-23 -- before
        # this the queue could only ever be empty while the switch was
        # off, so the button was inert). The queue is bounded by
        # MEMORY_API_QUEUE_MAX.
        live.add_record(to_record(request))
        return {"status": "ok"}

    @app.get("/activity")
    def activity_get() -> dict:
        view = activity.view(live.pending_rows, app.state.writing)
        view["paused"] = app.state.paused
        view["queued_episodes"] = len(queue)
        writer = writer_view()
        writer.pop("idle_after_seconds")
        writer["queued_ids"] = queue.ids()[:5]
        next_special = getattr(store, "next_special_at", None)
        writer["next_special_at"] = _iso(next_special()) if callable(next_special) else None
        view["writer"] = writer
        return view

    @app.get("/pause")
    def pause_get() -> dict:
        return {"paused": app.state.paused, "queued": len(queue)}

    @app.post("/pause")
    def pause_set(body: dict) -> dict:
        """A press starts (true) or ends (false). Both restart the idle
        clock; the end only drains if the policy says now."""
        value = body.get("paused")
        if not isinstance(value, bool):
            raise HTTPException(status_code=422, detail="paused must be true or false")
        app.state.paused = value
        policy.note_press(clock())
        if not value:
            drain_if_due()
        return {"paused": value, "queued": len(queue)}

    @app.post("/drain")
    def drain_now(body: Optional[dict] = None) -> dict:
        """Write what is queued, synchronously. `force` ignores the mode's
        window ("Write now" in the app); a press still blocks it."""
        force = bool((body or {}).get("force", False))
        written = drain(force=force)
        return {"written": written, "queued": len(queue)}

    @app.get("/writer")
    def writer_get() -> dict:
        return writer_view()

    @app.post("/writer")
    def writer_set(body: dict) -> dict:
        """Switch the mode without a restart (the app's Freshness select)."""
        try:
            policy.set_mode(str(body.get("mode", "")))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        drain_if_due()
        return writer_view()

    @app.get("/writing")
    def writing_get() -> dict[str, str]:
        return {"writing": "on" if app.state.writing else "off"}

    @app.post("/writing")
    def writing_set(body: dict) -> dict[str, str]:
        value = str(body.get("writing", "")).strip().lower()
        if value not in {"on", "off"}:
            raise HTTPException(status_code=422, detail="writing must be 'on' or 'off'")
        turning_off = app.state.writing and value == "off"
        app.state.writing = value == "on"
        if turning_off:
            # Close what is open so it is queued rather than lost -- but do
            # NOT write it. "Off" now means "spend nothing writing", and
            # writing everything the moment the user says stop is the
            # opposite of that (2026-09-23). Write now is how it gets
            # written.
            live.force_flush_all()
        return {"writing": value}

    @app.post("/situation")
    def situation(request: SituationRequest) -> dict[str, str]:
        # Accepted and durably logged only — no processing. Recall,
        # which is what would actually consume this, doesn't exist yet.
        if request.event_id in seen_event_ids:
            return {"status": "duplicate"}

        append_situation_log(request, situation_log_path)
        seen_event_ids.add(request.event_id)
        app.state.latest_situation = request
        return {"status": "ok"}

    @app.get("/situation/latest")
    def latest_situation() -> Optional[dict]:
        """The most recent situation update, or `null` if none has
        arrived. `null` is a normal answer -- capture may simply not be
        running -- so the recall path treats it as "no moment", not as an
        error.
        """
        current = app.state.latest_situation
        return current.model_dump(mode="json") if current is not None else None

    @app.get("/turns")
    def turns_since(since: Optional[str] = None) -> dict:
        """Speech turns that started after `since` (ISO 8601), oldest
        first -- "what follows the press" (09-10). Screen text is not
        included: the button is about what was said. An empty list is a
        normal answer while nobody has spoken yet.
        """
        try:
            when = parse_since(since)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"since": when.isoformat(), "turns": recent_turns.since(when)}

    @app.get("/episodes")
    def episodes_between(since: Optional[str] = None, until: Optional[str] = None, limit: int = 300) -> dict:
        """Every episode that overlaps [since, until], oldest first, as a
        digest (episode_digest.py): the time, the apps and window titles,
        what was said. Written ones from the episode store and ones still
        waiting in the write queue alike, so "today" is complete before the
        nightly writer has run (2026-09-28: "what did I do yesterday").
        """
        try:
            start = parse_since(since)
            end = parse_since(until) if until else clock()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        found = list(getattr(episode_store, "between", lambda a, b: [])(start, end)) + queue.between(start, end)
        items = digests(found, limit=max(1, min(limit, 1000)))
        return {"since": start.isoformat(), "until": end.isoformat(), "count": len(items), "episodes": items}

    @app.get("/search")
    def search(
        q: str = "",
        k: Optional[int] = None,
        floor: float = 0.0,
        include_superseded: bool = False,
    ) -> dict[str, list[dict]]:
        """The store's ranking with its own score on every result, cut at
        the similarity `floor` and at `k` -- architecture.md section 6:
        the floor lives here so recall and action cannot drift apart on
        what counts as relevant. Before this, `/search` ignored `k` and
        returned the whole corpus unscored, and the recall path ranked by
        list position (docs/experiments/memory/evaluation-review.md, A3/A4).
        `floor` defaults to 0 = no floor; `MEMORY_API_SIMILARITY_FLOOR`
        sets the server default.
        """
        floor = floor if floor > 0 else float(os.environ.get("MEMORY_API_SIMILARITY_FLOOR", "0") or 0)
        filters = {"include_superseded": include_superseded}
        t0 = time.perf_counter()
        scored = store.search_scored(q, filters)
        # A claim store answers in milliseconds; the wiki spends a model
        # call reading its index (`last_selected_by` says whether it did).
        logger.info("search: %d results in %.2fs%s q=%r", len(scored), time.perf_counter() - t0,
                    f" (wiki selected_by={store.last_selected_by})" if hasattr(store, "last_selected_by") else "", q[:80])
        results = [
            {**claim.model_dump(mode="json"), "score": round(score, 4)}
            for claim, score in scored
            if score >= floor
        ]
        if k is not None and k >= 0:
            results = results[:k]
        return {"results": results}

    @app.get("/versions")
    def versions(ids: str = "") -> dict:
        """The version of each claim named in `ids` (comma-separated), for
        the assistant's lifecycle ledger: a card rests on the claims it
        cites, and must not be acted on once one of them changed.

        A version is what the store already keeps that changes when a claim
        does: its `timestamp` (a wiki page's is the time of its last
        rewrite; the id stays, since it is derived from the page's name) and
        its `status` (a claim another one superseded). Ids the store does
        not hold come back under `missing`, so the reply names every id
        that was asked and nothing else.
        """
        wanted = [i for i in (part.strip() for part in ids.split(",")) if i]
        # The wiki lists its pages; a claim store lists everything it holds
        # for the empty query.
        listing = getattr(store, "claims", None)
        held = listing() if callable(listing) else store.search("", {"include_superseded": True})
        known = {str(claim.id): f"{claim.timestamp.isoformat()} {claim.status}" for claim in held}
        return {"versions": {i: known[i] for i in wanted if i in known}, "missing": [i for i in wanted if i not in known]}

    @app.get("/overview")
    def overview() -> dict[str, str]:
        """The memory's own map of itself (the wiki's overview page), or an
        empty text for a store that has none. Read by the assistant's
        answer step as course-level context; never a search result."""
        text = getattr(store, "overview_text", lambda: "")()
        return {"text": text or ""}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
