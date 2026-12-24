"""The **press window** -- the speech a press is about.

**Behind the press first, then ahead of it** (2026-09-23).

09-10 set the model: "In normal conversation the user presses a button
and keeps talking; the question is taken from what follows the press."
That is still served -- but it is not how the button gets used. You hear
something, you do not catch it, you press. The hotkey did the opposite,
so pressing about something just said meant waiting 45 s for a future
that never came, and only then falling back to the past.

So: the last `lookback_seconds` of speech before the press is the
question when there is any, and what follows it is the question when
there is not. The two models do not conflict -- press and keep talking
and there is simply nothing behind you. `GET /turns?since=` serves both
from the same ring; this module decides when enough has arrived.

Speech already finished is answered at once. Speech still arriving gets
`settle_seconds` for its tail to come down the capture chain, which
delivers a second or two after the words were spoken.

Three stops for what follows, first one wins:

  1. **pause**  -- at least one turn arrived and none started within
                   `pause_seconds` of the last one's end (the speaker
                   stopped);
  2. **cap**    -- `max_seconds` of speech, measured on the turns' own
                   timestamps, not the wall clock (a long question is
                   cut, not waited for);
  3. **deadline** -- `deadline_seconds` of wall clock with nothing at
                   all: the capture chain delivers a turn some seconds
                   after it was spoken (window-buffer poll + forwarder
                   poll), and if nothing has come by then the press is
                   answered from what was said *before* it, and the
                   trace says so. A press is never dead.

Wall-clock waiting happens only here, through an injected clock and
sleeper, so the tests script a turn stream and never sleep.
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Protocol

import httpx
from pydantic import BaseModel

from ..models import Situation

logger = logging.getLogger(__name__)


class TurnFeed(Protocol):
    def since(self, when: datetime) -> list[dict[str, Any]]: ...


class TurnsClient:
    """memory-api's `GET /turns?since=`, HTTP only -- the same boundary
    rule `LiveTranscriptSource` follows. A failed call is an empty list:
    the window then runs to its deadline and falls back."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 5.0,
                 client: Optional[httpx.Client] = None) -> None:
        self.base_url = base_url or os.environ.get(
            "ASSISTANT_MEMORY_API_BASE_URL", "http://localhost:8000"
        )
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def since(self, when: datetime) -> list[dict[str, Any]]:
        try:
            response = self._client.get("/turns", params={"since": when.isoformat()})
            response.raise_for_status()
            return list(response.json().get("turns", []))
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.warning("TurnsClient: %s: %s", self.base_url, exc)
            return []


class PressWindowResult(BaseModel):
    situation: Optional[Situation]
    stopped_by: str                 # pause | cap | deadline
    turns: int = 0
    speech_seconds: float = 0.0
    waited_ms: float = 0.0
    source: str                     # "after the press ..." | "before the press ..."


class PressWindow:
    def __init__(
        self,
        feed: TurnFeed,
        fallback: Optional[Callable[[], Optional[Situation]]] = None,
        pause_seconds: float = 2.5,
        max_seconds: float = 8.0,
        deadline_seconds: float = 25.0,
        # How far back "what was just said" reaches, and how long the
        # window waits for speech that is still coming down the capture
        # chain before answering on it (2026-09-23).
        lookback_seconds: float = 60.0,
        settle_seconds: float = 4.0,
        # The same wait, shorter, for the speech said in front of a card
        # (`collect_correction`). A Next that found nothing pays this in
        # full before falling back to the next ranked candidate, so it is
        # deliberately well under `settle_seconds`.
        correction_settle_seconds: float = 1.5,
        correction_deadline_seconds: float = 20.0,
        poll_seconds: float = 1.0,
        nudge: Optional[Callable[[datetime, datetime], Any]] = None,
        nudge_prefill_seconds: float = 10.0,
        nudge_lag_seconds: float = 3.0,
        nudge_every_seconds: float = 10.0,
        nudge_max_calls: int = 4,
        nudge_submit: Optional[Callable[..., Any]] = None,
        # The chunks behind a span and their status (`GET /audio/chunks`),
        # so the window waits for the words rather than for a clock
        # (2026-09-27: "we know the person talked before the press,
        # and we have to wait for it"). None: the clocks above decide.
        chunks: Optional[Callable[[datetime, datetime], list[dict[str, Any]]]] = None,
        transcript: Optional[Callable[[datetime, datetime], list[dict[str, Any]]]] = None,
        # Cut the open audio segment at the press (`POST /audio/flush`,
        # 2026-09-29): the chunk holding the press closes at once instead of
        # up to a chunk later. None: wait for it, as before.
        flush: Optional[Callable[[], Any]] = None,
        chunk_seconds: float = 10.0,
        transcribe_wait_seconds: float = 45.0,
        on_phase: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.feed = feed
        self.fallback = fallback
        self.pause_seconds = pause_seconds
        self.max_seconds = max_seconds
        self.deadline_seconds = deadline_seconds
        self.lookback_seconds = lookback_seconds
        self.settle_seconds = settle_seconds
        self.correction_settle_seconds = correction_settle_seconds
        # How long a Regenerate waits for what was said to the card to be
        # transcribed (2026-09-27). Capture runs in batch mode: a 10 s chunk
        # closes, then the nudge transcribes it, then the chain delivers it
        # -- 1.5 s never saw a word of it, so every Regenerate fell through to
        # the next candidate ("remove 32 and write 48" answered with an
        # unrelated page). Twelve seconds covers a chunk plus the chain;
        # a Regenerate with nothing said pays it once, then falls back.
        self.correction_deadline_seconds = correction_deadline_seconds
        self.poll_seconds = poll_seconds
        # With capture in batch mode the sweep leaves the last ten minutes
        # untranscribed, which is exactly the stretch a press asks about.
        # `nudge` transcribes that window on demand; it is persisted, so
        # the turns still arrive through the ordinary chain and every stop
        # condition below is untouched (2026-09-22).
        self.nudge = nudge
        # One chunk duration, so the chunk that was still open when the
        # button went down is covered once it closes.
        self.nudge_prefill_seconds = nudge_prefill_seconds
        # Only the closed chunk is on disk; asking for the open one is a
        # wasted call.
        self.nudge_lag_seconds = nudge_lag_seconds
        # One chunk duration between calls, and a hard cap. The window
        # polls every second, and a slice narrower than a chunk can never
        # contain one: the first version advanced a cursor by the poll
        # interval and so asked 45 times per press for one second of
        # audio each, which could only ever transcribe nothing
        # (2026-09-22).
        self.nudge_every_seconds = nudge_every_seconds
        self.nudge_max_calls = nudge_max_calls
        # EXACT MODE (2026-09-27: "we HAVE TO wait for everything to
        # be transcribed and ready for the LLM at that time; a timeout only
        # to tell the user"). With `chunks` and `transcript` both given, the
        # words are read straight from screenpipe -- the source of truth --
        # and nothing is guessed: wait for the chunk holding the press to
        # close, transcribe every chunk behind the press (the retranscribe
        # call is synchronous: when it returns, they are done), then read
        # the text. No memory-api chain, no delivery lag, no window. The
        # one timeout left, `transcribe_wait_seconds`, is a failsafe for a
        # screenpipe that has stopped answering, and it is reported as
        # such, never as "nothing said".
        self.chunks = chunks
        self.transcript = transcript
        self.flush = flush
        self._read_failed = False
        self.chunk_seconds = chunk_seconds
        self.transcribe_wait_seconds = transcribe_wait_seconds
        # How long after the press a chunk may still appear before "capture
        # is not recording" is the honest answer: one chunk plus this.
        self.no_audio_grace_seconds = 5.0
        self.on_phase = on_phase
        self._phase: Optional[str] = None
        self._clock = clock
        self._sleep = sleep
        self._now = now
        self._pool: Optional[ThreadPoolExecutor] = None
        self._submit = nudge_submit

    def _say_phase(self, phase: str) -> None:
        if phase != self._phase:
            self._phase = phase
            if self.on_phase is not None:
                try:
                    self.on_phase(phase)
                except Exception:
                    pass

    @property
    def exact(self) -> bool:
        return self.chunks is not None and self.transcript is not None and self.nudge is not None

    def collect_exact(self, start: datetime, until: datetime, what: str, strict_start: bool = False) -> PressWindowResult:
        """Everything said in [start, until], from screenpipe itself, once
        every chunk in that span is transcribed. Deterministic:

        1. `listening` -- until the chunk that was open at `until` has
           closed (it appears in the chunk table). Chunks close on a fixed
           beat, so this is at most one chunk.
        2. `transcribing` -- one synchronous retranscribe of the span
           (`only_pending`); when it returns, every chunk behind `until`
           is transcribed or silent. Checked, and repeated once if not.
        3. the text of the span, read from screenpipe -- what exists is
           exactly what the LLM gets.

        `stopped_by` is `exact` (words), `silent` (every chunk transcribed,
        no words), `no audio` (no chunk ever closed: capture is not
        recording), `stuck` (chunks still pending after two tries, or the
        failsafe) or `unreadable` (screenpipe did not answer the reads): the
        last three are told to the person, never answered.

        2026-09-29: a failed read is never taken for an answer. The chunk
        table and the transcript came back as HTTP 500 (screenpipe's
        database pool was exhausted) and the press called that "nothing
        said ... every chunk transcribed", then answered the few lines it
        had.
        """
        started = self._clock()
        span_start = start - timedelta(seconds=self.chunk_seconds)
        self._say_phase("listening")
        flushed = False
        if self.flush is not None and (self._now() - until).total_seconds() < self.chunk_seconds:
            try:
                flushed = bool(self.flush())
            except Exception as exc:  # the press then waits for the chunk, as before
                logger.info("press window: flush failed: %s", exc)
        failed: Optional[str] = None
        self._read_failed = False
        while True:
            waited = self._clock() - started
            rows = self._chunks_or_empty(span_start, until)
            closed = any(_dt(str(r["timestamp"])) + timedelta(seconds=self.chunk_seconds) >= until for r in rows)
            if closed:
                break
            if (self._now() - until).total_seconds() >= self.chunk_seconds + self.no_audio_grace_seconds:
                failed = "unreadable" if self._read_failed else "no audio"
                break
            if waited >= self.transcribe_wait_seconds:
                failed = "stuck"
                break
            # After a flush the chunk is due within a moment: look often.
            self._sleep(min(self.poll_seconds, 0.25) if flushed else self.poll_seconds)
        if failed is None:
            self._say_phase("transcribing")
            for attempt in range(2):
                try:
                    self.nudge(span_start, until)  # synchronous: done when it returns
                except Exception as exc:
                    logger.info("press window: transcription call failed: %s", exc)
                self._read_failed = False
                rows = self._chunks_or_empty(span_start, until)
                behind = [r for r in rows if _dt(str(r["timestamp"])) <= until]
                if not self._read_failed and not any(str(r.get("status", "")) == "pending" for r in behind):
                    break
                if attempt == 1 or self._clock() - started >= self.transcribe_wait_seconds:
                    failed = "unreadable" if self._read_failed else "stuck"
                    break
        waited = self._clock() - started
        turns: list[dict[str, Any]] = []
        if failed is None:
            # Rows are chunk-grained: a 10 s chunk carries the chunk's start as
            # its time, so words said just after the card went up sit in a row
            # stamped before it. Any row whose chunk overlaps the span counts
            # (2026-09-27, 23:04: "There are not 32" was dropped that way and
            # only "actions there are 48 actions change it" reached the model).
            try:
                # `strict_start`: `start` is where the previous press's words ended,
                # and whisper gives a segment the end of its chunk, so the question
                # already answered reached past the cut by its end and was read
                # again (2026-10-13: "how many beta users ...; send Francesca ..."
                # merged into one request). A turn then counts only when it began
                # after the cut.
                turns = [t for t in self.transcript(span_start, until)
                         if (_dt(t["start_time"]) >= start if strict_start else _dt(t["end_time"]) > start)
                         and _dt(t["start_time"]) <= until and _has_words(t)]
            except Exception as exc:
                logger.info("press window: transcript read failed: %s", exc)
                failed = "unreadable"
        if failed is not None:
            source = (
                f"capture produced no audio for the seconds before the press ({what})" if failed == "no audio"
                else f"the words could not be read from capture ({what})" if failed == "unreadable"
                else f"transcription did not finish within {waited:.0f} s ({what})"
            )
            logger.info("press window: %s", source)
            return PressWindowResult(situation=None, stopped_by=failed, turns=0, speech_seconds=0.0,
                                     waited_ms=round(waited * 1000, 1), source=source)
        turns.sort(key=lambda t: _dt(t["start_time"]))
        if not turns:
            source = f"nothing said ({what}; every chunk transcribed)"
            logger.info("press window: %s (waited %.1f s)", source, waited)
            return PressWindowResult(situation=None, stopped_by="silent", turns=0, speech_seconds=0.0,
                                     waited_ms=round(waited * 1000, 1), source=source)
        speech = _speech_seconds(turns)
        text = "\n".join(_line(t) for t in turns)
        speakers = sorted({int(t["speaker_id"]) for t in turns if t.get("speaker_id") is not None})
        source = f"{what}: {len(turns)} turn{'s' if len(turns) != 1 else ''}, {speech:.1f} s, every chunk transcribed"
        logger.info("press window: %s (waited %.1f s)", source, waited)
        return PressWindowResult(
            situation=Situation(as_of=until, since=start, active_speaker_ids=speakers, recent_transcript=text),
            stopped_by="exact", turns=len(turns), speech_seconds=round(speech, 1),
            waited_ms=round(waited * 1000, 1), source=source,
        )

    def _chunks_or_empty(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        try:
            return list(self.chunks(start, end)) if self.chunks else []
        except Exception as exc:  # told to the person as "unreadable", never raised into a press
            logger.info("press window: chunk status failed: %s", exc)
            self._read_failed = True
            return []

    def collect_correction(self, start: datetime, until: Optional[datetime] = None) -> PressWindowResult:
        """What was said between a card going up and the press that
        followed it (2026-09-23).

        This is Next's question. The user is looking at an answer and
        reacting to it -- "not that one", "add Mirna as well" -- and that
        speech is worth more than anything retrieved before the card
        existed.

        Same delivery problem as `collect`'s look-back and the same shape
        of answer: everything here is already finished being said, so what
        is waited for is the capture chain, never the speaker. A short
        wait, because a Next that finds nothing pays it before falling
        back to the next ranked candidate, and that fallback should feel
        immediate.

        `situation is None` means nothing was said -- an ordinary Next.
        """
        until = until or self._now()
        if self.exact:
            result = self.collect_exact(start, until, "said to the card")
            if result.stopped_by == "exact":
                return result.model_copy(update={"stopped_by": "correction"})
            return result
        started = self._clock()
        nudged_at: Optional[float] = None
        nudges = 0
        pending: Optional[Future] = None
        while True:
            said = [t for t in self.feed.since(start) if _dt(t["start_time"]) > start]
            waited = self._clock() - started
            if said:
                speech = _speech_seconds(said)
                last_end = max(_dt(t["end_time"]) for t in said)
                # The tail has arrived (it runs up to the press), or we have
                # given the chain its time: either way, answer on it.
                if (until - last_end).total_seconds() <= self.pause_seconds or waited >= self.correction_settle_seconds:
                    text = "\n".join(_line(t) for t in said)
                    speakers = sorted({int(t["speaker_id"]) for t in said if t.get("speaker_id") is not None})
                    source = f"said to the card: {len(said)} turn{'s' if len(said) != 1 else ''}, {speech:.1f} s"
                    logger.info("correction window: %s (waited %.1f s)", source, waited)
                    return PressWindowResult(
                        situation=Situation(as_of=until, active_speaker_ids=speakers, recent_transcript=text),
                        stopped_by="correction", turns=len(said), speech_seconds=round(speech, 1),
                        waited_ms=round(waited * 1000, 1), source=source,
                    )
            if waited >= self.correction_deadline_seconds:
                # Logged as loudly as the hit. "Nothing in the log" read the
                # same whether the window had found nothing or never run at
                # all, and that cost a day on the press nudge (2026-09-22).
                logger.info("correction window: nothing said to the card (waited %.1f s)", waited)
                return PressWindowResult(
                    situation=None, stopped_by="silent", turns=0, speech_seconds=0.0,
                    waited_ms=round(waited * 1000, 1), source="nothing said to the card",
                )
            if not said:
                # The same on-demand transcription the press itself uses: the
                # words are on disk, untranscribed until asked for (2026-09-27).
                nudged_at, nudges, pending = self._nudge(start, nudged_at, nudges, pending)
            self._sleep(self.poll_seconds)

    def collect(self, pressed_at: Optional[datetime] = None, not_before: Optional[datetime] = None) -> PressWindowResult:
        """`not_before`: where the previous press's words ended. Words already
        answered are not read again (2026-09-29: "who first described ELIZA",
        asked and answered, came back inside the next press's minute and was
        merged into its question)."""
        pressed_at = pressed_at or self._now()
        since = pressed_at - timedelta(seconds=self.lookback_seconds)
        cut = False
        if not_before is not None and since < not_before < pressed_at:
            since = not_before
            cut = True
        if self.exact:
            # What was said before the press, exactly (2026-09-27): every
            # chunk of the look-back transcribed, then read. Words answer;
            # a failure is reported; silence falls through to the forward
            # wait below (press and keep talking, 09-10).
            exact = self.collect_exact(since, pressed_at, "before the press", strict_start=cut)
            if exact.stopped_by == "exact":
                return exact.model_copy(update={"stopped_by": "before the press"})
            if exact.stopped_by in ("no audio", "stuck", "unreadable"):
                return exact
        started = self._clock()
        turns: list[dict[str, Any]] = []
        nudged_at: Optional[float] = None
        nudges = 0
        pending: Optional[Future] = None

        while True:
            delivered = self.feed.since(since)
            before = [t for t in delivered if _dt(t["start_time"]) <= pressed_at]
            turns = [t for t in delivered if _dt(t["start_time"]) > pressed_at]
            waited = self._clock() - started

            # What was said BEFORE the press is the question (2026-09-23).
            #
            # 09-10 set the model as "press and keep talking", and that is
            # still served below -- but it is not how this gets used: you
            # hear something, you do not catch it, you press. The hotkey
            # did the opposite, which left pressing about the past
            # waiting 45 s for a future that never comes.
            # Looking back first costs the other model nothing: press and
            # keep talking and there is simply nothing behind you.
            if before:
                speech = _speech_seconds(before)
                last_end = max(_dt(t["end_time"]) for t in before)
                # The question is finished being said -- everything behind
                # the press is in the past -- so what we are waiting for is
                # DELIVERY, not the speaker. We have the whole of it once
                # the delivered speech runs up to the press itself; short
                # of that, give the chain `settle_seconds` to finish, or a
                # half-delivered sentence gets answered (2026-09-23).
                have_tail = (pressed_at - last_end).total_seconds() <= self.pause_seconds
                # With the chunk feed the wait is for the words, not the
                # clock: everything behind the press is transcribed or
                # silent, then answer (2026-09-27). Without it, the old
                # settle_seconds.
                if have_tail or speech >= self.max_seconds or waited >= self.settle_seconds:
                    return self._after(pressed_at, before, "before the press", speech, waited)

            elif turns:
                speech = _speech_seconds(turns)
                if speech >= self.max_seconds:
                    return self._after(pressed_at, turns, "cap", speech, waited)
                # The pause is measured against what has been *delivered*:
                # the last turn's end, seen from now. Delivery lag makes
                # this generous, never premature.
                last_end = max(_dt(t["end_time"]) for t in turns)
                if (self._now() - last_end).total_seconds() >= self.pause_seconds:
                    return self._after(pressed_at, turns, "pause", speech, waited)
            if waited >= self.deadline_seconds:
                break
            if not before and not turns:
                nudged_at, nudges, pending = self._nudge(pressed_at, nudged_at, nudges, pending)
            self._sleep(self.poll_seconds)

        waited = self._clock() - started
        if turns:
            return self._after(pressed_at, turns, "deadline", _speech_seconds(turns), waited)

        before = self.fallback() if self.fallback else None
        if before is not None and not before.is_empty():
            source = f"before the press (nothing followed within {self.deadline_seconds:g} s)"
        else:
            before = None
            source = f"nothing said within {self.deadline_seconds:g} s of the press"
        logger.info("press window: %s", source)
        return PressWindowResult(
            situation=before, stopped_by="deadline", turns=0, speech_seconds=0.0,
            waited_ms=round(waited * 1000, 1), source=source,
        )

    def _nudge(
        self,
        pressed_at: datetime,
        last_at: Optional[float],
        calls: int,
        pending: Optional[Future],
    ) -> tuple[Optional[float], int, Optional[Future]]:
        """Ask for the whole window so far, now and then.

        The span always runs from one chunk before the press to a lag
        behind the clock, so a chunk that closes late is still picked up;
        `only_pending` makes the overlap free, since a chunk already
        transcribed is skipped. Spacing the calls a chunk apart is what
        keeps that from being wasteful."""
        if self.nudge is None or calls >= self.nudge_max_calls:
            return last_at, calls, pending
        if pending is not None and not pending.done():
            return last_at, calls, pending
        now = self._clock()
        if last_at is not None and now - last_at < self.nudge_every_seconds:
            return last_at, calls, pending
        # Reach back as far as the lookback does: the audio the press is
        # about is behind it, and in batch mode it is on disk untranscribed.
        start = pressed_at - timedelta(seconds=max(self.nudge_prefill_seconds, self.lookback_seconds))
        end = self._now() - timedelta(seconds=self.nudge_lag_seconds)
        if end <= start:
            return last_at, calls, pending
        return now, calls + 1, self._run(start, end)

    def _run(self, start: datetime, end: datetime) -> Optional[Future]:
        def call() -> Any:
            try:
                return self.nudge(start, end) if self.nudge else None
            except Exception as exc:  # a press is never broken by the nudge
                logger.info("press window: nudge failed: %s", exc)
                return None

        if self._submit is not None:
            return self._submit(call)
        if self._pool is None:
            # One worker: the in-flight check above plus a single worker
            # means screenpipe is never asked to transcribe two windows of
            # the same press at once.
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="press-nudge")
        return self._pool.submit(call)

    def _after(self, pressed_at: datetime, turns: list[dict[str, Any]], stopped_by: str,
               speech: float, waited: float) -> PressWindowResult:
        text = "\n".join(_line(t) for t in turns)
        speakers = sorted({int(t["speaker_id"]) for t in turns if t.get("speaker_id") is not None})
        source = (
            f"after the press: {len(turns)} turn{'s' if len(turns) != 1 else ''}, "
            f"{speech:.1f} s, stopped by {stopped_by}"
        )
        logger.info("press window: %s (waited %.1f s)", source, waited)
        return PressWindowResult(
            situation=Situation(as_of=pressed_at, active_speaker_ids=speakers, recent_transcript=text),
            stopped_by=stopped_by, turns=len(turns), speech_seconds=round(speech, 1),
            waited_ms=round(waited * 1000, 1), source=source,
        )


# Whisper's hallucinations: fluent sentences it writes for noise, music or
# speech in a language it was told was not there (2026-09-29, a Turkish
# conversation heard as English: "I want to make a video of the video",
# "I'm sorry. I'm sorry. I'm sorry.", "I'm going to see you"). Known ones are
# cut; any sentence said three times over in one row is too.
_HALLUCINATIONS = {
    "thank you", "thank you very much", "thanks for watching", "thank you for watching", "please subscribe",
    "subtitles by the amara.org community", "you", "bye", "bye bye", "make a video of the video",
    "i want to make a video of the video", "i'm going to see you", "i'm sorry", "see you next time",
    "i'll see you next time", "thank you so much for watching", "don't forget to subscribe",
}


def clean_hallucinations(text: str) -> str:
    """A row's text without whisper's hallucinated sentences."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", str(text or "")) if p.strip()]
    norm = lambda x: re.sub(r"[^a-z' ]+", "", x.lower()).strip()  # noqa: E731
    counts: dict[str, int] = {}
    for p in parts:
        counts[norm(p)] = counts.get(norm(p), 0) + 1
    kept = [p for p in parts if norm(p) not in _HALLUCINATIONS and counts[norm(p)] < 3]
    out = " ".join(kept)
    # "I don't know what the notification is I don't know what the notification is"
    half = len(out) // 2
    if half > 10 and out[:half].strip().lower() == out[half:].strip().lower():
        out = out[:half].strip()
    return out


def _has_words(turn: dict[str, Any]) -> bool:
    """A transcription row with letters or digits in it once whisper's
    hallucinations are cut; whisper writes "." or "..." for a chunk it heard
    nothing in."""
    return any(ch.isalnum() for ch in clean_hallucinations(str(turn.get("text", ""))))


def _speech_seconds(turns: list[dict[str, Any]]) -> float:
    first = min(_dt(t["start_time"]) for t in turns)
    last_end = max(_dt(t["end_time"]) for t in turns)
    return (last_end - first).total_seconds()


def _line(turn: dict[str, Any]) -> str:
    """One transcript line. The person's microphone is `you:` whatever the
    diarizer called it, system audio is `heard:` unless it has a speaker
    label (2026-09-28: the request is the person's words, and without this
    a trailing "Yes." from anyone was taken for it)."""
    device = str(turn.get("device_type") or "").lower()
    text = clean_hallucinations(str(turn.get("text", "")).strip())
    if device == "input":
        return f"you: {text}"
    label = turn.get("speaker_label") or (
        f"speaker {turn['speaker_id']}" if turn.get("speaker_id") is not None else None
    )
    if not label and device == "output":
        label = "heard"
    return f"{label}: {text}" if label else text


def _dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        when = value
    else:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)
