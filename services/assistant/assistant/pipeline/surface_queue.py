"""The **Recall queue** and **Proposal queue** boxes -- "one at a time".

One module, because they are one box drawn on two diagrams with the same
label. Both say "one at a time"; the action diagram adds "at a pause",
which is the Pause gate recall draws separately (see `pause_gate.py`).

Three jobs:

**One at a time.** architecture.md section 8's answer to "the situation
is continuous, so recall could fire constantly". Only one surfaceable is
live; anything offered while one is live waits behind it.

**Expiry.** Section 7: a surface "expires on its own, so a card for a
moment that has passed is withdrawn rather than left on screen". An
entry whose moment passed while it waited is dropped and recorded as
expired, never shown late.

**Next candidate.** 08-27: "Retrieved suggestions should be ranked. If
the first result is not useful, the system can surface another
candidate." So the queue keeps an entry's *remaining ranked candidates*
and composes the next one lazily, on dismissal -- without re-querying
memory, and without paying to compose candidates nobody ever sees.

    Lazy on purpose: composing every candidate up front would spend one
    T2 slot-filling call per candidate to show one of them.

**The two paths differ here, and the difference is real.** Advancing to
the next candidate is a *recall* idea: a card shows one claim, so the
next claim is a genuinely different answer to the same moment. An action
proposal is composed from several claims at once, so there is no "next
one" -- dismissing a draft means rejecting it, which is what the confirm
gate already does, with an outcome recorded. Hence `advance_on_dismiss`,
true for recall and false for action. Forcing symmetry here would invent
a behaviour neither the diagrams nor the meeting notes ask for.

**The press (09-10).** "One press -> one answer; press again -> the next
answer, three at most; a TikTok-style skip." The queue owns that state
machine so the page cannot drift from it: `advance()` is the second and
third press -- the next ranked candidate for the same moment, no query
-- and refuses at `max_answers`, recording the entry as exhausted;
`skip()` ends the press outright, dropping the remaining candidates. The
next press after either starts a new query.

**One card on screen, whichever path (2026-10-19).** Requirement: "we have to
show 1 card at a time regardless of being a recall or action." The two
queues each kept one card live, so after a proactive call the answer to the
chat question and the email were on screen together. `share_slot()` links
them: a queue promotes only while its peer has nothing live, and when the
screen frees, the card offered first, of either path, goes next. A press
(user-initiated) still takes the floor, from the other path's card too.

**When an unasked card may be shown (2026-11-15)** is asked of the
initiative policies (`initiative.py`), wherever the Pause gate was asked:
`_hold`. What the person asked for is never held, whatever a policy says. A
hold with `keep_alive` keeps a waiting card past its lifetime, which starts
again when the hold ends or the card is shown; one with `key_releasable`
lets a key press bring it up (`held`, `release`).

**What became of a card is the lifecycle ledger's to keep (2026-11-15).**
The queue decides what is on screen; every record it makes is reported to
the ledger (`lifecycle.py`), which holds the candidate's state: waiting,
shown, or over (dismissed, expired, withdrawn, superseded). A revision is
the same candidate at its next revision (`revise`).
"""

from __future__ import annotations

import itertools
import logging
import time
from datetime import datetime, timezone
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field

from ..models import Intent, RankedClaim, Surfaceable
from .initiative import Decision, InitiativeContext, PolicyChain, default_chain
from .lifecycle import LifecycleLedger
from .pause_gate import PauseGate
from .stages import Composer

logger = logging.getLogger(__name__)

Disposition = Literal["queued", "live", "dismissed", "expired", "exhausted"]
# What a record means for the candidate, unless the caller says otherwise
# (a card taken back is "withdrawn", one a new request replaced "superseded").
_STATE = {"queued": "held", "live": "open", "dismissed": "rejected", "expired": "expired", "exhausted": "rejected"}

# The order cards were offered in, across both queues: when the one slot on
# screen frees, the oldest waiting card of either path goes next.
_OFFERED = itertools.count()


class QueueRecord(BaseModel):
    """What happened to one offered surfaceable. Cheap engagement data,
    and the seed of the ranking feedback loop 08-20/08-27 describe --
    which candidate was shown, which was dismissed, how deep into the
    ranking the useful one was.
    """

    surface_id: str
    intent_id: str
    kind: str
    component: str = ""   # an action card's skill component (EmailDraft, Note, ...); "" for a recall card
    disposition: Disposition
    candidate_rank: int
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    reason: str = ""


class _Entry:
    """One offer: the composed surfaceable plus everything needed to
    compose the next candidate if this one is dismissed.
    """

    def __init__(
        self,
        intent: Intent,
        surfaceable: Surfaceable,
        remaining: list[RankedClaim],
        composer: Composer,
        candidate_rank: int,
        ranked: Optional[list[RankedClaim]] = None,
    ) -> None:
        self.intent = intent
        self.surfaceable = surfaceable
        self.remaining = remaining
        # Every claim the card was composed from: a Regenerate hands them to the
        # model with the card, so a revision rests on memory too (2026-09-29).
        self.ranked = list(ranked or [])
        self.composer = composer
        self.candidate_rank = candidate_rank
        self.offered = next(_OFFERED)
        # When this card reached the user. Next reasons over what was said
        # between then and the press (2026-09-23), so it is the start of
        # the correction window, not bookkeeping.
        self.live_since: Optional[datetime] = None
        # When it was offered (the policies' `waiting_since`), and whether a
        # policy held it with keep_alive: its lifetime then starts again.
        self.waiting_since: Optional[datetime] = None
        self.renew = False


class SurfaceQueue:
    def __init__(
        self,
        pause_gate: Optional[PauseGate] = None,
        advance_on_dismiss: bool = True,
        clear_on_empty_offer: bool = False,
        max_waiting: int = 8,
        max_answers: int = 3,
        clock: Callable[[], float] = time.monotonic,
        on_record: Optional[Callable[[QueueRecord, Intent, Surfaceable], None]] = None,
        policies: Optional[PolicyChain] = None,
        now: Optional[Callable[[], datetime]] = None,
        ledger: Optional[LifecycleLedger] = None,
    ) -> None:
        # Told what became of every card (lifecycle.py); None = nobody keeps it.
        self.ledger = ledger
        # Told of every record as it is made, with the intent behind it
        # (study mode's interaction log, pipeline/study_log.py). None = nobody.
        self.on_record = on_record
        self.pause_gate = pause_gate or PauseGate()
        # The initiative policies (initiative.py); none given = today's two,
        # built on the pause gate. `now` is the clock expiry and the policies
        # read: the module's `_now` (looked up at each call) unless injected.
        self.policies = policies or default_chain(self.pause_gate)
        self._now = now or (lambda: _now())
        self.advance_on_dismiss = advance_on_dismiss
        # Recall: a still-valid card stays up when a new run composes
        # nothing -- the card reports what is live. Action: a proposal
        # answers one request, so when a new request produces nothing the
        # earlier proposal must not stand in for it.
        self.clear_on_empty_offer = clear_on_empty_offer
        self.max_waiting = max_waiting
        self.max_answers = max_answers
        self._clock = clock
        self._live: Optional[_Entry] = None
        self._waiting: list[_Entry] = []
        self.records: list[QueueRecord] = []
        # The other path's queue when the two share one slot on screen
        # (`share_slot`); None = this queue alone decides.
        self.peer: Optional["SurfaceQueue"] = None

    # -- offering ---------------------------------------------------

    def offer(
        self,
        intent: Intent,
        surfaceable: Optional[Surfaceable],
        ranked: list[RankedClaim],
        composer: Composer,
    ) -> Optional[Surfaceable]:
        """Offer a composed surfaceable. Returns what is live now, which
        may be something offered earlier, or nothing at all if the pause
        gate is closed.
        """
        if surfaceable is None:
            if self.clear_on_empty_offer and intent.user_initiated and self._live is not None:
                # The user asked and got nothing: the card from the earlier
                # request must not stand in as the answer to this one.
                self._record(self._live, "dismissed", "superseded by a new request", "superseded")
                self._live = None
            return self.current()

        entry = _Entry(intent, surfaceable, list(ranked[1:]), composer, candidate_rank=1, ranked=ranked)
        entry.waiting_since = self._now()

        if intent.user_initiated and self._live is not None:
            # The user just asked for something. Holding the new answer
            # behind a card from an earlier press is the wrong way round:
            # a user-initiated offer takes the floor.
            self._record(self._live, "dismissed", "superseded by a new request", "superseded")
            self._live = None
        if intent.user_initiated and self.peer is not None and self.peer._live is not None:
            # ... and from the other path's card: one card on screen.
            self.peer._record(self.peer._live, "dismissed", "superseded by a new request", "superseded")
            self.peer._live = None

        if self._live is None and self._hold(entry) is None and self._slot_free() \
                and (intent.user_initiated or self.peer is None or not self.peer._first_before(entry)):
            return self._promote(entry)

        if len(self._waiting) >= self.max_waiting:
            # Drop the oldest waiting entry rather than the new one: an
            # older card is closer to having missed its moment anyway.
            dropped = self._waiting.pop(0)
            self._record(dropped, "expired", "evicted -- queue full")

        self._waiting.append(entry)
        self._record(entry, "queued")
        return self.current()

    # -- reading ----------------------------------------------------

    def current(self) -> Optional[Surfaceable]:
        """What is in front of the user right now, promoting from the
        waiting list if the live entry expired or the gate has opened.
        """
        self._expire_live()
        self._expire_waiting()

        if self._live is None:
            self._promote_next()

        return self._live.surfaceable if self._live else None

    def waiting_count(self) -> int:
        self._expire_waiting()
        return len(self._waiting)

    def holds(self, surface_id: str) -> bool:
        """Whether this card is here, live or waiting: the dismiss route
        asks before acting, so a close meant for the other queue's card
        leaves this one alone (2026-10-19)."""
        self._expire_live()
        self._expire_waiting()
        if self._live is not None and str(self._live.surfaceable.id) == surface_id:
            return True
        return any(str(e.surfaceable.id) == surface_id for e in self._waiting)

    def live_moment_since(self):
        """When the live card's moment began (its press window's start):
        the person's words since then are the question, never evidence."""
        return self._live.intent.situation.since if self._live else None

    def live_moment(self) -> Optional[str]:
        """The transcript the live card answers, so a press can tell "next
        answer for this moment" from "a new moment" (2026-09-16)."""
        self._expire_live()
        return self._live.intent.situation.recent_transcript if self._live else None

    def live_claims(self) -> list[str]:
        """What memory held for the live card: the claims it was composed from."""
        self._expire_live()
        return [c.text for c in self._live.ranked] if self._live else []

    def live_since(self) -> Optional[datetime]:
        """When the live card went up. `None` when nothing is live -- the
        window Next asks about starts here (2026-09-23)."""
        self._expire_live()
        return self._live.live_since if self._live else None

    def live_rank(self) -> int:
        """How many answers this press has shown so far: the rank of the
        live card, 0 when nothing is live."""
        self._expire_live()
        return self._live.candidate_rank if self._live else 0

    # -- dismissing -------------------------------------------------

    def dismiss(self, surface_id: str, reason: str = "") -> Optional[Surfaceable]:
        """"Not useful." Records it, then -- on the recall path -- composes
        the next ranked candidate for the same moment, with no second
        query to memory.
        """
        if self._live is None or str(self._live.surfaceable.id) != surface_id:
            return self.current()

        entry = self._live
        self._record(entry, "dismissed", reason)
        self._live = None

        if self.advance_on_dismiss:
            promoted = self._compose_next(entry)
            if promoted is not None:
                return promoted

        return self.current()

    def withdraw(self, surface_id: str, reason: str = "withdrawn") -> bool:
        """Take a card back unseen, or off the screen: the proactive loop's
        merge (2026-10-15) replaces two waiting cards for one recipient with
        one. True when the card was here."""
        if self._live is not None and str(self._live.surfaceable.id) == surface_id:
            self._record(self._live, "dismissed", reason, "withdrawn")
            self._live = None
            return True
        for entry in self._waiting:
            if str(entry.surfaceable.id) == surface_id:
                self._waiting.remove(entry)
                self._record(entry, "dismissed", reason, "withdrawn")
                return True
        return False

    def held(self, key_releasable: bool = False) -> list[tuple[int, str, Decision]]:
        """The waiting cards a policy holds now, oldest first, as (the order
        it was offered in, its id, the decision); with `key_releasable`, only
        those a key press may bring up with `release`. Expires nothing."""
        found = [(e.offered, str(e.surfaceable.id), hold) for e in self._waiting if (hold := self._hold(e)) is not None]
        return [h for h in found if h[2].key_releasable] if key_releasable else found

    def release(self, wanted: Callable[[Surfaceable], bool]) -> Optional[Surfaceable]:
        """A press brings up a card made earlier and kept back (the press
        condition, 2026-10-19): the oldest waiting card `wanted` accepts,
        past the pause gate -- the press is the person asking for it.
        Nothing when a card is on screen, here or on the other path, or
        when no waiting card fits."""
        self._expire_live()
        self._expire_waiting()
        if self._live is not None or not self._slot_free():
            return None
        for entry in self._waiting:
            if wanted(entry.surfaceable):
                self._waiting.remove(entry)
                return self._promote(entry)
        return None

    def advance(self, surface_id: str) -> Optional[Surfaceable]:
        """Press again: the next ranked candidate for the same moment,
        composed from what was already retrieved. At `max_answers` the
        press is spent -- the card is withdrawn as exhausted and nothing
        is composed, so the next press starts a new query.
        """
        if self._live is None or str(self._live.surfaceable.id) != surface_id:
            return self.current()

        entry = self._live
        self._live = None
        if entry.candidate_rank >= self.max_answers:
            self._record(entry, "exhausted", f"{self.max_answers} answers shown for this press")
            return self.current()

        self._record(entry, "dismissed", "next")
        promoted = self._compose_next(entry)
        return promoted if promoted is not None else self.current()

    def skip(self, surface_id: str) -> Optional[Surfaceable]:
        """The TikTok gesture: this card goes away and so does the rest
        of the press. Whatever was waiting behind it may come forward.
        """
        if self._live is None or str(self._live.surfaceable.id) != surface_id:
            return self.current()

        entry = self._live
        self._live = None
        entry.remaining = []
        self._record(entry, "dismissed", "skip")
        return self.current()

    def revise(self, surface_id: str, revised: Surfaceable, moment: Optional[str] = None,
               reason: str = "revised on what was said") -> Optional[Surfaceable]:
        """Regenerate with words about the card (2026-09-27): the same entry --
        same intent, same remaining candidates, same rank -- with a new
        surfaceable. Not an answer spent: the cap stops a press grinding
        through stale candidates, and this is the same answer put right.
        `moment`, when given, becomes the transcript the entry answers, so
        a further Regenerate merges on top of the corrected minute, not the
        original one. Recording it "live" again re-stamps `live_since`, so
        the next correction window starts at the revised card.
        """
        if self._live is None or str(self._live.surfaceable.id) != surface_id:
            return self.current()
        old = self._live
        if self.ledger is not None:
            # the same candidate at its next revision, before the old card's record
            self.ledger.revise(old.surfaceable, revised)
        self._record(old, "dismissed", reason)
        intent = old.intent
        if moment is not None:
            intent = old.intent.model_copy(
                update={"situation": old.intent.situation.model_copy(update={"recent_transcript": moment})}
            )
        self._live = _Entry(intent, revised, old.remaining, old.composer, old.candidate_rank, ranked=old.ranked)
        self._record(self._live, "live")
        return revised

    def _compose_next(self, entry: _Entry) -> Optional[Surfaceable]:
        while entry.remaining:
            candidates = entry.remaining
            nxt = entry.composer(entry.intent, candidates)
            entry.remaining = candidates[1:]
            # The rank is the number of ANSWERS shown, not candidates
            # tried. Until 2026-09-26 every candidate the composer refused
            # counted too: the tour's second press showed "answer 6 of 3"
            # after one Next walked past four uncomposable rows, and the
            # press was then spent at the next Next with two answers seen.
            if nxt is not None:
                entry.candidate_rank += 1
                self._live = _Entry(
                    entry.intent, nxt, entry.remaining, entry.composer, entry.candidate_rank, ranked=candidates
                )
                self._record(self._live, "live")
                return nxt

        self._record(entry, "exhausted", "no further candidates for this moment")
        return None

    # -- internals --------------------------------------------------

    def _hold(self, entry: _Entry) -> Optional[Decision]:
        """The hold the initiative policies put on this card now; None when
        it may be shown. The core rule comes first and no policy is asked:
        what the person asked for is never held."""
        if entry.intent.user_initiated:
            return None
        now = self._now()
        decision = self.policies.decide(InitiativeContext(
            now=now, candidate=entry.surfaceable, intent=entry.intent,
            waiting_since=entry.waiting_since or now, signals=self.policies.signals.view()))
        if not decision.holds:
            return None
        entry.renew = entry.renew or decision.keep_alive
        return decision

    def _kept_alive(self, entry: _Entry) -> bool:
        """Whether a waiting card past its lifetime stays: a policy holds it
        with keep_alive, or did until now -- the hold has just ended, and
        the card's lifetime starts again."""
        hold = self._hold(entry)
        if hold is not None and hold.keep_alive:
            return True
        if entry.renew:
            self._renew(entry)
            return True
        return False

    def _renew(self, entry: _Entry) -> None:
        # As long as it would have lived when it was made, from now. The same
        # object the confirm gate holds, so a held draft can still be approved.
        card = entry.surfaceable
        card.expires_at = self._now() + (card.expires_at - card.created_at)
        entry.renew = False

    def _promote(self, entry: _Entry) -> Surfaceable:
        if entry.renew:
            self._renew(entry)
        self._live = entry
        self._record(entry, "live")
        return entry.surfaceable

    def _promote_next(self) -> None:
        entry = self._first_free()
        if entry is None or not self._slot_free():
            return
        if self.peer is not None and self.peer._first_before(entry):
            # the other path's card was offered first: it goes next
            self.peer._promote_next()
            return
        self._waiting.remove(entry)
        self._promote(entry)

    def _first_free(self) -> Optional[_Entry]:
        """The oldest waiting card no policy holds now: a card a policy holds
        does not keep back the ones behind it that it lets through."""
        return next((entry for entry in self._waiting if self._hold(entry) is None), None)

    def _slot_free(self) -> bool:
        """Nothing live on the other path (no peer: always free)."""
        if self.peer is None:
            return True
        self.peer._expire_live()
        return self.peer._live is None

    def _first_before(self, other: _Entry) -> bool:
        """Whether the oldest waiting card of this queue that may be shown
        now was offered before `other`."""
        self._expire_waiting()
        first = self._first_free()
        return first is not None and first.offered < other.offered

    def _expire_live(self) -> None:
        if self._live is not None and self._live.surfaceable.expires_at <= self._now():
            self._record(self._live, "expired", "the moment passed while it was on screen")
            self._live = None

    def _expire_waiting(self) -> None:
        kept: list[_Entry] = []
        for entry in self._waiting:
            if entry.surfaceable.expires_at <= self._now() and not self._kept_alive(entry):
                self._record(entry, "expired", "the moment passed while it waited")
            else:
                kept.append(entry)
        self._waiting = kept

    def _record(self, entry: _Entry, disposition: Disposition, reason: str = "", state: Optional[str] = None) -> None:
        # Two paths promote an entry (_promote and _compose_next) and both
        # record it here, so stamping here cannot be missed by a third.
        if disposition == "live":
            entry.live_since = _now()
        record = QueueRecord(
            surface_id=str(entry.surfaceable.id),
            intent_id=str(entry.intent.id),
            kind=getattr(entry.surfaceable, "kind", "surfaceable"),
            component=str(getattr(entry.surfaceable, "component", "") or ""),
            disposition=disposition,
            candidate_rank=entry.candidate_rank,
            reason=reason,
        )
        self.records.append(record)
        if self.ledger is not None:
            self.ledger.note(entry.surfaceable, state or _STATE[disposition], reason)
        if self.on_record is not None:
            try:
                self.on_record(record, entry.intent, entry.surfaceable)
            except Exception:  # a listener must never break the queue
                logger.warning("SurfaceQueue: the record listener failed", exc_info=True)


def share_slot(a: SurfaceQueue, b: SurfaceQueue) -> None:
    """Make two queues show one card between them (see the module's
    docstring): each promotes only while the other has nothing live."""
    a.peer, b.peer = b, a


def _now() -> datetime:
    return datetime.now(timezone.utc)
