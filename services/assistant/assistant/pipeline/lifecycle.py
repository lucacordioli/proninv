"""The **lifecycle ledger** of the *Queue + pause gate*, *Confirm-first* and
*Execution* boxes (assistant-architecture.svg; the Recall queue of the recall
diagram, the Proposal queue, Confirm-first and Execution of the action
diagram; architecture.md section 7, "expires on its own", and section 9,
"confirm-first, never auto").

ONE record per candidate and ONE lock: the only place where a candidate's
state changes (2026-11-15). Before, the state was spread over the queue (what
is live, what expired), the confirm gate (what is pending, which never forgot
an approved proposal) and nothing at all (what the host did with it), and the
rules of `validation/lifecycle/` were broken where the three met.

A *candidate* is something prepared for the person to approve. It keeps its
`candidate_id` through every content change; each change, by words to the
card (`revise`) or by an edit sent with the approval, is the next `revision`.
It rests on *evidence*: the version of every claim it cites, as memory held
them when it was prepared. Its state:

    held        made, not shown yet (waiting in the queue)
    open        in front of the person
    approved    decided; the execution outcome is its own record, an
                `ExecutionAttempt` per (candidate, revision): "unknown" until
                the host reports "done" or "failed" (`executed`)
    rejected, expired, withdrawn, superseded     over; never executes

The queue reports what it did with a card (`note`, `revise`); the confirm
gate asks for the decision (`decide`), which is atomic: under the lock it
checks the five guards below, records the approval and the execution attempt,
and runs the execution. An approval that is refused changes nothing and is
answered with a reason the app shows.

The guards (`Guards`), one per rule, all on; set from code only, never from
the environment, so that the rules can be run with one of them off:

    revision          an approval counts for the revision it names (I2)
    single_execution  one execution attempt per candidate revision (I3)
    evidence          what it rests on is compared with memory before it is
                      presented as valid and before it executes (I1)
    closed_state      a candidate that is over never executes (I6)
    outcome_record    the execution outcome is kept as its own record (I4)

In memory only: a candidate outlives a request, not the process, as its
lifetime says.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

from pydantic import BaseModel

from ..models import Surfaceable

if TYPE_CHECKING:  # the action package imports this module: nothing of it is imported at load time
    from ..action.action_proposal import ProposalOutcome

logger = logging.getLogger(__name__)
_WARNED: list[bool] = []    # untracked evidence is said once per process

OPEN = ("held", "open")
CLOSED = ("rejected", "expired", "withdrawn", "superseded")
# Why an approval ran nothing, as the app shows it after "nothing executed: ".
WHY = {
    "expired": "the moment passed before a decision",
    "rejected": "it was already closed",
    "withdrawn": "it was taken back",
    "superseded": "a newer request replaced it",
    "revision": "it changed since you saw it",
    "approved": "it was already approved",
    "stale": "what it rests on changed in memory",
    "unverified": "memory could not be checked",
}


@dataclass(frozen=True)
class Guards:
    """The ledger's five checks (the module's docstring), each switchable."""

    revision: bool = True
    single_execution: bool = True
    evidence: bool = True
    closed_state: bool = True
    outcome_record: bool = True


class ExecutionAttempt(BaseModel):
    """What became of one approved revision: its own record, apart from the
    approval. "unknown" until the host reports."""

    candidate_id: str
    revision: int
    proposal_id: str
    status: Literal["unknown", "done", "failed"] = "unknown"
    detail: str = ""
    started_at: datetime
    reported_at: Optional[datetime] = None


@dataclass
class Decided:
    """The answer to one decision: the approval record (or the refusal), the
    card the decision named, what the execution returned, and whether this
    call changed the candidate (a refusal and a repeated approval do not)."""

    outcome: "ProposalOutcome"
    proposal: Optional[Surfaceable] = None
    execution: Any = None
    changed: bool = False


@dataclass
class Candidate:
    candidate_id: str
    revision: int
    state: str
    cards: dict[int, Surfaceable]
    evidence: Optional[dict[str, str]]      # claim id -> version at preparation; None: memory could not be asked then
    approved: Optional[Decided] = None      # the first approval's answer
    reviewed: int = 0                       # the revision that approval named
    decidable: bool = False                 # registered with the confirm gate: something to approve, not an answer
    # An authorization policy's approval waiting for its veto window
    # (authorization.py): (policy, when it may be approved, the revision shown).
    auto: Optional[tuple[str, datetime, int]] = None
    # Whether `on_open` was called for it: once per candidate, at its first
    # revision in front of the person. A revision made after that (an edit,
    # words to the card) is left to the person (rule I8).
    asked: bool = False
    # Whether the queue has put it in front of the person ("open" in `note`).
    # Not the same as `state == "open"`, which a new candidate has from the
    # start and means "not over" (found by rule I8 on b2, 2026-12-07).
    shown: bool = False


class LifecycleLedger:
    def __init__(self, versions: Optional[Callable[[list[str]], dict[str, str]]] = None, guards: Guards = Guards(),
                 now: Optional[Callable[[], datetime]] = None) -> None:
        # `versions(ids) -> {id: version}` is the memory's (MemoryClient.versions);
        # without one nothing can be compared and no evidence is kept.
        self.versions = versions
        self.guards = guards
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self._candidates: dict[str, Candidate] = {}
        self._by_card: dict[str, tuple[str, int]] = {}     # a card's own id -> (candidate, revision)
        self._rows: dict[str, "ProposalOutcome"] = {}      # the approval records, one per proposal id
        self._attempts: list[ExecutionAttempt] = []
        # Called with a proposal when it is in front of the person and has
        # something to approve (architecture v2: the app asks the
        # authorization policies there). None: nothing is asked, as in v1.
        self.on_open: Optional[Callable[[Surfaceable], Any]] = None

    # -- reading ------------------------------------------------------------

    @property
    def outcomes(self) -> list["ProposalOutcome"]:
        return list(self._rows.values())

    @property
    def executions(self) -> list[ExecutionAttempt]:
        return list(self._attempts)

    def find(self, proposal_id: str = "", candidate_id: Optional[str] = None,
             revision: Optional[int] = None) -> tuple[Optional[Candidate], int]:
        """The candidate a decision names and the revision it names: the one
        given, else the one the proposal id belongs to, else the current one."""
        with self._lock:
            key, of_card = self._by_card.get(str(proposal_id), ("", 0))
            cand = self._candidates.get(str(candidate_id) if candidate_id else key)
            if cand is None:
                return None, 0
            if revision is None:
                revision = of_card if key == cand.candidate_id else cand.revision
            return cand, int(revision)

    def card(self, proposal_id: str = "", candidate_id: Optional[str] = None, revision: Optional[int] = None) -> Optional[Surfaceable]:
        cand, named = self.find(proposal_id, candidate_id, revision)
        return cand.cards.get(named, cand.cards[cand.revision]) if cand is not None else None

    def state(self, card: Surfaceable) -> Optional[str]:
        cand = self._candidates.get(str(card.candidate_id))
        return cand.state if cand is not None else None

    def validity(self, card: Optional[Surfaceable]) -> str:
        """"valid"; "stale" when a claim the candidate cites has another
        version than at preparation, or is gone; "unverified" when memory
        could not be asked, now or then."""
        cand = self._candidates.get(str(card.candidate_id)) if card is not None else None
        if cand is None or not self.guards.evidence:
            return "valid"
        if cand.evidence is None:
            return "unverified"
        if not cand.evidence:
            return "valid"
        held = self._ask(list(cand.evidence))       # outside the lock: memory is another service
        if held is None:
            return "unverified"
        changed = [c for c, v in cand.evidence.items() if held.get(c) != v]
        if changed:
            logger.info("lifecycle: %s rests on %s, which changed in memory", cand.candidate_id[:8], ", ".join(changed))
        return "stale" if changed else "valid"

    def present(self, card: Optional[Surfaceable]) -> Optional[Surfaceable]:
        """The card as it may be shown: marked with what `validity` found."""
        if card is not None:
            card.validity = self.validity(card)  # type: ignore[assignment]
        return card

    # -- preparing and what the queue reports --------------------------------

    def prepare(self, card: Surfaceable, decidable: bool = False) -> Surfaceable:
        """A candidate as it was prepared, with the versions of what it cites
        (a card that carries them, one shown again, keeps them). A card
        already known is left as it is. `decidable` opens its approval record."""
        key = str(card.candidate_id)
        if key not in self._candidates:
            ids = [str(i) for i in card.source_claim_ids]
            evidence = dict(card.evidence) or self._ask(ids)
            if evidence is not None and len(evidence) < len(ids) and not _WARNED:
                _WARNED.append(True)
                logger.warning("lifecycle: %d of %d cited claim(s) have no version (this memory has no versions(ids), or "
                               "does not hold them); a change of them will not be seen (logged once)",
                               len(ids) - len(evidence), len(ids))
            with self._lock:
                self._candidates.setdefault(key, Candidate(key, card.revision, "open", {}, evidence))
        with self._lock:
            cand = self._candidates[key]
            cand.cards.setdefault(card.revision, card)
            card.evidence = dict(cand.evidence or {})
            self._by_card[str(card.id)] = (key, card.revision)
            row = self._rows.get(str(card.id))
            opened = False
            if decidable and (row is None or row.candidate_id != key):
                cand.decidable = True
                self._row(str(card.id), "pending", cand, card.revision, decided_at=None)
                opened = cand.shown and card.revision == cand.revision
        if opened:
            self._opened(cand.cards[cand.revision])
        return card

    def _opened(self, card: Surfaceable) -> None:
        with self._lock:
            cand = self._candidates.get(str(card.candidate_id))
            if cand is None or cand.asked:
                return
            cand.asked = True
        if self.on_open is not None:
            try:
                self.on_open(card)
            except Exception:
                logger.warning("lifecycle: on_open failed for %s; the proposal waits for the person", card.id, exc_info=True)

    def note(self, card: Surfaceable, state: str, reason: str = "") -> None:
        """What the queue did with a card: queued ("held"), shown ("open"),
        or over (rejected, expired, withdrawn, superseded). An earlier
        revision, or a candidate already decided or over, is not changed."""
        self.prepare(card)
        with self._lock:
            cand = self._candidates[str(card.candidate_id)]
            if card.revision != cand.revision or cand.state not in OPEN:
                return
            # Asked once, when it comes in front of the person: a revision made
            # while it is on screen is left to the person (architecture v2).
            first = state == "open" and not cand.shown
            if state == "open":
                cand.shown = True
            opened = first and cand.decidable
            if state in OPEN:
                cand.state = state
            else:
                self._close(cand, state, reason)
        if opened:
            self._opened(card)

    def revise(self, old: Surfaceable, new: Surfaceable) -> Surfaceable:
        """A content change: `new` is the next revision of `old`'s candidate
        and rests on what `old` rested on. When `old` is not the current
        revision of an open candidate, `new` stays a candidate of its own."""
        with self._lock:
            cand = self._candidates.get(str(old.candidate_id))
            if cand is None or cand.state not in OPEN or old.revision != cand.revision:
                return new
            cand.revision += 1
            new.candidate_id, new.revision, new.evidence = old.candidate_id, cand.revision, dict(cand.evidence or {})
            cand.cards[cand.revision] = new
            self._by_card[str(new.id)] = (cand.candidate_id, cand.revision)
            row = self._rows.get(str(old.id))
            if row is not None and row.outcome == "pending":
                row.outcome, row.detail, row.decided_at = "superseded", f"revision {cand.revision} replaced it", self._now()
        return new

    # -- a policy's approval after a veto window (authorization.py) -----------

    def schedule(self, card: Surfaceable, policy: str, due: datetime) -> bool:
        """A policy will approve this revision at `due` unless the person
        decides first. Only for the current revision of an open candidate
        with something to approve; False otherwise, and nothing is kept."""
        with self._lock:
            cand = self._candidates.get(str(card.candidate_id))
            if cand is None or not cand.decidable or cand.state not in OPEN or card.revision != cand.revision:
                return False
            if cand.auto is not None and cand.auto[2] == card.revision:
                return False   # already scheduled for this revision: the window is not restarted by showing it again
            cand.auto = (policy, due, card.revision)
            return True

    def scheduled(self, card: Surfaceable) -> Optional[tuple[str, datetime, int]]:
        cand = self._candidates.get(str(card.candidate_id))
        return cand.auto if cand is not None else None

    def due(self) -> list[tuple[str, str, int, str]]:
        """The policy approvals whose window has ended, as (proposal id,
        candidate id, revision, policy), each handed out once. One whose
        candidate is over or has moved to another revision is dropped: the
        person decided, or changed it, in the window."""
        now, out = self._now(), []
        with self._lock:
            for cand in self._candidates.values():
                if cand.auto is None or cand.auto[1] > now:
                    continue
                policy, _, revision = cand.auto
                cand.auto = None
                if cand.state in OPEN and revision == cand.revision:
                    out.append((str(cand.cards[revision].id), cand.candidate_id, revision, policy))
        return out

    # -- deciding -------------------------------------------------------------

    def decide(self, proposal_id: str = "", approved: bool = True, content: Optional[dict[str, Any]] = None, *,
               candidate_id: Optional[str] = None, revision: Optional[int] = None,
               validate: Optional[Callable[[Surfaceable, dict[str, Any]], dict[str, Any]]] = None,
               execute: Optional[Callable[[Surfaceable, "ProposalOutcome"], Any]] = None,
               by: str = "") -> Decided:
        """One decision, atomically. `by`: the authorization policy that
        approves, after its veto window (authorization.py); empty for the
        person. A policy's approval is checked exactly as the person's. An approval executes (`execute`, called
        under the lock) only when it names the current revision of an open
        candidate whose evidence still stands; `content`, an edit sent with
        it and checked by `validate`, is the next revision, approved as it is
        made. Anything else runs nothing and says why. The same approval
        again is answered with the first answer."""
        cand, named = self.find(proposal_id, candidate_id, revision)
        if cand is None or not cand.decidable:
            with self._lock:
                return Decided(self._row(proposal_id or str(candidate_id or ""), "rejected", detail="no such proposal"))
        g = self.guards
        validity = self.validity(cand.cards[cand.revision]) if approved and cand.state in OPEN else "valid"
        with self._lock:
            card = cand.cards.get(named, cand.cards[cand.revision])
            pid = proposal_id or str(card.id)
            expired = cand.state in OPEN and cand.cards[cand.revision].expires_at <= self._now()
            if expired:
                self._close(cand, "expired", WHY["expired"])
            if approved and cand.approved is not None and g.single_execution and named in (cand.reviewed, cand.revision):
                first = cand.approved
                return Decided(first.outcome, first.proposal, first.execution)
            if g.closed_state and cand.state in CLOSED:
                return self._refuse(pid, cand, card, "expired" if cand.state == "expired" else "superseded", WHY[cand.state], expired)
            if g.revision and named != cand.revision:
                return self._refuse(pid, cand, card, "superseded", WHY["revision"])
            if not approved:
                if cand.state == "approved":
                    return self._refuse(pid, cand, card, "superseded", WHY["approved"])
                changed = cand.state in OPEN
                self._close(cand, "rejected", "")
                return Decided(self._rows.get(pid) or self._outcome(pid, "rejected", cand, named), card, None, changed)
            if validity != "valid":
                return self._refuse(pid, cand, card, validity, WHY[validity])
            if content is not None and validate is not None:
                try:
                    content = validate(card, content)
                except Exception as exc:
                    # An edit that does not fit the component's shape is not approval.
                    logger.warning("lifecycle: edited content refused for %s: %s", pid, exc)
                    return self._refuse(pid, cand, card, "rejected", f"edit did not validate: {exc}")
            ran = named
            if content is not None:
                cand.revision += 1
                ran = cand.revision
                cand.cards[ran] = card.model_copy(update={"content": content, "revision": ran})
            cand.state, cand.reviewed = "approved", named
            more: dict[str, Any] = {"detail": f"approved by the authorization policy {by!r} after its veto window"} if by else {}
            row = self._row(pid, "edited" if content is not None else "approved", cand, ran, edited_content=content, **more)
            attempt = None
            if g.outcome_record:
                attempt = ExecutionAttempt(candidate_id=cand.candidate_id, revision=ran, proposal_id=pid, started_at=self._now())
                self._attempts.append(attempt)
            # Kept before it runs: a failed execution is not followed by another.
            cand.approved = Decided(row, card, None, True)
            if execute is not None:
                try:
                    cand.approved.execution = execute(card, row)
                except Exception as exc:
                    self._report(attempt, "failed", str(exc))
                    raise
                if getattr(cand.approved.execution, "executed", False):
                    self._report(attempt, "done", str(getattr(cand.approved.execution, "detail", "")))
            return cand.approved

    def executed(self, proposal_id: str = "", status: str = "done", detail: str = "", *,
                 candidate_id: Optional[str] = None, revision: Optional[int] = None) -> Optional[ExecutionAttempt]:
        """The host's report of what it did with an approved revision. None
        when no execution of that candidate was started; a second report
        leaves the first as it is."""
        cand, _ = self.find(proposal_id, candidate_id)
        with self._lock:
            mine = [a for a in self._attempts
                    if cand is not None and a.candidate_id == cand.candidate_id and revision in (None, a.revision)]
            if not mine:
                return None
            attempt = next((a for a in mine if a.status == "unknown"), mine[-1])
            if attempt.status == "unknown":
                self._report(attempt, status, detail)
            return attempt

    # -- internals ------------------------------------------------------------

    def _ask(self, ids: list[str]) -> Optional[dict[str, str]]:
        """The versions memory holds of these claims; None when it could not
        be asked, or answered for other ids than it was asked for."""
        if not ids or self.versions is None:
            return {}
        try:
            held = {str(k): str(v) for k, v in self.versions(list(ids)).items()}
        except Exception as exc:
            logger.warning("lifecycle: memory could not be asked for the versions of %d claim(s): %s", len(ids), exc)
            return None
        if not set(held) <= set(ids):
            logger.warning("lifecycle: memory answered for %s, asked for %s", sorted(set(held) - set(ids)), sorted(ids))
            return None
        return held

    def _close(self, cand: Candidate, state: str, detail: str) -> None:
        if cand.state not in OPEN:
            return
        cand.state = state
        row = self._rows.get(str(cand.cards[cand.revision].id))
        if row is not None and row.outcome == "pending":
            row.outcome, row.detail, row.decided_at = state, detail, self._now()  # type: ignore[assignment]

    def _outcome(self, proposal_id: str, outcome: str, cand: Optional[Candidate] = None, revision: int = 0, **more: Any) -> "ProposalOutcome":
        from ..action.action_proposal import ProposalOutcome

        fields = {"decided_at": self._now(), "candidate_id": cand.candidate_id if cand else "", "revision": revision, **more}
        return ProposalOutcome(proposal_id=proposal_id, outcome=outcome, **fields)  # type: ignore[arg-type]

    def _row(self, proposal_id: str, outcome: str, cand: Optional[Candidate] = None, revision: int = 0, **more: Any) -> "ProposalOutcome":
        self._rows[proposal_id] = self._outcome(proposal_id, outcome, cand, revision, **more)
        return self._rows[proposal_id]

    def _refuse(self, proposal_id: str, cand: Candidate, card: Surfaceable, outcome: str, detail: str, changed: bool = False) -> Decided:
        """Nothing runs and the candidate stays as it is; the answer says why."""
        logger.info("lifecycle: the decision on %s ran nothing (%s): %s", proposal_id[:8], outcome, detail)
        return Decided(self._outcome(proposal_id, outcome, cand, card.revision, detail=detail), card, None, changed)

    def _report(self, attempt: Optional[ExecutionAttempt], status: str, detail: str) -> None:
        if attempt is not None:
            attempt.status, attempt.detail, attempt.reported_at = status, detail, self._now()  # type: ignore[assignment]
