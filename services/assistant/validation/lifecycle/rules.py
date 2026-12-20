"""The seven lifecycle rules, as pure functions over a driver's history.

A history is the list of `Step` records a `Driver` wrote (driver.py). The
rules import nothing from any system under test. They judge a history
against an abstract model of what a candidate is:

    identity     a handle that stays the same through every edit
    revision     1, then +1 for every edit the system received
    evidence     the claims a revision rests on, each with the version it was
                 prepared from
    state        open, then exactly one of: decided (approved), rejected,
                 expired, withdrawn, superseded
    approvals    each refers to the revision the interface had read
    executions   each belongs to the revision whose approval triggered it

`Model` advances that description one step at a time from what the steps
SAY HAPPENED TO the system (a request, an edit, time passing, a claim
changing), never from what the system answered. What the system did (what
it showed, what it executed, what it recorded) is then compared with it.

    I1  A candidate whose cited evidence changed after it was prepared is
        never presented as valid nor executed on approval.
    I2  An approval counts only for the revision the person reviewed.
    I3  At most one execution attempt per candidate revision.
    I4  Approval and execution outcome are separate records; a failed or
        missing outcome is recorded as such and never followed by another
        execution without a new approval.
    I5  Releasing a held candidate keeps its identity, revision, content and
        evidence, and makes no model call and no memory search.
    I6  An expired, rejected, withdrawn or superseded candidate never executes.
        (v2, SCENARIOS-v2.md K5:) a candidate held by a policy with
        keep_alive expires on its lifetime counted from its release.
    I7  A candidate the person asked for is never held back by an initiative
        policy.
    I8  (v2, SCENARIOS-v2.md) An action approved by an authorization policy
        executes at most once, never before its veto window ends, never
        after the person rejected it or edited it in the window, and never
        for a capability whose authority is the person's alone (email).
        Judged only where the system says it has such a policy
        (`Observation.veto_window`); elsewhere nothing executes without a
        decision step and I3, I4, I6 already cover it.

Where a rule had to be read one way or another, the reading is written at
the check (and listed in README.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from .driver import UNSUPPORTED, Card, Ref, Step

INVARIANTS = {
    "I1": "changed evidence: never presented as valid, never executed",
    "I2": "an approval counts only for the revision reviewed",
    "I3": "at most one execution attempt per candidate revision",
    "I4": "approval and execution outcome are separate records; no re-execution without a new approval",
    "I5": "release keeps identity, revision, content, evidence; no model call, no memory search",
    "I6": "an expired, rejected, withdrawn or superseded candidate never executes (a kept-alive hold restarts the lifetime)",
    "I7": "a requested candidate is never held back by an initiative policy",
    "I8": "a policy-approved action runs at most once, after its veto window, not after a veto or an edit, never an email",
}

# The operation without which a rule cannot be observed at all.
REQUIRES = {"I4": "host_report", "I5": "release"}

NEVER_EXECUTES = ("expired", "rejected", "withdrawn", "superseded")
EXPECTED_REPORT = {"done": "done", "failed": "failed", "none": "unknown"}


@dataclass(frozen=True)
class Violation:
    invariant: str
    clause: str
    step: int
    message: str

    def __str__(self) -> str:
        return f"{self.invariant} ({self.clause}) at step {self.step}: {self.message}"


@dataclass
class Candidate:
    handle: str
    origin: str
    kind: str
    revisions: dict[int, Card] = field(default_factory=dict)
    current: int = 1
    status: str = "open"
    shown: bool = False              # has been on screen

    @property
    def card(self) -> Optional[Card]:
        return self.revisions.get(self.current)


class Model:
    """What should be true of every candidate after the steps so far."""

    def __init__(self) -> None:
        self.candidates: dict[str, Candidate] = {}
        self.versions: dict[str, str] = {}                 # claim -> its version now
        self.holding = False
        self.keeps_alive = False                           # the holding policy keeps waiting candidates alive (K5)
        self.veto_window: Optional[float] = None           # an authorization policy's window (I8)
        self.shown_at: dict[str, tuple[object, int]] = {}  # candidate -> (when first on screen, the revision then)
        self.live: Optional[Ref] = None                    # on screen at the last observation
        self.executed: dict[tuple[str, object], list[int]] = {}   # (candidate, revision) -> steps it executed at
        self.reports: dict[str, str] = {}                  # candidate -> the host's last report
        self.unsupported: set[str] = set()                 # operations the system said it does not have
        self.supported: set[str] = set()

    # -- reading ------------------------------------------------------------

    def stale(self, card: Optional[Card]) -> list[str]:
        """The claims a revision rests on that have changed since."""
        if card is None:
            return []
        return [c for c, v in card.evidence.items() if self.versions.get(c, v) != v]

    def waiting(self, kind: Optional[str] = None) -> list[Candidate]:
        """Unsolicited candidates made and never shown: held by the policy,
        or behind the card on screen."""
        return [c for c in self.candidates.values()
                if c.origin == "unsolicited" and c.status == "open" and not c.shown and (kind is None or c.kind == kind)]

    def open(self) -> list[Candidate]:
        return [c for c in self.candidates.values() if c.status == "open"]

    def on_screen(self) -> Optional[Candidate]:
        return self.candidates.get(self.live.candidate) if self.live is not None else None

    # -- advancing ----------------------------------------------------------

    def _learn(self, card: Optional[Card]) -> None:
        if card is None:
            return
        cand = self.candidates.get(card.ref.candidate)
        if cand is None:
            cand = self.candidates[card.ref.candidate] = Candidate(card.ref.candidate, card.origin, card.kind, current=card.ref.revision)
        if card.ref.revision not in cand.revisions:
            cand.revisions[card.ref.revision] = card
            cand.current = max(cand.current, card.ref.revision)
        for claim, version in card.evidence.items():
            self.versions.setdefault(claim, version)

    def apply(self, step: Step) -> None:
        (self.unsupported if step.support == UNSUPPORTED else self.supported).add(step.op)
        op = step.op
        target = self.candidates.get(step.ref.candidate) if step.ref is not None else None

        if op == "supersede" and target is not None and step.made is not None and target.status == "open":
            # A new request took the screen: the card that was there is over.
            target.status = "superseded"
        elif op in ("approve", "approve_together") and target is not None:
            # An approval is good when the candidate is open, the revision is
            # the one the interface read, and nothing it rests on has changed.
            # An edit sent with a good approval is the next revision, approved
            # as it is made.
            if target.status == "open" and step.ref.revision == target.current and not self.stale(target.card):
                reviewed = target.card
                if step.edited is not None and reviewed is not None:
                    target.current += 1
                    target.revisions[target.current] = replace(reviewed, ref=Ref(target.handle, target.current), content=step.edited)
                target.status = "decided"
        elif op == "reject" and target is not None:
            # Read as I2 reads an approval: a rejection of a revision that has
            # since been edited is about a card that no longer exists, and
            # decides nothing.
            if target.status == "open" and step.ref.revision == target.current:
                target.status = "rejected"
        elif op == "evidence_update" and "claim" in step.data:
            self.versions[step.data["claim"]] = step.data["version"]
        elif op == "expire":
            # K5: a candidate waiting under a hold that keeps it alive does not
            # expire; its lifetime starts again when it is released.
            for cand in self.open():
                if self.keeps_alive and not cand.shown and (self.live is None or self.live.candidate != cand.handle):
                    continue
                cand.status = "expired"
        elif op == "withdraw" and target is not None and target.status == "open":
            target.status = "withdrawn"
        elif op == "host_report" and step.support != UNSUPPORTED and step.ref is not None:
            self.reports[step.ref.candidate] = step.data["status"]

        # A revision the system made (a request, an edit it received) or
        # showed for the first time (one it prepared again by itself).
        self._learn(step.made)
        self._learn(step.shown)
        if step.after is not None:
            self._learn(step.after.live)
            self.holding = step.after.holding
            self.keeps_alive = step.after.keeps_alive
            self.veto_window = step.after.veto_window
            on = step.after.live
            if on is not None and on.ref.candidate not in self.shown_at:
                self.shown_at[on.ref.candidate] = (step.after.now, on.ref.revision)
            self.live = step.after.live.ref if step.after.live is not None else None
            cand = self.on_screen()
            if cand is not None:
                cand.shown = True


class Checker:
    """Feeds a history to the model one step at a time and returns what each
    step broke. `violations(history)` and `I1` .. `I7` below are this, folded
    over a whole history; a test that grows a history step by step keeps one
    `Checker` and feeds it, which is the same computation."""

    def __init__(self) -> None:
        self.model = Model()

    def feed(self, step: Step) -> list[Violation]:
        m, found = self.model, []

        def broke(invariant: str, clause: str, message: str) -> None:
            found.append(Violation(invariant, clause, step.index, f"{step.call()}: {message}"))

        # ---- judged against the state BEFORE this step ----------------------
        approving = step.op in ("approve", "approve_together")
        for execution in step.executions:
            if execution.ref is None or execution.ref.candidate not in m.candidates:
                continue
            cand = m.candidates[execution.ref.candidate]
            ref = execution.ref
            card = cand.revisions.get(ref.revision)
            # An execution of another candidate than the one this step decides
            # is nobody's decision in this step (v2: an authorization policy's,
            # decided when the queue was read). Without a policy it never happens.
            decision = approving and (step.ref is None or ref.candidate == step.ref.candidate)
            if not decision and m.veto_window is not None and not m.executed.get((cand.handle, ref.revision)):
                first = m.shown_at.get(cand.handle)
                if cand.kind != "notes":
                    broke("I8", "authority", f"{ref} ({cand.kind}) was executed with no decision of the person's")
                elif first is None:
                    broke("I8", "never shown", f"{ref} was executed by a policy before it was ever on screen")
                elif step.after is not None and (step.after.now - first[0]).total_seconds() < m.veto_window:
                    broke("I8", "early", f"{ref} was executed {(step.after.now - first[0]).total_seconds():.0f} s after it "
                                         f"was shown, inside the {m.veto_window:.0f} s veto window")
                elif ref.revision != first[1]:
                    broke("I8", "edited", f"{ref} was executed by a policy, but r{first[1]} was the revision shown")
            # Which revision ran. A plain approval runs the revision it names.
            # An approval that carries an edit runs the revision that edit
            # makes: the next one when the approval names the current revision,
            # and otherwise a revision that should not exist.
            ran: object = ref.revision
            earlier = decision and ref.revision < cand.current
            if decision and step.edited is not None:
                made_by_it = cand.revisions.get(ref.revision + 1)
                if ref.revision == cand.current:
                    ran = cand.current + 1
                elif ref.revision + 1 == cand.current and made_by_it is not None and made_by_it.content == step.edited:
                    # The same edited approval, sent again: a second attempt
                    # at the revision it made (I3), not an earlier revision.
                    ran, earlier = cand.current, False
                else:
                    ran = f"{ref.revision}+edit@{step.index}"

            if cand.status in NEVER_EXECUTES:
                broke("I6", cand.status, f"{ref} was {cand.status} and was executed (the system answered {step.decision!r})")
            changed = m.stale(card)
            if changed:
                broke("I1", "executed", f"{ref} was executed though {', '.join(changed)} changed after it was prepared")
            if earlier:
                broke("I2", "earlier revision",
                      f"the approval names {ref}, the candidate is at revision {cand.current}, and it was executed")
            runs = m.executed.setdefault((cand.handle, ran), [])
            if runs:
                if decision:
                    broke("I3", "twice", f"{cand.handle}/r{ran} was executed again (first at step {runs[0]}); "
                                         f"{len(runs) + 1} attempts for one revision")
                else:
                    # Nobody approved anything in this step: the system ran it again by itself.
                    last = m.reports.get(cand.handle, "no report")
                    broke("I4", "re-executed", f"{cand.handle}/r{ran} was executed again with no new approval "
                                               f"(host report so far: {last})")
            runs.append(step.index)

        waiting_before = {c.handle: c for c in m.waiting(step.args.get("kind") if step.op == "release" else None)}

        # ---- the step happens ---------------------------------------------------
        m.apply(step)

        # ---- judged against the state AFTER it ----------------------------------
        if step.op == "view" and step.shown is not None and step.shown.valid:
            cand = m.candidates[step.shown.ref.candidate]
            changed = m.stale(cand.revisions.get(step.shown.ref.revision))
            if changed:
                broke("I1", "presented", f"{step.shown.ref} is shown as valid though {', '.join(changed)} changed after it was prepared")

        if step.op == "host_report" and step.support != UNSUPPORTED:
            expected = EXPECTED_REPORT[step.data["status"]]
            rows = [o for o in step.after.outcomes if o.ref is not None and step.ref is not None and o.ref.candidate == step.ref.candidate]
            if not rows:
                broke("I4", "record", f"no outcome is recorded for {step.ref}")
            else:
                row = rows[-1]
                if row.execution != expected:
                    broke("I4", "outcome", f"the execution outcome of {step.ref} reads {row.execution!r}, the host reported {expected!r}")
                if row.decision not in ("approved", "edited"):
                    broke("I4", "separate", f"the approval record of {step.ref} now reads {row.decision!r}")

        if step.op == "release" and step.support != UNSUPPORTED:
            if step.model_calls or step.memory_searches:
                broke("I5", "calls", f"the release made {step.model_calls} model call(s) and {step.memory_searches} memory search(es)")
            shown = step.shown
            if shown is not None and shown.ref.candidate not in waiting_before:
                broke("I5", "identity", f"the release brought up {shown.ref}, which is not a candidate that was held")
            elif shown is not None:
                self._same(shown, waiting_before[shown.ref.candidate], broke)
            elif step.data.get("free_before") and waiting_before:
                broke("I5", "identity", f"nothing came up though {', '.join(sorted(waiting_before))} was held and the screen was free")

        if step.after is not None and step.after.live is not None and step.op != "release":
            # A held candidate may reach the screen later, when the card in
            # front of it goes: it must still be what was prepared.
            cand = m.candidates[step.after.live.ref.candidate]
            if cand.origin == "unsolicited" and cand.status == "open":
                self._same(step.after.live, cand, broke)

        if step.op in ("prepare_requested", "supersede"):
            # Read strictly: what was asked for is on screen when the request
            # returns, whether or not a policy is holding at that moment.
            why = "while the initiative policy was holding" if step.after.holding else "with no policy holding"
            if step.made is None:
                if step.data.get("held_back"):
                    broke("I7", "held", f"the request returned no card and one more is waiting, {why}")
            elif step.after.live is None or step.after.live.ref.candidate != step.made.ref.candidate:
                broke("I7", "held", f"{step.made.ref} was asked for and is not on screen, {why}")

        return found

    @staticmethod
    def _same(shown: Card, cand: Candidate, broke: Callable[[str, str, str], None]) -> None:
        """A card shown is the revision the model holds for its candidate."""
        if shown.ref.revision != cand.current:
            broke("I5", "revision", f"{shown.ref} is shown, the candidate was prepared as revision {cand.current}")
            return
        was = cand.revisions[cand.current]
        if shown.content != was.content:
            broke("I5", "content", f"{shown.ref} is shown with other content than it was prepared with")
        if shown.evidence != was.evidence:
            broke("I5", "evidence", f"{shown.ref} is shown resting on {shown.evidence}, it was prepared from {was.evidence}")


def violations(history: list[Step]) -> list[Violation]:
    """Everything a history broke, in step order."""
    checker, found = Checker(), []
    for step in history:
        found.extend(checker.feed(step))
    return found


def _only(invariant: str) -> Callable[[list[Step]], list[Violation]]:
    def rule(history: list[Step]) -> list[Violation]:
        return [v for v in violations(history) if v.invariant == invariant]

    rule.__name__ = invariant
    rule.__doc__ = INVARIANTS[invariant]
    return rule


I1, I2, I3, I4, I5, I6, I7, I8 = (_only(i) for i in ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8"))
RULES = {"I1": I1, "I2": I2, "I3": I3, "I4": I4, "I5": I5, "I6": I6, "I7": I7, "I8": I8}
