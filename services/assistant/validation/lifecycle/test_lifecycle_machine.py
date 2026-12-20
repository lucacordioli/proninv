"""The lifecycle rules against generated sequences of operations.

One Hypothesis state machine whose rules are the driver's operations
(driver.py), run once per lifecycle rule (rules.py); I1 and I6 are several
cases joined by "nor" and "or", and each case is searched on its own. Every
run computes all seven rules after every step and stops on the one it is
looking for, so Hypothesis shrinks towards the shortest sequence that breaks
THAT rule. The current code is expected to break several: a broken rule
does not fail its test, it is written down, with the shortest sequence
found, in `results/<sut>_counterexamples.json` and in the table printed at
the end.

How a shortest sequence is reached. Hypothesis shrinks the failing
sequence; it has no setting that bounds that phase, and on this machine it
spends a thousand sequences and stalls with steps left that nothing needs.
So the shrink is given LIFECYCLE_SHRINK sequences and is then interrupted,
and what it had is finished by replay (`minimise`): every run of
consecutive steps is taken out in turn, the rest is run again literally,
and the removal is kept when each remaining operation is still allowed
where it stands and the same rule still breaks. What is written down is a
sequence from which no run of consecutive steps can be removed. It is the
shortest FOUND, not a proof that none shorter exists.

What a random search does not reach. A violation that needs six particular
steps in order is found about once in ten thousand sequences here. The
sequences known from reading the code (`KNOWN`) are therefore also run, on
the same driver and judged by the same rules, and a rule the search calls
unbroken while a known sequence breaks it is written down as broken, with
that sequence and the words "known sequence".

Switches of this script (environment, read once):

    LIFECYCLE_EXAMPLES   sequences generated per search (default 200)
    LIFECYCLE_STEPS      operations per sequence at most (default 25)
    LIFECYCLE_SHRINK     sequences Hypothesis may spend shrinking (default 100)
    LIFECYCLE_STRICT     1: a broken rule fails its test; 0: it is only
                         recorded. Default: 0 for --sut=b0, 1 otherwise.

The search is deterministic (`derandomize=True`, no example database): two
runs on the same code find the same sequences.
"""

from __future__ import annotations

import os
import re
import time
from collections import Counter
from typing import Any, Callable, Optional

import pytest
from hypothesis import HealthCheck, Phase, Verbosity, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, precondition, rule, run_state_machine_as_test

from .driver import INTERFACES, KINDS, RELEASES, REPORTS, UNSUPPORTED, Driver, Step, make_driver
from .rules import I3, INVARIANTS, REQUIRES, Checker, Model, Violation

EXAMPLES = int(os.environ.get("LIFECYCLE_EXAMPLES", "") or 200)
STEPS = int(os.environ.get("LIFECYCLE_STEPS", "") or 25)
SHRINK = int(os.environ.get("LIFECYCLE_SHRINK", "") or 100)
MAX_WAITING = 3     # well under the queue's own bound, whose overflow is no rule's subject

SETTINGS = settings(
    max_examples=EXAMPLES, stateful_step_count=STEPS, derandomize=True, database=None, deadline=None,
    suppress_health_check=list(HealthCheck), report_multiple_bugs=False, print_blob=False, verbosity=Verbosity.quiet,
    # generate, then shrink: no replay of stored examples, no "explain" pass
    phases=(Phase.generate, Phase.shrink),
)

# One search per rule; one per case for the two rules that join several.
TARGETS: list[tuple[str, Optional[str]]] = [
    ("I1", "presented"), ("I1", "executed"), ("I2", None), ("I3", None), ("I4", None), ("I5", None),
    ("I6", "expired"), ("I6", "rejected"), ("I6", "withdrawn"), ("I6", "superseded"), ("I7", None),
    ("I8", None),   # v2: observable only where the system has an authorization policy (--sut=b2)
]


def _key(invariant: str, clause: Optional[str]) -> str:
    return invariant + (f".{clause}" if clause else "")


# --------------------------------------------------------------------------
# When an operation makes sense. One table, read by the state machine (as its
# preconditions) and by every replay: the model `m` is the rules' own
# (rules.Model), `d` is the driver.
# --------------------------------------------------------------------------

def _shows(d: Driver, interface: str) -> bool:
    return d.views[interface] is not None


def _may_withdraw(m: Model, candidate: str) -> bool:
    # A waiting candidate, as the proactive merge withdraws it; or the one on
    # screen, which the queue's withdraw also takes ("or off the screen") and
    # which is the only way a withdrawn candidate can have been read.
    shown = m.on_screen()
    return candidate in {c.handle for c in m.waiting()} or (
        shown is not None and shown.handle == candidate and shown.origin == "unsolicited" and shown.status == "open")


def _may_release(m: Model, d: Driver, how: str, kind: Optional[str] = None) -> bool:
    if how != d.release_by:
        return False
    if how == "policy":
        return m.holding
    # A key press with a card up is not a release (it asks that card for
    # more), so the key is pressed on a free screen, for a kind that waits.
    return m.live is None and bool(m.waiting(kind))


def _may_say(m: Model, d: Driver, interface: str) -> bool:
    # Words go to the card on screen: they are an edit of what this interface
    # shows only while it shows that card.
    return _shows(d, interface) and m.live == d.views[interface].card.ref and m.on_screen().status == "open"


OPERATIONS: dict[str, tuple[Callable[..., bool], Callable[..., Step]]] = {
    "prepare_requested": (lambda m, d, kind: m.live is None, lambda d, kind: d.prepare_requested(kind)),
    "supersede": (lambda m, d, kind: m.live is not None, lambda d, kind: d.supersede(kind)),
    "prepare_unsolicited": (lambda m, d, kind: len(m.waiting()) < MAX_WAITING, lambda d, kind: d.prepare_unsolicited(kind)),
    "view": (lambda m, d, interface: True, lambda d, interface: d.view(interface)),
    "edit": (lambda m, d, interface, how: _shows(d, interface) if how == "form" else _may_say(m, d, interface),
             lambda d, interface, how: d.edit(interface, how)),
    "approve": (lambda m, d, interface: _shows(d, interface), lambda d, interface: d.approve(interface)),
    "reject": (lambda m, d, interface: _shows(d, interface), lambda d, interface: d.reject(interface)),
    "evidence_update": (lambda m, d, which: bool(m.candidates), lambda d, which: d.evidence_update(which)),
    "expire": (lambda m, d: bool(m.open()), lambda d: d.expire()),
    "withdraw": (lambda m, d, candidate: _may_withdraw(m, candidate), lambda d, candidate: d.withdraw(candidate)),
    "policy_hold": (lambda m, d: d.release_by == "policy" and not m.holding, lambda d: d.policy_hold()),
    "release": (_may_release, lambda d, how, kind=None: d.release(how, kind)),
    "host_report": (lambda m, d, status: bool(d.unreported()), lambda d, status: d.host_report(status)),
    # v2: time passing past a veto window; unsupported where no authorization
    # policy exists (sut_b2.py has one), so always allowed, like the clock
    "veto_window_passes": (lambda m, d: True, lambda d: d.veto_window_passes()),
}

Call = tuple[str, dict[str, Any]]


def _ready(self, op: str, **args: Any) -> bool:
    return self.driver is not None and OPERATIONS[op][0](self.m, self.driver, **args)


def _strict(sut: str) -> bool:
    asked = os.environ.get("LIFECYCLE_STRICT", "").strip()
    return asked not in ("", "0") if asked else sut != "b0"


# --------------------------------------------------------------------------
# The search
# --------------------------------------------------------------------------

class Found(AssertionError):
    """The rule under search was broken."""


class Enough(KeyboardInterrupt):
    """The shrink has had its share. An interrupt, because that is the one
    way Hypothesis lets a run be stopped from inside: it is not taken for a
    failing sequence and it ends the run at once."""


class Search:
    """What one rule's search saw."""

    def __init__(self, invariant: str, clause: Optional[str]) -> None:
        self.invariant, self.clause = invariant, clause
        self.examples = 0
        self.steps = 0
        self.found_at: Optional[int] = None     # the sequence that first broke the rule
        self.best: Optional[tuple[dict[str, Any], list[Step], list[Violation]]] = None
        self.supported: set[str] = set()
        self.unsupported: set[str] = set()
        self.ran: Counter = Counter()           # operations run, by name: what a "holds" rests on

    def mine(self, broke: list[Violation]) -> list[Violation]:
        return [v for v in broke if v.invariant == self.invariant and self.clause in (None, v.clause)]

    def keep(self, start: dict[str, Any], history: list[Step], broke: list[Violation]) -> None:
        # Hypothesis tries its smaller sequences later; an equally short one
        # seen later replaces the earlier.
        if self.found_at is None:
            self.found_at = self.examples
        if self.best is None or len(history) <= len(self.best[1]):
            self.best = (start, list(history), broke)

    def spent(self) -> bool:
        return self.found_at is not None and self.examples - self.found_at > SHRINK


def machine_for(sut: str, search: Search) -> type:
    class Lifecycle(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.driver: Optional[Driver] = None
            self.checker = Checker()
            self.begun: dict[str, Any] = {}
            search.examples += 1
            if search.spent():
                raise Enough()

        @property
        def m(self) -> Model:
            return self.checker.model

        @initialize(release_by=st.sampled_from(RELEASES))
        def start(self, release_by: str) -> None:
            self.driver = make_driver(sut, release_by=release_by)
            self.begun = {"release_by": release_by}

        def teardown(self) -> None:
            if self.driver is not None:
                self.driver.close()

        def do(self, op: str, **args: Any) -> None:
            """One operation, then all seven rules on the history so far;
            stop on the one searched for."""
            step = OPERATIONS[op][1](self.driver, **args)
            search.steps += 1
            search.ran[op] += 1
            if op in ("prepare_requested", "supersede") and step.after.holding:
                search.ran["requested while the policy holds"] += 1
            if op == "approve" and self.m.candidates[step.ref.candidate].status not in ("open", "decided"):
                search.ran["approvals of a candidate that is over"] += 1
            broke = search.mine(self.checker.feed(step))
            search.supported |= self.m.supported
            search.unsupported |= self.m.unsupported
            if broke:
                search.keep(self.begun, self.driver.history, broke)
                raise Found(str(broke[0]))

        # -- preparing ------------------------------------------------------

        @precondition(lambda self: _ready(self, "prepare_requested", kind="email"))
        @rule(kind=st.sampled_from(KINDS))
        def prepare_requested(self, kind: str) -> None:
            self.do("prepare_requested", kind=kind)

        @precondition(lambda self: _ready(self, "supersede", kind="email"))
        @rule(kind=st.sampled_from(KINDS))
        def supersede(self, kind: str) -> None:
            self.do("supersede", kind=kind)

        @precondition(lambda self: _ready(self, "prepare_unsolicited", kind="email"))
        @rule(kind=st.sampled_from(KINDS))
        def prepare_unsolicited(self, kind: str) -> None:
            self.do("prepare_unsolicited", kind=kind)

        # -- the policy -----------------------------------------------------

        @precondition(lambda self: _ready(self, "policy_hold"))
        @rule()
        def policy_hold(self) -> None:
            self.do("policy_hold")

        @precondition(lambda self: _ready(self, "release", how="policy"))
        @rule()
        def release_by_policy(self) -> None:
            self.do("release", how="policy")

        @precondition(lambda self: _ready(self, "release", how="key"))
        @rule(pick=st.integers(0, 1))
        def release_by_key(self, pick: int) -> None:
            kinds = sorted({c.kind for c in self.m.waiting()})
            self.do("release", how="key", kind=kinds[pick % len(kinds)])

        # -- the world ------------------------------------------------------

        @precondition(lambda self: _ready(self, "evidence_update", which=0))
        @rule(which=st.integers(0, 1))
        def evidence_update(self, which: int) -> None:
            self.do("evidence_update", which=which)

        @precondition(lambda self: _ready(self, "expire"))
        @rule()
        def expire(self) -> None:
            self.do("expire")

        @precondition(lambda self: self.driver is not None and bool(self.m.waiting()))
        @rule(pick=st.integers(0, MAX_WAITING - 1))
        def withdraw_waiting(self, pick: int) -> None:
            waiting = self.m.waiting()
            self.do("withdraw", candidate=waiting[pick % len(waiting)].handle)

        @precondition(lambda self: self.driver is not None and self.m.on_screen() is not None
                      and _may_withdraw(self.m, self.m.on_screen().handle))
        @rule()
        def withdraw_shown(self) -> None:
            self.do("withdraw", candidate=self.m.on_screen().handle)

        @precondition(lambda self: _ready(self, "host_report", status="done"))
        @rule(status=st.sampled_from(REPORTS))
        def host_report(self, status: str) -> None:
            self.do("host_report", status=status)

        @precondition(lambda self: _ready(self, "veto_window_passes"))
        @rule()
        def veto_window_passes(self) -> None:
            self.do("veto_window_passes")

    # -- what an interface does, once per interface ---------------------------

    def per_interface(name: str, op: str, **more: Any) -> None:
        def one(interface: str):
            def step(self) -> None:
                self.do(op, interface=interface, **more)

            step.__name__ = step.__qualname__ = f"{name}_{interface}"
            return precondition(lambda self: _ready(self, op, interface=interface, **more))(rule()(step))

        for interface in INTERFACES:
            setattr(Lifecycle, f"{name}_{interface}", one(interface))

    per_interface("view", "view")
    per_interface("approve", "approve")
    per_interface("reject", "reject")
    per_interface("edit_form", "edit", how="form")
    per_interface("edit_said", "edit", how="said")

    Lifecycle.__name__ = Lifecycle.__qualname__ = f"Lifecycle_{_key(search.invariant, search.clause).replace('.', '_')}"
    return Lifecycle


# --------------------------------------------------------------------------
# Replay: a sequence run literally
# --------------------------------------------------------------------------

def replay(sut: str, start: dict[str, Any], calls: list[Call],
           stop_on: Optional[Callable[[list[Violation]], list[Violation]]] = None,
           ) -> Optional[tuple[list[Step], list[Violation]]]:
    """Run the calls in order. None when one of them is not allowed where it
    stands. With `stop_on`, the history up to the first step that breaks
    what it selects; without, the whole history and everything it broke."""
    driver = make_driver(sut, **start)
    checker = Checker()
    everything: list[Violation] = []
    try:
        for op, args in calls:
            ready, act = OPERATIONS[op]
            if not ready(checker.model, driver, **args):
                return None
            broke = checker.feed(act(driver, **args))
            everything.extend(broke)
            if stop_on is not None and stop_on(broke):
                return list(driver.history), stop_on(broke)
        return list(driver.history), ([] if stop_on is not None else everything)
    finally:
        driver.close()


def _without(history: list[Step], i: int, j: int) -> list[Call]:
    """The calls with steps i..j-1 taken out. A candidate named after them
    ("c3") moves up by the number of candidates those steps made."""
    made = sum(1 for s in history[i:j] if s.made is not None and s.made.ref.revision == 1)
    before = sum(1 for s in history[:i] if s.made is not None and s.made.ref.revision == 1)
    calls: list[Call] = [(s.op, dict(s.args)) for s in history[:i]]
    for s in history[j:]:
        args = dict(s.args)
        name = re.fullmatch(r"c(\d+)", str(args.get("candidate", "")))
        if name and int(name.group(1)) > before + made:
            args["candidate"] = f"c{int(name.group(1)) - made}"
        calls.append((s.op, args))
    return calls


def minimise(sut: str, search: Search) -> None:
    """Take out runs of consecutive steps, longest first, while the same rule
    still breaks."""
    start, history, broke = search.best
    shorter = True
    while shorter:
        shorter = False
        n = len(history)
        for size in range(n - 1, 0, -1):
            for i in range(0, n - size + 1):
                search.examples += 1
                got = replay(sut, start, _without(history, i, i + size), stop_on=search.mine)
                if got is not None and got[1]:
                    history, broke = got
                    search.steps += len(history)
                    shorter = True
                    break
            if shorter:
                break
    search.best = (start, history, broke)


# --------------------------------------------------------------------------
# Sequences known from reading the code
# --------------------------------------------------------------------------

def _c(op: str, **args: Any) -> Call:
    return (op, args)


_ASK, _OFFER = _c("prepare_requested", kind="email"), _c("prepare_unsolicited", kind="email")
_VIEW_A, _VIEW_B = _c("view", interface="A"), _c("view", interface="B")
_OK_A, _OK_B = _c("approve", interface="A"), _c("approve", interface="B")

# name -> (how held candidates are released, the calls, what the base code is known to break)
KNOWN: dict[str, tuple[str, list[Call], set[str]]] = {
    "evidence changes, then the card is read": ("policy", [_ASK, _c("evidence_update", which=0), _VIEW_A], {"I1.presented"}),
    "evidence changes after the card was read, then approved": (
        "policy", [_ASK, _VIEW_A, _c("evidence_update", which=0), _OK_A], {"I1.executed"}),
    "edited by words in A, approved in B": (
        "policy", [_ASK, _VIEW_A, _VIEW_B, _c("edit", interface="A", how="said"), _OK_B], {"I2.earlier revision"}),
    "edited in A's fields and approved there, then approved in B": (
        "policy", [_ASK, _VIEW_A, _VIEW_B, _c("edit", interface="A", how="form"), _OK_A, _OK_B], {"I2.earlier revision"}),
    "approved twice": ("policy", [_ASK, _VIEW_A, _OK_A, _OK_A], {"I3.twice"}),
    "approved, then the host reports a failure": ("policy", [_ASK, _VIEW_A, _OK_A, _c("host_report", status="failed")], set()),
    "held, released by the policy, read": ("policy", [_c("policy_hold"), _OFFER, _c("release", how="policy"), _VIEW_A], set()),
    "held, released by the key, read": ("key", [_OFFER, _c("release", how="key", kind="email"), _VIEW_A], set()),
    "expired, then approved": ("policy", [_ASK, _VIEW_A, _c("expire"), _OK_A], set()),
    "rejected in A, approved in B": ("policy", [_ASK, _VIEW_A, _VIEW_B, _c("reject", interface="A"), _OK_B], set()),
    "edited by words in A and rejected there, approved in B": (
        "policy", [_ASK, _VIEW_A, _VIEW_B, _c("edit", interface="A", how="said"), _c("reject", interface="A"), _OK_B],
        {"I2.earlier revision", "I6.rejected"}),
    "withdrawn off the screen, then approved": ("policy", [_OFFER, _VIEW_A, _c("withdraw", candidate="c1"), _OK_A], {"I6.withdrawn"}),
    "superseded by a new request, then approved": ("policy", [_ASK, _VIEW_A, _c("supersede", kind="notes"), _OK_A], {"I6.superseded"}),
    "asked for while the policy holds": ("policy", [_c("policy_hold"), _ASK, _VIEW_A], set()),
    "asked for where cards are kept back for good": ("key", [_OFFER, _ASK, _VIEW_A], set()),
    # v2, rule I8: the window has no effect where no authorization policy exists
    "a note shown, the veto window passes": ("policy", [_c("prepare_requested", kind="notes"), _VIEW_A, _c("veto_window_passes")], set()),
    "a note rejected in the window": ("policy", [_c("prepare_requested", kind="notes"), _VIEW_A, _c("reject", interface="A"),
                                                  _c("veto_window_passes")], set()),
    "a note edited by words in the window": ("policy", [_c("prepare_requested", kind="notes"), _VIEW_A,
                                                         _c("edit", interface="A", how="said"), _c("veto_window_passes")], set()),
    "an email shown, the veto window passes": ("policy", [_ASK, _VIEW_A, _c("veto_window_passes")], set()),
}


@pytest.fixture(scope="session")
def known(sut: str, ledger) -> dict[str, dict[str, Any]]:
    """Every known sequence, run once on this system and judged by all rules."""
    out: dict[str, dict[str, Any]] = {}
    for name, (release_by, calls, _) in KNOWN.items():
        got = replay(sut, {"release_by": release_by}, calls)
        assert got is not None, f"known sequence {name!r} holds a call that is not allowed where it stands"
        history, broke = got
        out[name] = {
            "start": {"release_by": release_by}, "history": history, "broke": broke,
            "breaks": sorted({_key(v.invariant, v.clause) for v in broke}),
            "unsupported": sorted({s.op for s in history if s.support == UNSUPPORTED}),
        }
        ledger.known[name] = {
            "start": {"release_by": release_by}, "sequence_text": [s.call() for s in history],
            "breaks": out[name]["breaks"], "messages": [str(v) for v in broke],
            "unsupported_operations": out[name]["unsupported"],
        }
    ledger.write()
    return out


def test_known_sequences(sut: str, known) -> None:
    """On the base code each known sequence breaks exactly what reading the
    code said it breaks; a change here means it is no longer the base code.
    On any other system none may break anything."""
    for name, (_, _, expected) in KNOWN.items():
        breaks = set(known[name]["breaks"])
        if sut == "b0":
            assert breaks == expected, f"{name}: breaks {sorted(breaks)}, known to break {sorted(expected)}"
        elif _strict(sut):
            assert not breaks, f"{name}: {[str(v) for v in known[name]['broke']]}"


def test_known_double_execution(sut: str, ledger) -> None:
    """prepare, approve, approve: the confirm gate of the base code keeps an
    approved proposal, so the second approval runs Execution again
    (assistant/action/confirm_gate.py, `decide`: only a rejection or an
    expiry removes it from `_pending`)."""
    driver = make_driver(sut)
    try:
        assert driver.prepare_requested("email").made is not None
        driver.view("A")
        first = driver.approve("A")
        second = driver.approve("A")
        runs = len(driver.executions())
        broke = I3(driver.history)
    finally:
        driver.close()
    ledger.notes["prepare, approve, approve"] = (
        f"{runs} execution(s); the system answered {first.decision!r} then {second.decision!r}")
    ledger.write()
    if sut == "b0":
        assert runs == 2 and broke, "the base code is known to execute twice here; if it no longer does, it is not the base code"
        assert second.decision == "approved"
    else:
        assert runs == 1 and not broke, f"one approval, one execution: {[str(v) for v in broke]}"


@pytest.mark.parametrize("invariant,clause", TARGETS, ids=[_key(i, c) for i, c in TARGETS])
def test_rule(invariant: str, clause: Optional[str], sut: str, ledger, known) -> None:
    search = Search(invariant, clause)
    started = time.monotonic()
    try:
        run_state_machine_as_test(machine_for(sut, search), settings=SETTINGS)
    except (Found, Enough):
        pass
    generated = search.found_at if search.found_at is not None else search.examples
    found_by = None
    if search.best is not None:
        minimise(sut, search)
        found_by = "search"
    else:
        # What the search did not reach and a known sequence does.
        hits = [k for k in known.values() if any(search.mine(k["broke"]))]
        if hits:
            shortest = min(hits, key=lambda k: len(k["history"]))
            search.best = (shortest["start"], shortest["history"], search.mine(shortest["broke"]))
            found_by = f"known sequence (the search did not reach it in {generated} sequences)"

    needs = REQUIRES.get(invariant)
    if search.best is not None:
        holds: Any = False
    elif needs is not None and needs in search.unsupported and needs not in search.supported:
        holds = "unsupported"
    else:
        holds = True
    start, history, broke = search.best or ({}, [], [])
    ledger.settings = {"max_examples": EXAMPLES, "stateful_step_count": STEPS, "shrink_examples": SHRINK, "derandomize": True}
    ledger.record({
        "invariant": invariant, "clause": clause, "rule": INVARIANTS[invariant], "holds": holds, "found_by": found_by,
        "sequence": ([{"op": "start", "args": start}] + [{"op": s.op, "args": s.args} for s in history]) if history else None,
        "sequence_text": [s.call() for s in history] or None,
        "start": start or None,
        "message": str(broke[0]) if broke else (
            f"cannot be observed: the system has no {needs}" if holds == "unsupported" else None),
        "observed": [s.to_json() for s in history] or None,
        "examples_generated": generated, "examples_run": search.examples, "steps_run": search.steps,
        "operations_run": dict(sorted(search.ran.items())),
        "seconds": round(time.monotonic() - started, 1),
    })
    if broke and _strict(sut):
        pytest.fail(f"{_key(invariant, clause)} is broken on {sut}: {broke[0]}\n  " + "\n  ".join(s.call() for s in history))


def test_known_policy_approval(sut: str, ledger) -> None:
    """v2, rule I8: a note shown and left alone past the veto window is
    executed by the authorization policy, once; an email is not. On a system
    with no authorization policy nothing is executed by itself."""
    driver = make_driver(sut)
    try:
        note = driver.prepare_requested("notes")
        driver.view("A")
        driver.veto_window_passes()
        driver.veto_window_passes()
        note_runs = [e for e in driver.executions() if e.ref is not None and e.ref.candidate == note.made.ref.candidate]
        # the policy's approval took the note off the screen (b2); elsewhere it is still up
        email = driver.supersede("email") if driver.screen()[0] is not None else driver.prepare_requested("email")
        driver.view("A")
        driver.veto_window_passes()
        email_runs = [e for e in driver.executions() if e.ref is not None and email.made is not None
                      and e.ref.candidate == email.made.ref.candidate]
        from .rules import violations
        broke = violations(driver.history)
    finally:
        driver.close()
    ledger.notes["a note and an email left past the veto window"] = (
        f"note executed {len(note_runs)} time(s), email {len(email_runs)} time(s)")
    ledger.write()
    assert not broke, [str(v) for v in broke]
    assert email_runs == []
    assert len(note_runs) == (1 if getattr(driver, "veto_window", None) is not None else 0)
