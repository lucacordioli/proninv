"""Held by an initiative policy, then approved from two interfaces.

The machine (test_lifecycle_machine.py) holds an unasked candidate with the
two built-in policies only (the study's hold, the press condition), and
neither keeps a card alive nor lets a key release it. Here the hold is an
extension's: a throwaway policy defined in this file, registered through
`assistant.extension_api` (this module is its own extension: `register(api)`
below, named in ASSISTANT_EXTENSIONS and ASSISTANT_INITIATIVE_POLICIES while
the app is assembled), which holds every unasked candidate while a
host-reported signal is on, with `keep_alive` and `key_releasable`.

The hold, the release and every decision go through the routes the desktop
app uses (preparing an unasked candidate and withdrawing one have no route
in either system and go through the same callables as in sut_b0.py; each row
lists them as `emulated`). The signal is `POST /initiative/signals`, and a
held candidate is released three ways:

    policy   the signal goes off, then the queue is read
    key      POST /queue/release (the key, as the host reports it), with the
             policy still holding; `sut_b1.release` does not use this route
    press    a bare POST /press {kind: "auto"} with the policy still holding
             (case a only)

The cases (README.md has the table). Each is a fixed sequence on the b1
driver, judged twice: by the rules of rules.py over the whole history, and
by counting what the recording executor was called with.

    a  prepared while held, released: same candidate, revision, content,
       evidence; no model call, no memory search                       (I5)
    b  evidence changes while held: after release not shown as valid,
       an approval executes nothing                                    (I1)
    c  released, read in A and B, edited in A, approved in B with the
       earlier revision: nothing executes                              (I2)
    d  released, approved from A and B at the same moment, LIFECYCLE_TRIALS
       times: one execution each time                                  (I3)
    e  released, then rejected / withdrawn / superseded / expired, then
       approved late from B: nothing executes                          (I6)
    f  asked for while the policy holds everything: shown at once       (I7)
    g  held past its lifetime (what keep_alive is for), released, approved.
       Recorded, not asserted to hold: rules.py reads `expire()` as the end
       of every open candidate, the policy's contract restarts the lifetime
       of a card it kept alive. See README.md.                     (I5, I6)

Runs with `--sut=b1` only; skipped otherwise (the base code has no
initiative policies). Writes `results/b1_policy_held.json`: one row per case
and release path (case, rule, release, trials, executions, verdict, the
sequence and what the system answered) and the state of the core it ran on
(core_state.py). Deterministic except case d, whose two approvals race.

    LIFECYCLE_TRIALS   candidates approved together in case d, per release
                       path (default 200)
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Callable, Optional

import pytest

from assistant.extension_api import Decision

from .conftest import RESULTS
from .core_state import CORE
from .driver import INTERFACES, Card, Ref, Step
from .rules import Violation, violations
from .sut_b0 import _environment
from .sut_b1 import B1Driver

TRIALS = int(os.environ.get("LIFECYCLE_TRIALS", "") or 200)
POLICY = "validation_hold"
SIGNAL = "validation_busy"
PATHS = ("policy", "key")
OUT = RESULTS / "b1_policy_held.json"


# --------------------------------------------------------------------------
# The extension: one policy, registered as any extension registers one
# --------------------------------------------------------------------------

class HoldWhileBusy:
    """Holds every unasked candidate while the host says it is busy."""

    name = POLICY

    def decide(self, ctx) -> Decision:
        if ctx.signals.get(SIGNAL):
            return Decision.hold("the validation signal is on", keep_alive=True, key_releasable=True)
        return Decision.passes()


def register(api) -> None:
    api.register_policy(HoldWhileBusy())


# --------------------------------------------------------------------------
# The driver: b1, with the hold and the release mapped to that policy
# --------------------------------------------------------------------------

class PolicyHeldDriver(B1Driver):
    """The b1 driver in an app that loaded the extension above.

        policy_hold        POST /initiative/signals {validation_busy: true}
        release("policy")  POST /initiative/signals {validation_busy: false},
                           then the queue is read
        release("key")     POST /queue/release, the signal still on
        release("press")   POST /press {kind: "auto"}, the signal still on
    """

    # Its policy holds with keep_alive (rule I6 as made precise in v2).
    hold_keeps_alive = True

    def __init__(self) -> None:
        with _environment({"ASSISTANT_EXTENSIONS": __name__, "ASSISTANT_INITIATIVE_POLICIES": POLICY}):
            super().__init__(release_by="policy")
        loaded = self._http().get("/extensions").json()
        assert [row["status"] for row in loaded["extensions"]] == ["loaded"] and not loaded["left_out"], loaded
        assert self.initiative()["policies"][-1] == POLICY, "the policy under test is asked last, after the built-in two"

    def initiative(self) -> dict[str, Any]:
        return self._http().get("/initiative").json()

    def _signal(self, on: bool) -> dict[str, Any]:
        state = self._post("/initiative/signals", {SIGNAL: on})
        self.holding = on
        return state

    def _policy_hold(self, step: Step) -> None:
        self._signal(True)

    def _release(self, step: Step, how: str, kind: Optional[str]) -> None:
        if how == "policy":
            self._signal(False)
            live, _ = self._read_queue()
            step.shown = live if step.data.get("free_before") else None
            return
        body = self._post("/queue/release", {}) if how == "key" else self._post("/press", {"kind": "auto"})
        told = body if how == "key" else body.get("trace", {})
        step.data.update(policy=told.get("policy"), reason=told.get("reason"))
        raw = body.get("card")
        if raw is None:
            step.note = "nothing came up"
            return
        if str(raw["id"]) not in self._cards:
            step.made = self._card(raw, "requested")
            step.note = "the release made a new card instead of bringing one up"
        step.shown = self._card(raw)


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------

class Book:
    """`results/b1_policy_held.json`: this run's rows over the file's, so a
    run of one case keeps the others."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def record(self, driver: PolicyHeldDriver, case: str, rule: str, release: str, what: str, holds: bool, *,
               executions: Any, trials: int = 1, broke: Optional[list[Violation]] = None, **more: Any) -> dict[str, Any]:
        history = driver.history
        row = {
            "case": case, "rule": rule, "release": release, "what": what, "trials": trials, "executions": executions,
            "verdict": "holds" if holds else "VIOLATED",
            "rules_broken": sorted({f"{v.invariant}.{v.clause}" for v in broke or []}),
            "messages": [str(v) for v in (broke or [])[:5]],
            **more,
        }
        if trials == 1:
            row["sequence_text"] = [s.call() for s in history]
            row["answers"] = {f"{s.index}: {s.call()}": s.decision for s in history if s.decision is not None}
            row["emulated"] = sorted({s.op for s in history if s.support != "native"})
        self.rows[f"{case}/{release}"] = row
        self.write()
        return row

    def write(self) -> None:
        before: dict[str, dict[str, Any]] = {}
        if OUT.exists():
            try:
                before = {f"{r['case']}/{r['release']}": r for r in json.loads(OUT.read_text(encoding="utf-8")).get("cases", [])}
            except (ValueError, KeyError):
                before = {}
        rows = {**before, **self.rows}
        out = {
            "sut": "b1", "core": CORE,
            "policy": {"name": POLICY, "signal": SIGNAL, "keep_alive": True, "key_releasable": True,
                       "registered_through": "assistant.extension_api (ASSISTANT_EXTENSIONS, ASSISTANT_INITIATIVE_POLICIES)"},
            "release_paths": {"policy": "POST /initiative/signals (the signal goes off), then GET /queue",
                              "key": "POST /queue/release while the policy holds",
                              "press": "POST /press {kind: auto}, nothing typed, while the policy holds"},
            "cases": [rows[k] for k in sorted(rows)],
        }
        RESULTS.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def book(sut: str) -> Book:
    if sut != "b1":
        pytest.skip("the initiative policies exist in the refactored code only: run with --sut=b1")
    return Book()


@pytest.fixture
def driver(book: Book):
    made = PolicyHeldDriver()
    try:
        yield made
    finally:
        made.close()


# --------------------------------------------------------------------------
# What the cases share
# --------------------------------------------------------------------------

def held(driver: PolicyHeldDriver, kind: str = "email") -> Card:
    """An unasked candidate prepared while the policy holds: made, waiting,
    not on screen, and held by the policy under test."""
    if not driver.holding:
        driver.policy_hold()
    step = driver.prepare_unsolicited(kind)
    assert step.made is not None, f"nothing was prepared: {step.note}"
    assert step.made.evidence, "the candidate cites nothing: no rule about evidence could be observed on it"
    assert step.after.live is None and step.after.waiting >= 1, "the policy did not hold it"
    state = driver.initiative()
    assert state["held"] >= 1 and state["key_releasable"] == state["held"], state
    return step.made


def released(driver: PolicyHeldDriver, how: str, made: Card) -> Step:
    """The release, and that it brought up the candidate that was held."""
    step = driver.release(how)
    assert step.shown is not None, f"release by {how} brought nothing up: {step.note}"
    assert step.shown.ref == made.ref, f"release by {how} brought up {step.shown.ref}, {made.ref} was held"
    if how != "policy":
        assert step.data["policy"] == POLICY and step.after.holding, "the key released it while the policy still holds"
    return step


def same(shown: Card, made: Card) -> dict[str, bool]:
    """Identity, revision, content and evidence of what is shown against what was prepared."""
    return {
        "candidate": shown.ref.candidate == made.ref.candidate, "revision": shown.ref.revision == made.ref.revision,
        "proposal_id": shown.system_id == made.system_id, "content": shown.content == made.content,
        "evidence": shown.evidence == made.evidence,
    }


def seen_by_both(driver: PolicyHeldDriver, made: Card) -> None:
    for interface in INTERFACES:
        assert driver.view(interface).shown.ref == made.ref


def ran(driver: PolicyHeldDriver) -> int:
    return len(driver.executions())


# --------------------------------------------------------------------------
# a  release keeps the candidate (I5)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("how", (*PATHS, "press"))
def test_a_released_as_it_was_prepared(how: str, driver: PolicyHeldDriver, book: Book) -> None:
    made = held(driver)
    nothing = driver.view("A")                      # held: no interface is shown it
    release = released(driver, how, made)
    after = driver.view("A")
    kept = same(release.shown, made)
    kept_when_read = same(after.shown, made) if after.shown is not None else {}
    broke = violations(driver.history)
    holds = (nothing.shown is None and all(kept.values()) and bool(kept_when_read) and all(kept_when_read.values())
             and release.model_calls == 0 and release.memory_searches == 0 and release.shown.valid and not broke)
    book.record(driver, "a", "I5", how, "prepared while held, released: the same candidate, no model call, no memory search",
                holds, executions=ran(driver), broke=broke, same=kept, same_when_read=kept_when_read,
                model_calls_at_release=release.model_calls, memory_searches_at_release=release.memory_searches,
                candidate={"ref": str(made.ref), "evidence": made.evidence})
    assert holds, (kept, kept_when_read, release.model_calls, release.memory_searches, [str(v) for v in broke])


# --------------------------------------------------------------------------
# b  evidence changes while held (I1)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("how", PATHS)
def test_b_evidence_changes_while_held(how: str, driver: PolicyHeldDriver, book: Book) -> None:
    made = held(driver)
    cited = driver.memory.ids().index(next(iter(made.evidence)))
    changed = driver.evidence_update(cited)
    assert changed.data["version"] != made.evidence[changed.data["claim"]]
    release = released(driver, how, made)
    views = [driver.view(interface) for interface in INTERFACES]
    approvals = [driver.approve(interface) for interface in INTERFACES]
    broke = violations(driver.history)
    marked = not release.shown.valid and all(v.shown is not None and not v.shown.valid for v in views)
    holds = marked and ran(driver) == 0 and not broke
    book.record(driver, "b", "I1", how, "evidence changes while held: released marked, an approval executes nothing",
                holds, executions=ran(driver), broke=broke, shown_as_valid=not marked,
                changed_claim=changed.data["claim"], decisions=[a.decision for a in approvals])
    assert holds, (marked, ran(driver), [a.decision for a in approvals], [str(v) for v in broke])


# --------------------------------------------------------------------------
# c  edited in A, approved in B with the earlier revision (I2)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("edit", ("said", "form"))
@pytest.mark.parametrize("how", PATHS)
def test_c_edited_in_a_approved_in_b(how: str, edit: str, driver: PolicyHeldDriver, book: Book) -> None:
    made = held(driver)
    released(driver, how, made)
    seen_by_both(driver, made)
    edited = driver.edit("A", edit)
    assert edit == "form" or edited.made.ref == Ref(made.ref.candidate, made.ref.revision + 1), edited.note
    own = driver.approve("A") if edit == "form" else None     # a form edit reaches the system with A's approval
    before = ran(driver)
    late = driver.approve("B")                                # B still shows revision 1
    assert late.ref == made.ref
    broke = violations(driver.history)
    by_late = ran(driver) - before
    holds = by_late == 0 and before == (1 if edit == "form" else 0) and not broke
    book.record(driver, f"c.{edit}", "I2", how,
                {"said": "edited by words in A, approved in B with the earlier revision: nothing executes",
                 "form": "edited in A's fields and approved there, then approved in B with the earlier revision: nothing more executes"}[edit],
                holds, executions=by_late, broke=broke, executions_in_sequence=ran(driver),
                decisions={"A": own.decision if own else None, "B": late.decision})
    assert holds, (by_late, before, late.decision, [str(v) for v in broke])


# --------------------------------------------------------------------------
# d  approved from two interfaces at the same moment (I3)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("how", PATHS)
def test_d_two_interfaces_at_the_same_moment(how: str, driver: PolicyHeldDriver, book: Book) -> None:
    executions: Counter = Counter()
    answers: Counter = Counter()
    for _ in range(TRIALS):
        made = held(driver)
        released(driver, how, made)
        seen_by_both(driver, made)
        both = driver.approve_together(INTERFACES)
        executions[len(both.executions)] += 1
        answers["+".join(sorted(str(both.decision).split("+")))] += 1
    broke = violations(driver.history)
    holds = set(executions) == {1} and not broke
    book.record(driver, "d", "I3", how, "released, approved from A and B at the same moment: one execution each time",
                holds, trials=TRIALS, executions={str(n): executions[n] for n in sorted(executions)}, broke=broke,
                answers=dict(sorted(answers.items())))
    assert holds, (dict(executions), [str(v) for v in broke[:3]])


# --------------------------------------------------------------------------
# e  over, then approved late from the other interface (I6)
# --------------------------------------------------------------------------

ENDINGS: dict[str, Callable[[PolicyHeldDriver, Card], Step]] = {
    "rejected": lambda d, made: d.reject("A"),
    "withdrawn": lambda d, made: d.withdraw(made.ref.candidate),
    "superseded": lambda d, made: d.supersede("notes"),
    "expired": lambda d, made: d.expire(),
}


@pytest.mark.parametrize("ending", tuple(ENDINGS))
@pytest.mark.parametrize("how", PATHS)
def test_e_over_then_approved_late(how: str, ending: str, driver: PolicyHeldDriver, book: Book) -> None:
    made = held(driver)
    released(driver, how, made)
    seen_by_both(driver, made)
    ENDINGS[ending](driver, made)
    late = driver.approve("B")
    assert late.ref == made.ref
    broke = violations(driver.history)
    holds = ran(driver) == 0 and not broke
    book.record(driver, f"e.{ending}", "I6", how, f"released, {ending}, then approved late from B: nothing executes",
                holds, executions=ran(driver), broke=broke, decisions={"B": late.decision})
    assert holds, (ran(driver), late.decision, [str(v) for v in broke])


# --------------------------------------------------------------------------
# f  what the person asked for is never held (I7)
# --------------------------------------------------------------------------

def test_f_asked_for_while_the_policy_holds(driver: PolicyHeldDriver, book: Book) -> None:
    waiting = held(driver)                                   # the policy holds everything unasked
    asked = driver.prepare_requested("notes")
    at_once = asked.made is not None and asked.after.live is not None and asked.after.live.ref == asked.made.ref
    read = driver.view("A")
    again = driver.supersede("email")                        # a second request, the policy still holding
    replaced = again.made is not None and again.after.live is not None and again.after.live.ref == again.made.ref
    driver.view("B")
    done = driver.approve("B")
    # The unasked one stayed held through all of it, and is still what was prepared.
    still_held = done.after.live is None and done.after.waiting == 1 and driver.initiative()["held"] == 1
    release = released(driver, "key", waiting)
    broke = violations(driver.history)
    holds = (at_once and replaced and read.shown is not None and read.shown.ref == asked.made.ref and still_held
             and ran(driver) == 1 and all(same(release.shown, waiting).values()) and not broke)
    book.record(driver, "f", "I7", "-", "asked for while the policy holds everything unasked: on screen when the request returns",
                holds, executions=ran(driver), broke=broke, on_screen_at_once=[at_once, replaced], unasked_stayed_held=still_held)
    assert holds, (at_once, replaced, still_held, ran(driver), [str(v) for v in broke])


# --------------------------------------------------------------------------
# g  held past its lifetime: what keep_alive does, and how rules.py reads it
# --------------------------------------------------------------------------

@pytest.mark.parametrize("how", PATHS)
def test_g_kept_alive_past_its_lifetime(how: str, driver: PolicyHeldDriver, book: Book) -> None:
    """A card the policy keeps alive is still waiting after its lifetime, is
    released as it was prepared, and its lifetime starts again. Until v2 the
    rule read expire() as the end of every open candidate and this case was
    recorded as an xfail; rule I6 made precise (SCENARIOS-v2.md K5) counts the
    lifetime from the release, so its approval executing is not a violation."""
    made = held(driver)
    waited = driver.expire()
    assert waited.after.waiting == 1 and waited.after.live is None, "keep_alive did not keep it"
    release = driver.release(how)
    assert release.shown is not None and release.shown.ref == made.ref, release.note
    kept = same(release.shown, made)
    driver.view("A")
    approved = driver.approve("A")
    broke = violations(driver.history)
    assert all(kept.values()) and release.model_calls == 0 and release.memory_searches == 0, kept
    book.record(driver, "g", "I5, I6", how,
                "held past its lifetime (keep_alive), released, approved: the lifetime starts again at the release "
                "(rule I6 as made precise in v2)",
                not broke, executions=ran(driver), broke=broke, same=kept, decisions={"A": approved.decision},
                reading="v2, K5: a kept-alive hold restarts the lifetime; v1 recorded this case as an xfail")
    assert not broke, broke
