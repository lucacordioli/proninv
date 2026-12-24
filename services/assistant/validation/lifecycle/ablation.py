"""Ablation of the lifecycle ledger's guards: which rule each one carries.

The ledger (`assistant/pipeline/lifecycle.py`) has five checks, `Guards`,
each switchable from code. Here every one is switched off alone, with all on
as the control, and the whole default-size run is repeated on the b1 driver
(`B1Driver.guards`): the 11 searches of the machine, the 15 known sequences,
"prepare, approve, approve", and the two interfaces approving together. What
is written down per configuration is which rules break and the shortest
sequence found for each: the search's, or a known sequence when that is
shorter (the machine takes a known sequence only where its search found
none; its replay removes runs of consecutive steps and can stall above one).

A known sequence the base code breaks and no single guard off breaks is
stopped by more than one guard. Those are replayed with every pair of
guards off (`test_two_guards_off`), which says which two.

Nothing of the machine is copied: `test_lifecycle_machine.test_rule`,
`test_known_double_execution`, `replay`, `KNOWN`, `TARGETS` and the
concurrent test are imported and called as plain functions, with a ledger
(conftest.py's `Ledger`) whose file is in a temporary directory. The rules
are rules.py's, untouched. The one thing restated here is the loop of the
`known` fixture, which pytest does not let a function call.

Not collected by a run of the folder (its name is not `test_*.py`); run it by
name, from `services/assistant`:

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test \
        python -m pytest validation/lifecycle/ablation.py -q --sut=b1

15 to 20 minutes. Runs with `--sut=b1` only (skipped otherwise). Writes
`results/b1_ablation.json` and `results/b1_ablation.md`, and nothing else
under `results/`: the default-size files of both systems are hashed before
and after every configuration and the test fails if one changed. A run of
one configuration (`-k revision`) keeps the others in the two files.

The machine's switches apply (LIFECYCLE_EXAMPLES, LIFECYCLE_STEPS,
LIFECYCLE_SHRINK, LIFECYCLE_TRIALS); LIFECYCLE_STRICT does not: a broken
rule never fails a guard-off configuration, it is the result. The control
must break nothing, and each guard off must break the rule the ledger's
docstring names for it (`CARRIES`); what else breaks is recorded.
`test_two_guards_off` reads the six configurations from the result file and
is skipped while one is missing.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Optional

import pytest

from assistant.pipeline.lifecycle import Guards

from . import test_lifecycle_machine as machine
from . import test_two_interfaces_concurrent as concurrent
from .conftest import RESULTS, Ledger, by_invariant
from .core_state import CORE
from .driver import UNSUPPORTED
from .sut_b1 import B1Driver

GUARDS = tuple(f.name for f in dataclasses.fields(Guards))
CONTROL = "none (control)"
# The rule each guard is there for, as the ledger's docstring says it.
CARRIES = {"revision": "I2", "single_execution": "I3", "evidence": "I1", "closed_state": "I6", "outcome_record": "I4"}
RULES = ("I1", "I2", "I3", "I4", "I5", "I6", "I7")
CONCURRENT = "two interfaces at once"
OUT_JSON, OUT_MD = RESULTS / "b1_ablation.json", RESULTS / "b1_ablation.md"
_LEFT_ALONE = ("b0_counterexamples.json", "b0_concurrency.json", "b1_counterexamples.json", "b1_concurrency.json")


def _hashes() -> dict[str, Optional[str]]:
    return {name: hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() if (RESULTS / name).exists() else None
            for name in _LEFT_ALONE}


def _known(sut: str, ledger: Ledger) -> dict[str, dict[str, Any]]:
    """The body of the machine's `known` fixture, on the driver as it is
    switched now: every known sequence replayed and judged by all rules."""
    out: dict[str, dict[str, Any]] = {}
    for name, (release_by, calls, _) in machine.KNOWN.items():
        got = machine.replay(sut, {"release_by": release_by}, calls)
        assert got is not None, f"known sequence {name!r} holds a call that is not allowed where it stands"
        history, broke = got
        out[name] = {"start": {"release_by": release_by}, "history": history, "broke": broke,
                     "breaks": sorted({machine._key(v.invariant, v.clause) for v in broke}),
                     "unsupported": sorted({s.op for s in history if s.support == UNSUPPORTED})}
        ledger.known[name] = {"start": {"release_by": release_by}, "sequence_text": [s.call() for s in history],
                              "breaks": out[name]["breaks"], "messages": [str(v) for v in broke],
                              "unsupported_operations": out[name]["unsupported"]}
    ledger.write()
    return out


def run_configuration(sut: str, off: Optional[str], scratch: Path, monkeypatch) -> dict[str, Any]:
    """The default-size run with one guard off (None: all on). Every result
    file the reused tests write goes to `scratch`."""
    guards = Guards() if off is None else dataclasses.replace(Guards(), **{off: False})
    ledger = Ledger(sut)
    ledger.path = scratch / f"{sut}_counterexamples.json"
    monkeypatch.setattr(concurrent, "RESULTS", scratch)
    monkeypatch.setattr(B1Driver, "guards", guards)

    known = _known(sut, ledger)
    for invariant, clause in machine.TARGETS:
        try:
            machine.test_rule(invariant, clause, sut, ledger, known)
        except pytest.fail.Exception:
            pass                                    # a broken rule is the result here, and is in the ledger
    for check in (machine.test_known_double_execution, concurrent.test_two_interfaces_approve_at_the_same_moment):
        try:
            check(sut, ledger)
        except AssertionError:
            pass                                    # as above: what it saw is in the ledger

    for entry in ledger.entries.values():
        _shorter_known(entry, known)
    rows = by_invariant(ledger.entries)
    together = ledger.concurrency
    violated = [r["invariant"] for r in rows if r["holds"] is False]
    if not together["I3_holds"]:
        violated.append(CONCURRENT)
    return {
        "guard_off": off, "guards": dataclasses.asdict(guards), "violated": violated,
        "rules": {r["invariant"]: _cell(r) for r in rows},
        "cases": {machine._key(e["invariant"], e.get("clause")): _cell(e) for e in ledger.entries.values() if e.get("clause")},
        "known_sequences_that_break": {name: k["breaks"] for name, k in known.items() if k["breaks"]},
        "prepare, approve, approve": ledger.notes.get("prepare, approve, approve"),
        "concurrency": {k: together[k] for k in ("trials", "executions_per_candidate", "answers", "I3_holds", "I3_violations")},
        "searches": {"sequences": sum(e["examples_run"] for e in ledger.entries.values()),
                     "steps": sum(e["steps_run"] for e in ledger.entries.values()),
                     "seconds": round(sum(e["seconds"] for e in ledger.entries.values()), 1)},
        "settings": ledger.settings,
    }


def _shorter_known(entry: dict[str, Any], known: dict[str, dict[str, Any]]) -> None:
    """Where the search broke a rule with more steps than a known sequence
    that breaks the same rule (same case), the known sequence is the
    shortest found; the search's is kept beside it."""
    if entry["holds"] is not False or entry.get("found_by") != "search":
        return
    mine = lambda v: v.invariant == entry["invariant"] and entry.get("clause") in (None, v.clause)
    hits = [k for k in known.values() if any(mine(v) for v in k["broke"])]
    if not hits:
        return
    best = min(hits, key=lambda k: len(k["history"]))
    if len(best["history"]) >= len(entry["sequence_text"]):
        return
    entry.update(found_by=f"known sequence (the search's shortest has {len(entry['sequence_text'])} steps)",
                 search_sequence_text=entry["sequence_text"], sequence_text=[s.call() for s in best["history"]],
                 sequence=[{"op": "start", "args": best["start"]}] + [{"op": s.op, "args": s.args} for s in best["history"]],
                 start=best["start"], message=str(next(v for v in best["broke"] if mine(v))),
                 observed=[s.to_json() for s in best["history"]])


def _cell(entry: dict[str, Any]) -> dict[str, Any]:
    """One rule (or one case of a rule) in one configuration."""
    out: dict[str, Any] = {"holds": entry["holds"]}
    if entry["holds"] is False:
        out.update(found_by=entry.get("found_by"), steps=len(entry["sequence_text"]), start=entry.get("start"),
                   sequence_text=entry["sequence_text"], message=entry.get("message"))
        if entry.get("search_sequence_text"):
            out["search_sequence_text"] = entry["search_sequence_text"]
    return out


# --------------------------------------------------------------------------
# The two files
# --------------------------------------------------------------------------

def _order(name: str) -> int:
    return -1 if name == CONTROL else GUARDS.index(name) if name in GUARDS else len(GUARDS)


def _read() -> dict[str, Any]:
    if OUT_JSON.exists():
        try:
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {}


def write(done: dict[str, dict[str, Any]], untouched: dict[str, Optional[str]], pairs: Optional[dict[str, Any]] = None) -> None:
    """This run's configurations over the files': a run of one keeps the others."""
    file = _read()
    before = file.get("configurations", {})
    pairs = pairs if pairs is not None else file.get("two_guards_off", {})
    merged = {**before, **done}
    configurations = {name: merged[name] for name in sorted(merged, key=_order)}
    off = {name: c for name, c in configurations.items() if name != CONTROL}
    breaks = {rule: [name for name, c in off.items() if rule in c["violated"]] for rule in (*RULES, CONCURRENT)}
    summary = {
        "necessary": {name: bool(c["violated"]) for name, c in off.items()},
        "rule_broken_by_guard_off": breaks,
        "rules_no_single_guard_breaks": [rule for rule in RULES if not breaks[rule]],
        "rules_broken_by_more_than_one_guard_off": [rule for rule in RULES if len(breaks[rule]) > 1],
        "known_sequences_stopped_by_two_guards": {name: [p["guards_off"] for p in found["breaks_with"]] for name, found in pairs.items()},
    }
    out = {"sut": "b1", "core": CORE, "what": "each guard of the lifecycle ledger off alone; the default-size machine, known sequences and concurrent trial",
           "summary": summary, "configurations": configurations, "two_guards_off": pairs, "left_untouched_sha256": untouched}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(_markdown(configurations, summary, pairs), encoding="utf-8")


def _markdown(configurations: dict[str, dict[str, Any]], summary: dict[str, Any], pairs: dict[str, Any]) -> str:
    def cell(c: dict[str, Any], rule: str) -> str:
        r = c["rules"].get(rule)
        if r is None:
            return "not run"
        if r["holds"] is False:
            return f"**VIOLATED** ({r['steps']})"
        return "holds" if r["holds"] is True else str(r["holds"])

    def together(c: dict[str, Any]) -> str:
        per = c["concurrency"]["executions_per_candidate"]
        text = ", ".join(f"{n} execution{'s' if n != '1' else ''} x {count}" for n, count in per.items())
        return text if c["concurrency"]["I3_holds"] else f"**VIOLATED**: {text}"

    lines = [
        "# Ablation of the lifecycle ledger's guards (b1)",
        "",
        "Written by `ablation.py`; do not edit. One guard of `assistant/pipeline/lifecycle.py` off per row, the",
        "default-size run repeated (11 searches, 15 known sequences, the concurrent trial). In brackets: the number",
        "of steps of the shortest violating sequence found.",
        "",
        f"| guard off | {' | '.join(RULES)} | {CONCURRENT} |",
        f"|---|{'---|' * (len(RULES) + 1)}",
    ]
    for name, c in configurations.items():
        lines.append(f"| {name.replace('_', ' ') if name == CONTROL else f'`{name}`'} | {' | '.join(cell(c, r) for r in RULES)} | {together(c)} |")
    lines += ["", "## What the table says", ""]
    for name, needed in summary["necessary"].items():
        broken = [rule for rule, by in summary["rule_broken_by_guard_off"].items() if name in by]
        lines.append(f"- `{name}` off breaks {', '.join(broken)}." if needed else f"- `{name}` off breaks nothing: not shown necessary by this run.")
    more = summary["rules_broken_by_more_than_one_guard_off"]
    lines.append(f"- Rules that break under more than one guard off (each of those guards is needed for it): {', '.join(more) or 'none'}.")
    lines.append(f"- Rules no single guard off breaks (kept elsewhere than in these five checks, or by more than one of them): "
                 f"{', '.join(summary['rules_no_single_guard_breaks']) or 'none'}.")
    lines += ["", "## Shortest violating sequences", ""]
    for name, c in configurations.items():
        entries = {**{k: v for k, v in c["rules"].items() if not any(case.startswith(f"{k}.") for case in c["cases"])}, **c["cases"]}
        for key in sorted(entries):
            e = entries[key]
            if e["holds"] is not False:
                continue
            start = f" (released by {e['start']['release_by']})" if e.get("start") else ""
            lines += [f"- `{name}` off, {key}, {e['found_by']}{start}:", f"  `{' -> '.join(e['sequence_text'])}`", f"  {e['message']}"]
        if not c["concurrency"]["I3_holds"]:
            lines.append(f"- `{name}` off, {CONCURRENT}: {c['concurrency']['I3_violations']} of {c['concurrency']['trials']} "
                         f"candidates executed more than once.")
    if pairs:
        lines += ["", "## Known sequences that two guards stop", "",
                  "Broken by the base code, by no single guard off; replayed with every pair of guards off.", ""]
        for name, found in pairs.items():
            lines.append(f"- \"{name}\" (b0 breaks {', '.join(found['b0_breaks'])}):")
            lines.append(f"  `{' -> '.join(found['sequence_text'])}`")
            for p in found["breaks_with"]:
                lines.append(f"  breaks {', '.join(p['breaks'])} with `{'` and `'.join(p['guards_off'])}` off")
            if not found["breaks_with"]:
                lines.append("  breaks under no pair of guards off")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------

_DONE: dict[str, dict[str, Any]] = {}


@pytest.mark.parametrize("off", (None, *GUARDS), ids=("control", *GUARDS))
def test_guard_off(off: Optional[str], sut: str, tmp_path: Path, monkeypatch) -> None:
    if sut != "b1":
        pytest.skip("the guards are the refactored code's: run with --sut=b1")
    before = _hashes()
    found = run_configuration(sut, off, tmp_path, monkeypatch)
    after = _hashes()
    _DONE[off or CONTROL] = found
    write(_DONE, after)
    assert after == before, f"a default-size result file changed: {[n for n in before if before[n] != after[n]]}"
    if off is None:
        assert not found["violated"], f"with every guard on, broken: {found['violated']}"
    else:
        assert CARRIES[off] in found["violated"], f"{off} off: {CARRIES[off]} still holds; broken: {found['violated'] or 'nothing'}"


def test_two_guards_off(sut: str, monkeypatch) -> None:
    """Which two guards stop a known sequence that no single guard off breaks."""
    if sut != "b1":
        pytest.skip("the guards are the refactored code's: run with --sut=b1")
    configurations = _read().get("configurations", {})
    if any(name not in configurations for name in GUARDS):
        pytest.skip("needs the six configurations in results/b1_ablation.json: run the whole file")
    before = _hashes()
    alone = set().union(*(configurations[name]["known_sequences_that_break"] for name in GUARDS))
    pairs: dict[str, Any] = {}
    for name, (release_by, calls, b0_breaks) in machine.KNOWN.items():
        if not b0_breaks or name in alone:
            continue
        found = pairs[name] = {"b0_breaks": sorted(b0_breaks), "sequence_text": [], "breaks_with": []}
        for two in itertools.combinations(GUARDS, 2):
            monkeypatch.setattr(B1Driver, "guards", dataclasses.replace(Guards(), **{g: False for g in two}))
            history, broke = machine.replay(sut, {"release_by": release_by}, calls)
            found["sequence_text"] = [s.call() for s in history]
            if broke:
                found["breaks_with"].append({"guards_off": list(two), "breaks": sorted({machine._key(v.invariant, v.clause) for v in broke}),
                                             "messages": [str(v) for v in broke]})
    write({}, _hashes(), pairs)
    assert _hashes() == before
    for name, found in pairs.items():
        assert found["breaks_with"], f"{name!r} breaks on the base code and under no one or two guards off"
