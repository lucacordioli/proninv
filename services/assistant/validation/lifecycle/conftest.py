"""The ledger of a lifecycle run: what each test found, written to
`results/<sut>_counterexamples.json` as it is found and printed as a table
when the run ends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

RESULTS = Path(__file__).parent / "results"
_KEY = pytest.StashKey["Ledger"]()


def _key(entry: dict[str, Any]) -> str:
    return entry["invariant"] + (f".{entry['clause']}" if entry.get("clause") else "")


def _steps(entry: dict[str, Any]) -> int:
    return len(entry.get("sequence_text") or [])


def by_invariant(entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per rule. A rule searched case by case holds when every case
    holds, and its shortest sequence is the shortest among its broken cases."""
    rows = []
    for invariant in sorted({e["invariant"] for e in entries.values()}):
        own = [entries[k] for k in sorted(entries) if entries[k]["invariant"] == invariant]
        if len(own) == 1 and not own[0].get("clause"):
            rows.append({**own[0], "cases": []})
            continue
        broken = sorted((e for e in own if e["holds"] is False), key=_steps)
        if broken:
            holds: Any = False
        elif all(e["holds"] == "unsupported" for e in own):
            holds = "unsupported"
        else:
            holds = True
        lead = broken[0] if broken else {}
        rows.append({
            "invariant": invariant, "clause": None, "rule": own[0]["rule"], "holds": holds,
            "found_by": lead.get("found_by"), "sequence": lead.get("sequence"), "sequence_text": lead.get("sequence_text"),
            "start": lead.get("start"), "message": lead.get("message"),
            "examples_generated": sum(e.get("examples_generated", 0) for e in own),
            "examples_run": sum(e["examples_run"] for e in own), "steps_run": sum(e["steps_run"] for e in own),
            "seconds": round(sum(e["seconds"] for e in own), 1), "cases": own,
        })
    return rows


class Ledger:
    def __init__(self, sut: str) -> None:
        self.sut = sut
        self.path = RESULTS / f"{sut}_counterexamples.json"
        self.settings: dict[str, Any] = {}
        self.entries: dict[str, dict[str, Any]] = {}     # one per search: a rule, or one case of a rule
        self.known: dict[str, Any] = {}                  # the known sequences and what each broke
        self.notes: dict[str, str] = {}
        self.concurrency: dict[str, Any] = {}

    def record(self, entry: dict[str, Any]) -> None:
        self.entries[_key(entry)] = entry
        self.write()

    def write(self) -> None:
        """This run's entries over the file's: a run of one test (`-k I3`)
        keeps what the earlier full run found for the others."""
        RESULTS.mkdir(exist_ok=True)
        before: dict[str, Any] = {}
        if self.path.exists():
            try:
                before = json.loads(self.path.read_text(encoding="utf-8"))
            except ValueError:
                before = {}
        merged: dict[str, dict[str, Any]] = {}
        for row in before.get("invariants", []):
            for entry in row.get("cases") or [row]:
                merged[_key(entry)] = {k: v for k, v in entry.items() if k != "cases"}
        merged.update(self.entries)
        out = {"sut": self.sut, "settings": self.settings or before.get("settings", {}),
               "invariants": by_invariant(merged),
               "known_sequences": {**before.get("known_sequences", {}), **self.known},
               "notes": {**before.get("notes", {}), **self.notes}}
        self.path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def ledger(request, sut) -> Ledger:
    made = Ledger(sut)
    request.config.stash[_KEY] = made
    return made


def _verdict(holds: Any) -> str:
    return {True: "holds", False: "VIOLATED"}.get(holds, str(holds))


def pytest_terminal_summary(terminalreporter, config) -> None:
    made = config.stash.get(_KEY, None)
    if made is None or not (made.entries or made.concurrency or made.notes):
        return
    out = terminalreporter
    out.section(f"candidate lifecycle rules on --sut={made.sut}")
    if made.entries:
        out.write_line(f"{'rule':<16}{'verdict':<13}{'sequences':>10}{'steps':>8}{'time':>8}  shortest violating sequence found")
        for row in by_invariant(made.entries):
            for e in ([row] if not row["cases"] else [row, *row["cases"]]):
                name = ("  " if e.get("clause") else "") + _key(e)
                if e is row and row["cases"]:
                    out.write_line(f"{name:<16}{_verdict(e['holds']):<13}")
                    continue
                out.write_line(f"{name:<16}{_verdict(e['holds']):<13}{e['examples_run']:>10}{e['steps_run']:>8}{e['seconds']:>7.1f}s  "
                               + (" -> ".join(e["sequence_text"]) if e.get("sequence_text") else "-"))
                if e.get("message"):
                    by = f" [{e['found_by']}]" if e.get("found_by") and e["found_by"] != "search" else ""
                    out.write_line(f"{'':<16}{e['message']}{by}")
        total = sum(e["seconds"] for e in made.entries.values())
        out.write_line(f"{len(made.entries)} searches, {sum(e['examples_run'] for e in made.entries.values())} sequences, "
                       f"{sum(e['steps_run'] for e in made.entries.values())} steps, {total:.0f} s")
    for name, note in made.notes.items():
        out.write_line(f"{name}: {note}")
    if made.concurrency:
        out.write_line(f"two interfaces approving together, {made.concurrency['trials']} trials: executions per candidate "
                       f"{made.concurrency['executions_per_candidate']}")
    out.write_line(f"written to {made.path.relative_to(Path(__file__).parent)}")
