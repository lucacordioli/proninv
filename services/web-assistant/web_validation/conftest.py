"""The verdict table of a lifecycle run on the web instance, printed at the end
(the first validation's own printer expects its results under its own folder)."""

from __future__ import annotations

from validation.lifecycle.conftest import _KEY, _key, _verdict, by_invariant


def pytest_terminal_summary(terminalreporter, config) -> None:
    made = config.stash.get(_KEY, None)
    if made is None or not (made.entries or made.concurrency or made.notes):
        return
    out = terminalreporter
    out.section(f"candidate lifecycle rules on the {made.sut} instance")
    for row in by_invariant(made.entries):
        for e in ([row] if not row["cases"] else row["cases"]):
            out.write_line(f"{_key(e):<28}{_verdict(e['holds']):<10}{e['examples_run']:>8} sequences {e['steps_run']:>8} steps  "
                           + (" -> ".join(e["sequence_text"]) if e.get("sequence_text") else ""))
            if e.get("message"):
                out.write_line(f"{'':<28}{e['message']}")
    if made.entries:
        out.write_line(f"{len(made.entries)} searches, {sum(e['examples_run'] for e in made.entries.values())} sequences, "
                       f"{sum(e['steps_run'] for e in made.entries.values())} steps")
    for name, note in made.notes.items():
        out.write_line(f"{name}: {note}")
    if made.concurrency:
        out.write_line(f"two interfaces approving together, {made.concurrency['trials']} trials: executions per candidate "
                       f"{made.concurrency['executions_per_candidate']}")
    out.write_line(f"written to {made.path}")
