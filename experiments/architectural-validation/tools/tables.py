#!/usr/bin/env python3
"""The tables of the architectural validation, from the recorded files.

Reads only what the runs left behind and counts lines itself; no number in a
table is typed by hand:

    extensions/<ID>.json                 one record per scenario (PROTOCOL.md)
    extensions/hostile.json              the hostile cases
    baseline/baseline_measures.json      C1, P1, A1 on the code before the refactoring
    freeze/core-manifest.json, core-at-freeze.tar.gz   the core as frozen
    services/assistant/validation/lifecycle/results/   the lifecycle runs

and writes, under tables/, one CSV and one LaTeX tabular per table plus
SUMMARY.md with all of them:

    extensions        cost of each of the nine extensions and two compositions
                      (set: "design" shaped the first refactoring; "after first
                      freeze" is the held-out set of SCENARIOS.md, implemented on
                      the first frozen core. Three of those needed a core change,
                      which the final core includes, so against the final core
                      all nine are development scenarios; its own held-out
                      scenarios are in SUMMARY-v2.md)
    baseline          C1, P1, A1: before the refactoring vs as an extension
    refactoring       what the refactoring itself changed (base commit -> freeze);
                      kept as recorded where the base commit, the study version,
                      is not in the repository
    core_changes      what changed in the core after the freeze, by scenario
    lifecycle         each rule on the code before and after
    ablation          which rule breaks with each guard off      (when recorded)
    policy_held       held by a policy, approved from two interfaces (when recorded)
    hostile           the hostile cases                           (when recorded)

How lines are counted (the rule of baseline/measure.py): non-blank lines; a
changed line is one removed and one added (difflib on the non-blank lines); in
a Rust file everything from the first `#[cfg(test)]` line on is test code.

Usage (from the repository root):  python3 experiments/architectural-validation/tools/tables.py
Standard library only.
"""

from __future__ import annotations

import csv
import difflib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = REPO / "experiments/architectural-validation"
OUT = HERE / "tables"
RESULTS = REPO / "services/assistant/validation/lifecycle/results"
ORDER = ["C1", "P1", "A1", "C2", "P2", "P3", "P4", "P5", "A2", "X1", "X2"]
DESIGN = {"C1", "P1", "A1"}
warnings: list[str] = []


# ---------------------------------------------------------------- counting

def nonblank(text: str) -> list[str]:
    return [line.rstrip() for line in text.splitlines() if line.strip()]


def split_rust(lines: list[str]) -> tuple[list[str], list[str]]:
    for i, line in enumerate(lines):
        if line.strip().startswith("#[cfg(test)]"):
            return lines[:i], lines[i:]
    return lines, []


def production_lines(path: Path) -> int:
    lines = nonblank(path.read_text(errors="replace"))
    return len(split_rust(lines)[0]) if path.suffix == ".rs" else len(lines)


def test_lines(path: Path) -> int:
    lines = nonblank(path.read_text(errors="replace"))
    return len(split_rust(lines)[1]) if path.suffix == ".rs" else len(lines)


def diff_counts(old: str, new: str) -> tuple[int, int]:
    a, b = nonblank(old), nonblank(new)
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return added, removed


# ---------------------------------------------------------------- sources

def manifest() -> dict:
    return json.loads((HERE / "freeze/core-manifest.json").read_text())


def frozen_files() -> dict[str, str]:
    with tarfile.open(HERE / "freeze/core-at-freeze.tar.gz") as tar:
        return {m.name: tar.extractfile(m).read().decode(errors="replace") for m in tar.getmembers() if m.isfile()}


def at_base(path: str, base: str) -> str | None:
    done = subprocess.run(["git", "-C", str(REPO), "show", f"{base}:{path}"], capture_output=True)
    return done.stdout.decode(errors="replace") if done.returncode == 0 else None


def base_exists(base: str) -> bool:
    """Whether the commit the refactoring started from is in this repository.
    It is the study version, which only the development history holds; without
    it `at_base` answers None for every file and each would count as added."""
    try:
        done = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{base}^{{commit}}"], capture_output=True)
    except OSError:
        return False
    return done.returncode == 0


def recorded(name: str) -> tuple[list[str], list[list]] | None:
    """The table of that name as it was last written under tables/."""
    path = OUT / f"{name}.csv"
    if not path.is_file():
        return None
    with path.open(newline="") as fh:
        head, *rows = list(csv.reader(fh))
    return head, rows


def records() -> list[dict]:
    out = []
    for ident in ORDER:
        path = HERE / "extensions" / f"{ident}.json"
        if path.exists():
            out.append(json.loads(path.read_text()))
        else:
            warnings.append(f"no record for {ident}")
    return out


def claimed_core_lines(record: dict) -> dict[str, tuple[int, int]]:
    """Per core file, the (added, removed) non-blank lines the record claims."""
    change = record.get("core_change") or {}
    out: dict[str, tuple[int, int]] = {}
    if "file" in change:
        out[change["file"]] = (change.get("added", 0), change.get("removed", 0))
    for key, value in change.items():
        if isinstance(value, dict) and "/" in key:
            added = value.get("added_non_blank", value.get("lines_added", value.get("added", 0)))
            out[key] = (added, value.get("lines_removed", value.get("removed", 0)))
    return out


# ---------------------------------------------------------------- tables

def table_extensions(recs: list[dict]) -> tuple[list[str], list[list]]:
    head = ["id", "set", "kind", "scenario", "files added", "production lines", "registration lines",
            "test lines", "core files changed", "core lines +", "core lines -", "contract suite",
            "acceptance met", "outcome"]
    rows = []
    for r in recs:
        files = [REPO / f for f in r.get("files_added", [])]
        missing = [str(f.relative_to(REPO)) for f in files if not f.exists()]
        if missing:
            warnings.append(f"{r['id']}: listed files missing: {missing}")
        files = [f for f in files if f.exists()]
        tests = [REPO / f for f in r.get("tests_added", []) if (REPO / f).exists()]
        claimed = claimed_core_lines(r)
        acceptance = r.get("acceptance", [])
        rows.append([
            r["id"], "design" if r["id"] in DESIGN else ("composition" if r["id"].startswith("X") else "after first freeze"),
            r.get("kind", ""), r.get("scenario", ""), len(files), sum(production_lines(f) for f in files),
            sum(item.get("lines", 0) for item in r.get("registration", [])),
            sum(test_lines(f) for f in tests) + sum(test_lines(f) for f in files if f.suffix == ".rs"),
            len(r.get("core_files_changed", [])), sum(a for a, _ in claimed.values()), sum(d for _, d in claimed.values()),
            str(r.get("contract_suite", "")).split(" (")[0].split(";")[0],
            f"{sum(1 for a in acceptance if a.get('met'))}/{len(acceptance)}", r.get("outcome", ""),
        ])
    return head, rows


def table_baseline(recs: list[dict], ext_rows: list[list]) -> tuple[list[str], list[list]]:
    base = json.loads((HERE / "baseline/baseline_measures.json").read_text())
    by_id = {row[0]: row for row in ext_rows}
    head = ["id", "scenario", "before: existing files changed", "before: lines + in existing files",
            "before: lines - in existing files", "before: new files", "before: new lines",
            "after: core files changed", "after: registration lines", "after: new files", "after: production lines"]
    rows = []
    for feature in base["features"]:
        ident, totals = feature["feature"], feature["totals"]
        after = by_id.get(ident)
        if after is None:
            continue
        rows.append([ident, after[3], totals["existing_files_changed"], totals["lines_added"], totals["lines_removed"],
                     totals["new_files"], totals["new_lines"], after[8], after[6], after[4], after[5]])
    return head, rows


def table_refactoring() -> tuple[list[str], list[list]] | None:
    base = manifest().get("git_head_at_freeze", "HEAD")
    if not base_exists(base):
        kept = recorded("refactoring")
        warnings.append(f"refactoring: the study version (commit {base[:7]}) is not in this repository, so the table "
                        "cannot be recomputed; " + ("the recorded one is kept" if kept else "it is left out"))
        return kept
    frozen = frozen_files()
    groups: dict[str, list[int]] = {}
    for path, text in frozen.items():
        if "/tests/" in path or path.startswith("tests/"):
            group = "contract suites and freeze test"
        elif path.startswith("services/assistant/"):
            group = "assistant (Python)"
        elif path.startswith("services/memory-api/"):
            group = "memory API (Python)"
        elif path.startswith("apps/proninv/src/"):
            group = "app (Rust)"
        else:
            group = "interface (JS, HTML, CSS)"
        old = at_base(path, base)
        added, removed = diff_counts(old or "", text)
        g = groups.setdefault(group, [0, 0, 0, 0, 0])
        g[0] += 1
        if old is None:
            g[2] += 1
            g[3] += added
        elif added or removed:
            g[1] += 1
            g[3] += added
            g[4] += removed
    head = ["part of the core", "files", "existing files changed", "files added", "lines +", "lines -"]
    rows = [[name, *vals] for name, vals in groups.items()]
    rows.append(["total", *[sum(vals[i] for vals in groups.values()) for i in range(5)]])
    return head, rows


def table_core_changes(recs: list[dict]) -> tuple[list[str], list[list]]:
    frozen = frozen_files()
    head = ["core file", "lines +", "lines -", "scenarios", "claimed +", "claimed -"]
    rows = []
    for path, text in sorted(frozen.items()):
        now = REPO / path
        added, removed = diff_counts(text, now.read_text(errors="replace") if now.exists() else "")
        if not (added or removed):
            continue
        who = [r["id"] for r in recs if path in r.get("core_files_changed", [])]
        claimed = [claimed_core_lines(r).get(path, (0, 0)) for r in recs if r["id"] in who]
        c_add, c_rem = sum(a for a, _ in claimed), sum(d for _, d in claimed)
        if not who:
            warnings.append(f"core file changed after the freeze with no scenario naming it: {path}")
        elif (c_add, c_rem) != (added, removed):
            warnings.append(f"{path}: measured +{added}/-{removed}, records claim +{c_add}/-{c_rem}")
        rows.append([path, added, removed, " ".join(who), c_add, c_rem])
    for path in sorted(p for p in manifest()["files"] if p not in frozen):
        warnings.append(f"in the manifest but not in the frozen copy: {path}")
    return head, rows


def lifecycle_file(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def table_lifecycle() -> tuple[list[str], list[list]]:
    head = ["rule", "before: verdict", "before: sequences", "before: steps", "before: shortest violating sequence",
            "after: verdict", "after: sequences", "after: steps"]
    before, after = lifecycle_file("b0_counterexamples.json"), lifecycle_file("b1_counterexamples.json")
    if not before or not after:
        warnings.append("lifecycle results missing")
        return head, []

    def verdict(item: dict) -> str:
        holds = item.get("holds")
        return "holds" if holds is True else "violated" if holds is False else str(holds)

    def key(item: dict) -> str:
        return item["invariant"] + (f".{item['clause']}" if item.get("clause") else "")

    def flat(data: dict) -> list[dict]:
        """A rule with clauses is reported clause by clause."""
        out = []
        for item in data["invariants"]:
            out.extend(item.get("cases") or [item])
        return out

    after_by = {key(i): i for i in flat(after)}
    rows = []
    for item in flat(before):
        other = after_by.get(key(item), {})
        found = item.get("found_by") or ""
        rows.append([key(item), verdict(item), item.get("examples_run", ""), item.get("steps_run", ""),
                     " -> ".join(item.get("sequence_text") or []) + (" [known sequence]" if found.startswith("known") else ""),
                     verdict(other) if other else "", other.get("examples_run", ""), other.get("steps_run", "")])
    for label, data in (("before", before), ("after", after)):
        cases = flat(data)
        rows.append([f"total, {label}", "", sum(c.get("examples_run", 0) for c in cases),
                     sum(c.get("steps_run", 0) for c in cases), "", "", "", ""])
    b_conc, a_conc = lifecycle_file("b0_concurrency.json"), lifecycle_file("b1_concurrency.json")
    if b_conc and a_conc:
        rows.append(["two interfaces approve at once", f"executions per candidate {b_conc['executions_per_candidate']}",
                     b_conc["trials"], "", "", f"executions per candidate {a_conc['executions_per_candidate']}",
                     a_conc["trials"], ""])
    return head, rows


def table_ablation() -> tuple[list[str], list[list]] | None:
    """One guard of the ledger off per row: which rules break."""
    path = RESULTS / "b1_ablation.json"
    if not path.exists():
        warnings.append("ablation: not recorded yet")
        return None
    data = json.loads(path.read_text())
    rules = ["I1", "I2", "I3", "I4", "I5", "I6", "I7"]
    head = ["guard off", *rules, "executions, two interfaces at once", "sequences"]
    rows = []
    for name, conf in data["configurations"].items():
        per = conf["concurrency"]["executions_per_candidate"]
        rows.append([name, *["holds" if conf["rules"][r]["holds"] is True else "violated" for r in rules],
                     ", ".join(f"{k} x {v}" for k, v in per.items()), conf["searches"]["sequences"]])
    return head, rows


def table_from_list(name: str, path: Path, list_key: str | None = None) -> tuple[list[str], list[list]] | None:
    """A recorded list of flat cases becomes a table as it is."""
    if not path.exists():
        warnings.append(f"{name}: not recorded yet ({path.relative_to(REPO)})")
        return None
    data = json.loads(path.read_text())
    cases = data if isinstance(data, list) else data.get(list_key or "cases") or next(
        (v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), [])
    head: list[str] = []
    for case in cases:
        for k, v in case.items():
            if k not in head and not isinstance(v, (dict, list)):
                head.append(k)
    return head, [[case.get(k, "") for k in head] for case in cases]


# ---------------------------------------------------------------- output

def tex_escape(value) -> str:
    text = str(value)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("{", r"\{"), ("}", r"\}")):
        text = text.replace(a, b) if a != "\\" else text.replace(a, "\0")
    return text.replace("\0", r"\textbackslash{}")


def write(name: str, head: list[str], rows: list[list], summary: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([head, *rows])
    tex = io.StringIO()
    tex.write("\\begin{tabular}{" + "l" * len(head) + "}\n\\hline\n")
    tex.write(" & ".join(tex_escape(h) for h in head) + " \\\\\n\\hline\n")
    for row in rows:
        tex.write(" & ".join(tex_escape(c) for c in row) + " \\\\\n")
    tex.write("\\hline\n\\end{tabular}\n")
    (OUT / f"{name}.tex").write_text(tex.getvalue())
    summary.append(f"## {name}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
                   + "\n".join("| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows) + "\n")


def main() -> int:
    recs = records()
    summary: list[str] = ["# Architectural validation: tables\n\nWritten by `tools/tables.py` from the recorded files. Do not edit.\n"]
    ext_head, ext_rows = table_extensions(recs)
    write("extensions", ext_head, ext_rows, summary)
    write("baseline", *table_baseline(recs, ext_rows), summary)
    refactoring = table_refactoring()
    if refactoring:
        write("refactoring", *refactoring, summary)
    write("core_changes", *table_core_changes(recs), summary)
    write("lifecycle", *table_lifecycle(), summary)
    ablation = table_ablation()
    if ablation:
        write("ablation", *ablation, summary)
    for name, path, key in (("policy_held", RESULTS / "b1_policy_held.json", None),
                            ("hostile", HERE / "extensions/hostile.json", None)):
        table = table_from_list(name, path, key)
        if table:
            write(name, *table, summary)
    if warnings:
        summary.append("## warnings\n\n" + "\n".join(f"- {w}" for w in warnings) + "\n")
    (OUT / "SUMMARY.md").write_text("\n".join(summary))
    print(f"wrote {OUT.relative_to(REPO)}/ ({len(list(OUT.glob('*.csv')))} tables)")
    for w in warnings:
        print("warning:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
