#!/usr/bin/env python3
"""Change impact of three features on the code as it stands (the baseline).

Compares four snapshots of `services/assistant` and `apps/proninv` kept side
by side in one folder:

    orig/       the base commit, untouched
    after_C1/   orig + C1 (the checklist capability)
    after_P1/   after_C1 + P1 (the daily hours for unasked cards)
    after_A1/   after_P1 + A1 (the table view)

and attributes every change to the feature whose step made it: orig ->
after_C1 is C1, after_C1 -> after_P1 is P1, after_P1 -> after_A1 is A1.

Per feature it reports the new files (path, lines) and the existing files
changed (path, lines added, lines removed, and why the file had to change),
split into production code and tests, and into backend (Python), app (Rust),
UI (JS / HTML / CSS) and config (everything else).

How lines are counted
    Non-blank lines only. A changed line is one line removed and one added,
    as in a unified diff. The comparison is difflib's on the non-blank lines
    of the two versions.
    A Rust file keeps its tests inline: from its first `#[cfg(test)]` line to
    the end is counted as test code, the rest as production code. Everywhere
    else a file is test code when it sits in a `tests/` folder.

Usage
    python3 measure.py                     # snapshots beside this script, or in the current folder
    python3 measure.py --root DIR --out DIR

Writes baseline_measures.json, baseline_measures.md and the three patches
C1.patch, P1.patch, A1.patch (`diff -ruN` between consecutive snapshots, paths
relative to the snapshot, so `patch -p1` applies them at the repository root).
Standard library only.
"""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from pathlib import Path

STEPS = [("C1", "orig", "after_C1"), ("P1", "after_C1", "after_P1"), ("A1", "after_P1", "after_A1")]

TITLES = {
    "C1": "C1 Checklist capability",
    "P1": "P1 Time-window policy (daily hours for unasked cards)",
    "A1": "A1 Table view",
}

# Never part of the code: caches and build output a test run leaves behind.
IGNORED_DIRS = {"__pycache__", ".pytest_cache", "target", "gen", "node_modules", ".git"}

LAYERS = {
    ".py": "backend (Python)",
    ".rs": "app (Rust)",
    ".js": "UI (JS/HTML/CSS)",
    ".html": "UI (JS/HTML/CSS)",
    ".css": "UI (JS/HTML/CSS)",
}
CONFIG = "config"
LAYER_ORDER = ["backend (Python)", "app (Rust)", "UI (JS/HTML/CSS)", CONFIG]

# Why each EXISTING file had to change, in one phrase. Written by hand after
# making the change; the script fails if a changed file has no reason here,
# so the table cannot silently lose one.
REASONS: dict[str, dict[str, str]] = {
    "C1": {
        "services/assistant/assistant/action/skills/__init__.py":
            "the skills package exports every skill by name",
        "services/assistant/assistant/app.py":
            "default_registry() constructs the skills one by one, by name",
        "services/assistant/assistant/pipeline/request_reader.py":
            "the Request reader's `skill` is a Literal of skill names and its prompt lists the kinds of draft",
        "services/assistant/assistant/action/skill_router.py":
            "the router's verb shortcut is a hard-coded table of (skill, verbs)",
        "services/assistant/assistant/action/commitment_detector.py":
            "the fallback when the reader gives no verdict routes on a hard-coded tuple of action cue words",
        "services/assistant/assistant/action/slot_filling.py":
            "slot filling keeps a per-component table of marked blanks, prompt rules that spell out each component's "
            "fields, and checks (off-topic, empty field) written for flat fields",
        "services/assistant/assistant/pipeline/proactive_loop.py":
            "the proactive reader has its own Literal of skill names and its own list in the prompt",
        "services/assistant/assistant/pipeline/card_reviser.py":
            "the reviser's prompt names the kinds of draft and what counts as words about one",
        "services/assistant/assistant/pipeline/study_log.py":
            "the study log's card text joins a list's values as strings (a list of objects came out as dict reprs)",
        "services/assistant/assistant/pipeline/wizard.html":
            "the experimenter's live view joins a list's values as strings ([object Object] for items)",
        "apps/proninv/src/skills/mod.rs":
            "host skills are declared (`pub mod`) and listed in all() by hand",
        "apps/proninv/ui/card.js":
            "the card has per-component tables (banner fields, button label, field labels) and a summary, a form and "
            "a reader that assume a value is flat or a list of strings",
        "apps/proninv/ui/card.css":
            "no style existed for rows inside one field (an item's tick box and text)",
    },
    "P1": {
        "services/assistant/assistant/pipeline/pause_gate.py":
            "the Pause gate knew two reasons to wait (talk, the study's hold); the daily hours and a wall clock are a third, added in place",
        "services/assistant/assistant/pipeline/surface_queue.py":
            "a waiting card expires by its own lifetime and the queue had no notion of why it waits: a card kept for the "
            "hours must survive, get its lifetime back when shown, and be findable by a press",
        "services/assistant/assistant/app.py":
            "the gate is built inside create_app() (the env var and the injectable clock are read there) and the "
            "press path had no branch for a card that is kept back",
    },
    "A1": {
        "apps/proninv/ui/index.html":
            "a view is a nav button, a section, a script tag and its wiring, all written inline in the one page (and the kiosk rule hides nav buttons one by one)",
        "apps/proninv/scripts/check-ui.sh":
            "the syntax check names each UI module by hand",
    },
}


def files_of(root: Path) -> dict[str, Path]:
    out = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == ".DS_Store":
            continue
        rel = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        out[rel.as_posix()] = path
    return out


def layer_of(rel: str) -> str:
    return LAYERS.get(Path(rel).suffix, CONFIG)


def in_tests_folder(rel: str) -> bool:
    return "tests" in Path(rel).parts[:-1]


def tagged_lines(rel: str, path: Path) -> list[tuple[str, bool]]:
    """The file's non-blank lines, each with whether it is test code."""
    try:
        raw = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return []   # a binary file has no lines to count
    all_test = in_tests_folder(rel)
    inline_from = None
    if rel.endswith(".rs") and not all_test:
        inline_from = next((i for i, line in enumerate(raw) if line.strip() == "#[cfg(test)]"), None)
    out = []
    for i, line in enumerate(raw):
        if not line.strip():
            continue
        out.append((line.rstrip(), all_test or (inline_from is not None and i >= inline_from)))
    return out


def split(lines: list[tuple[str, bool]]) -> dict[str, int]:
    test = sum(1 for _, is_test in lines if is_test)
    return {"production": len(lines) - test, "test": test}


def diff_counts(old: list[tuple[str, bool]], new: list[tuple[str, bool]]) -> dict[str, dict[str, int]]:
    added, removed = [], []
    matcher = difflib.SequenceMatcher(None, [text for text, _ in old], [text for text, _ in new], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed += old[i1:i2]
        if tag in ("replace", "insert"):
            added += new[j1:j2]
    return {"added": split(added), "removed": split(removed)}


def measure_step(feature: str, before: Path, after: Path) -> dict:
    a, b = files_of(before), files_of(after)
    new_files, changed, deleted = [], [], []
    for rel in sorted(b):
        lines = tagged_lines(rel, b[rel])
        if rel not in a:
            parts = split(lines)
            new_files.append({"path": rel, "layer": layer_of(rel), "lines": len(lines),
                              "production_lines": parts["production"], "test_lines": parts["test"]})
            continue
        if a[rel].read_bytes() == b[rel].read_bytes():
            continue
        counts = diff_counts(tagged_lines(rel, a[rel]), lines)
        if rel not in REASONS.get(feature, {}):
            sys.exit(f"{feature}: {rel} changed and has no reason in REASONS")
        changed.append({
            "path": rel, "layer": layer_of(rel),
            "added": sum(counts["added"].values()), "removed": sum(counts["removed"].values()),
            "production_added": counts["added"]["production"], "production_removed": counts["removed"]["production"],
            "test_added": counts["added"]["test"], "test_removed": counts["removed"]["test"],
            "why": REASONS[feature][rel],
        })
    for rel in sorted(a):
        if rel not in b:
            deleted.append(rel)

    def bucket() -> dict:
        return {"new_files": 0, "new_lines": 0, "existing_files_changed": 0, "lines_added": 0, "lines_removed": 0}

    by_kind = {"production": bucket(), "test": bucket()}
    by_layer = {layer: {"production": bucket(), "test": bucket()} for layer in LAYER_ORDER}
    for f in new_files:
        for kind in ("production", "test"):
            n = f[f"{kind}_lines"]
            if not n:
                continue
            for target in (by_kind[kind], by_layer[f["layer"]][kind]):
                target["new_files"] += 1
                target["new_lines"] += n
    for f in changed:
        for kind in ("production", "test"):
            plus, minus = f[f"{kind}_added"], f[f"{kind}_removed"]
            if not plus and not minus:
                continue
            for target in (by_kind[kind], by_layer[f["layer"]][kind]):
                target["existing_files_changed"] += 1
                target["lines_added"] += plus
                target["lines_removed"] += minus
    return {
        "feature": feature, "title": TITLES[feature], "from": before.name, "to": after.name,
        "new_files": new_files, "existing_files_changed": changed, "deleted_files": deleted,
        "totals": {
            "new_files": len(new_files), "new_lines": sum(f["lines"] for f in new_files),
            "existing_files_changed": len(changed),
            "lines_added": sum(f["added"] for f in changed), "lines_removed": sum(f["removed"] for f in changed),
        },
        "by_kind": by_kind, "by_layer": by_layer,
    }


def write_patch(root: Path, before: str, after: str, target: Path) -> int:
    """`diff -ruN before after`, run inside `root` so the paths are relative."""
    command = ["diff", "-ruN"] + [arg for name in sorted(IGNORED_DIRS) for arg in ("-x", name)] + ["-x", ".DS_Store", before, after]
    done = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if done.returncode not in (0, 1):   # 1 = the trees differ, which is the point
        sys.exit(f"diff failed for {before} -> {after}: {done.stderr.strip()}")
    target.write_text(done.stdout, encoding="utf-8")
    return done.stdout.count("\n")


def kind_of_new(f: dict) -> str:
    if f["production_lines"] and f["test_lines"]:
        return f"production {f['production_lines']} + inline tests {f['test_lines']}"
    return "test" if f["test_lines"] else "production"


def markdown(results: list[dict], base: str) -> str:
    out = ["# Baseline change impact: three features on the code as it stands", ""]
    out += [f"Base: `{base}`. Generated by `measure.py`; lines are non-blank lines, a changed line counts once as removed and once as added. "
            "A Rust file's inline `#[cfg(test)]` module is counted as test code.", ""]
    out += ["## Summary", "", "All code (production and tests):", "",
            "| Feature | New files | New lines | Existing files changed | Lines added | Lines removed |", "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        t = r["totals"]
        out.append(f"| {r['title']} | {t['new_files']} | {t['new_lines']} | {t['existing_files_changed']} | {t['lines_added']} | {t['lines_removed']} |")
    out += ["", "Production code only (a new Rust file counts here for its production lines, and under tests for its inline tests):", "",
            "| Feature | New files | New lines | Existing files changed | Lines added | Lines removed |", "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        t = r["by_kind"]["production"]
        out.append(f"| {r['title']} | {t['new_files']} | {t['new_lines']} | {t['existing_files_changed']} | {t['lines_added']} | {t['lines_removed']} |")
    out += ["", "Tests only:", "",
            "| Feature | New files | New lines | Existing files changed | Lines added | Lines removed |", "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        t = r["by_kind"]["test"]
        out.append(f"| {r['title']} | {t['new_files']} | {t['new_lines']} | {t['existing_files_changed']} | {t['lines_added']} | {t['lines_removed']} |")
    for r in results:
        out += ["", f"## {r['title']}", "", f"Snapshots: `{r['from']}` -> `{r['to']}`.", ""]
        out += ["### Existing files changed", ""]
        if r["existing_files_changed"]:
            out += ["| File | Layer | Added | Removed | Why it had to change |", "|---|---|---:|---:|---|"]
            for f in r["existing_files_changed"]:
                out.append(f"| `{f['path']}` | {f['layer']} | {f['added']} | {f['removed']} | {f['why']} |")
            t = r["totals"]
            out.append(f"| **{t['existing_files_changed']} files** | | **{t['lines_added']}** | **{t['lines_removed']}** | |")
        else:
            out.append("None.")
        out += ["", "### New files", ""]
        if r["new_files"]:
            out += ["| File | Layer | Kind | Lines |", "|---|---|---|---:|"]
            for f in r["new_files"]:
                out.append(f"| `{f['path']}` | {f['layer']} | {kind_of_new(f)} | {f['lines']} |")
            out.append(f"| **{r['totals']['new_files']} files** | | | **{r['totals']['new_lines']}** |")
        else:
            out.append("None.")
        out += ["", "### By layer", "",
                "| Layer | Kind | New files | New lines | Existing files changed | Lines added | Lines removed |", "|---|---|---:|---:|---:|---:|---:|"]
        for layer in LAYER_ORDER:
            for kind in ("production", "test"):
                t = r["by_layer"][layer][kind]
                if any(t.values()):
                    out.append(f"| {layer} | {kind} | {t['new_files']} | {t['new_lines']} | {t['existing_files_changed']} | {t['lines_added']} | {t['lines_removed']} |")
        if r["deleted_files"]:
            out += ["", "Deleted: " + ", ".join(f"`{p}`" for p in r["deleted_files"])]
    return "\n".join(out) + "\n"


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None, help="the folder holding orig/, after_C1/, after_P1/, after_A1/")
    parser.add_argument("--out", type=Path, default=None, help="where to write the results (default: the root)")
    parser.add_argument("--base", default="", help="a label for the base commit, written into the results")
    parser.add_argument("--no-patches", action="store_true", help="do not write the three patches")
    args = parser.parse_args()
    root = args.root or (here if (here / "orig").is_dir() else Path.cwd())
    missing = [name for name in ("orig", "after_C1", "after_P1", "after_A1") if not (root / name).is_dir()]
    if missing:
        sys.exit(f"{root}: missing snapshot folder(s): {', '.join(missing)}")
    out = args.out or root
    out.mkdir(parents=True, exist_ok=True)

    results = [measure_step(feature, root / before, root / after) for feature, before, after in STEPS]
    document = {
        "base": args.base,
        "counting": "non-blank lines; a changed line is one removed and one added; a Rust file's #[cfg(test)] module is test code; "
                    "a file under tests/ is test code",
        "layers": {"backend (Python)": "*.py", "app (Rust)": "*.rs", "UI (JS/HTML/CSS)": "*.js, *.html, *.css (wherever they live)",
                   "config": "everything else (shell scripts, env lines, manifests)"},
        "features": results,
    }
    (out / "baseline_measures.json").write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "baseline_measures.md").write_text(markdown(results, args.base or "the base commit"), encoding="utf-8")
    if not args.no_patches:
        for feature, before, after in STEPS:
            lines = write_patch(root, before, after, out / f"{feature}.patch")
            print(f"{feature}.patch: {lines} lines")
    for r in results:
        t, p = r["totals"], r["by_kind"]["production"]
        print(f"{r['feature']}: {t['new_files']} new files ({t['new_lines']} lines), {t['existing_files_changed']} existing files changed "
              f"(+{t['lines_added']} / -{t['lines_removed']}); production only: {p['existing_files_changed']} existing files "
              f"(+{p['lines_added']} / -{p['lines_removed']}), {p['new_files']} new ({p['new_lines']} lines)")


if __name__ == "__main__":
    main()
