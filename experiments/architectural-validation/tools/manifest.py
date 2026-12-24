#!/usr/bin/env python3
"""Freeze manifest of the core: one sha256 per core file.

The core is defined in services/assistant/validation/SCENARIOS.md: every file
under the roots below, minus the folders where extensions live. `write` records
the hashes at the freeze; `verify` reports every core file that was changed,
added or removed since. An extension that needs a core change therefore shows
up here and goes to ESCAPE-LOG.md.

Usage (from the repository root):
    python3 experiments/architectural-validation/tools/manifest.py write  [--out FILE]
    python3 experiments/architectural-validation/tools/manifest.py verify [--manifest FILE]

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
V1 = REPO / "experiments/architectural-validation/freeze/core-manifest.json"
# Architecture v2 (services/assistant/validation/SCENARIOS-v2.md) is frozen in
# its own manifest; v1's is kept as it was written. The default is the newest.
V2 = REPO / "experiments/architectural-validation/freeze/core-manifest-v2.json"
DEFAULT = V2 if V2.exists() else V1

# root -> sub-folders that are NOT core (extensions and their registration live there).
# A root may be one file.
CORE_ROOTS: dict[str, tuple[str, ...]] = {
    "services/assistant/assistant": (),
    "services/memory-api/memory_api": (),
    "apps/proninv/src": ("skills",),
    "apps/proninv/ui": ("adapters",),
    # The contract suites and the conformance checks: an extension must not
    # edit the suite it has to pass, nor the test that reads this manifest.
    "services/assistant/tests/contracts": (),
    "apps/proninv/tests/ui/contracts": (),
    "tests/test_core_freeze.py": (),
}
IGNORED_DIRS = {"__pycache__", ".pytest_cache", "target", "gen", "node_modules"}
IGNORED_SUFFIXES = {".pyc"}


def core_files() -> list[Path]:
    out: list[Path] = []
    for root, excluded in CORE_ROOTS.items():
        base = REPO / root
        for path in [base] if base.is_file() else sorted(base.rglob("*")):
            if not path.is_file() or path.suffix in IGNORED_SUFFIXES:
                continue
            rel = path.relative_to(base).parts   # () for a root that is one file
            if any(part in IGNORED_DIRS for part in rel) or (rel and rel[0] in excluded):
                continue
            out.append(path)
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def write(out: Path) -> int:
    files = {str(p.relative_to(REPO)): digest(p) for p in core_files()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"git_head_at_freeze": head(), "roots": {k: list(v) for k, v in CORE_ROOTS.items()},
                               "files": files}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out.resolve().relative_to(REPO)}: {len(files)} core files")
    return 0


def verify(manifest: Path) -> int:
    frozen = json.loads(manifest.read_text())["files"]
    now = {str(p.relative_to(REPO)): digest(p) for p in core_files()}
    changed = sorted(f for f in frozen if f in now and frozen[f] != now[f])
    removed = sorted(f for f in frozen if f not in now)
    added = sorted(f for f in now if f not in frozen)
    for label, items in (("changed", changed), ("removed", removed), ("added", added)):
        for item in items:
            print(f"{label}: {item}")
    total = len(changed) + len(removed) + len(added)
    print(f"{len(frozen)} frozen core files; {total} differ" if total else f"{len(frozen)} frozen core files; none differ")
    return 1 if total else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write"); w.add_argument("--out", type=Path, default=DEFAULT)
    v = sub.add_parser("verify"); v.add_argument("--manifest", type=Path, default=DEFAULT)
    args = parser.parse_args()
    return write(args.out) if args.command == "write" else verify(args.manifest)


if __name__ == "__main__":
    sys.exit(main())
