"""Which core a result was recorded on.

A lifecycle result is evidence about one state of the `assistant` package.
While extensions are built on the frozen core that state can move under a
run (an escape edits a core file), so the result files written by
`test_policy_held.py`, `ablation.py` and `large_search.py` carry this
fingerprint: one sha256 over every file of the package this process
imported (name and content, in name order; no `__pycache__`), and the hash
of each file a candidate's life goes through. Those per-file hashes are the
ones in `experiments/architectural-validation/freeze/core-manifest.json`,
so a result can be checked against the freeze without running anything.

Read once, when the module is imported, which is when the package is.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import assistant

# The files between "prepared" and "executed": the ledger, the policies, the
# queue, the confirm gate, the app that wires them, the extension surface.
WATCHED = ("pipeline/lifecycle.py", "pipeline/initiative.py", "pipeline/surface_queue.py", "pipeline/pause_gate.py",
           "action/confirm_gate.py", "app.py", "extension_api.py")


def core_state() -> dict[str, Any]:
    root = Path(assistant.__file__).resolve().parent
    each = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    whole = hashlib.sha256("".join(f"{digest}  {name}\n" for name, digest in each.items()).encode()).hexdigest()
    return {"package": "services/assistant/assistant", "files": len(each), "sha256": whole,
            "watched": {name: each.get(name) for name in WATCHED}}


CORE = core_state()
