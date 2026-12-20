"""The recorded model calls of the scripted sessions equal the golden trace.

`golden/b0_trace.json` was recorded from the code before the refactor (see
README.md). A fresh run must reproduce it call for call: tier, effort, model,
schema, system prompt, user prompt, response schema, cache predicate, and the
scripted answer served. `VALIDATION_UPDATE_GOLDEN=1` rewrites the golden file
instead of comparing (only ever to record a new reference, never to make a
failing comparison pass).
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path

import pytest

import sessions as scripted

GOLDEN = Path(__file__).resolve().parent / "golden" / "b0_trace.json"
FIELDS = ("tier", "effort", "model", "schema", "system", "user", "response_schema", "cache_if", "served")


def fresh_trace() -> list[dict]:
    sessions, _ = scripted.run_all()
    return json.loads(scripted.trace_json(sessions))   # the same normal form as the file


def _short_diff(a: object, b: object, limit: int = 14) -> str:
    a, b = str(a), str(b)
    lines = list(difflib.unified_diff(a.splitlines() or [""], b.splitlines() or [""], "golden", "fresh", lineterm="", n=1))
    if not lines or len(a) + len(b) < 200:
        return f"golden: {a[:300]!r}\n      fresh:  {b[:300]!r}"
    return "\n".join(lines[:limit]) + ("\n..." if len(lines) > limit else "")


def first_difference(golden: list[dict], fresh: list[dict]) -> str | None:
    """A message naming the first differing call, or None when equal."""
    g_names, f_names = [s["session"] for s in golden], [s["session"] for s in fresh]
    if g_names != f_names:
        return f"the sessions differ: golden {g_names} fresh {f_names}"
    for g, f in zip(golden, fresh):
        name = g["session"]
        for i, (gc, fc) in enumerate(zip(g["calls"], f["calls"])):
            for field in FIELDS:
                if gc.get(field) != fc.get(field):
                    return (f"session {name!r}, call #{i} ({gc['tier']} {gc['schema']}), field {field!r}:\n"
                            f"{_short_diff(gc.get(field), fc.get(field))}")
        if len(g["calls"]) != len(f["calls"]):
            n = min(len(g["calls"]), len(f["calls"]))
            extra = (f["calls"] if len(f["calls"]) > n else g["calls"])[n]
            side = "fresh run" if len(f["calls"]) > n else "golden"
            return (f"session {name!r}: golden has {len(g['calls'])} calls, fresh run {len(f['calls'])}; "
                    f"call #{n} exists only in the {side}: {extra['tier']} {extra['schema']}")
    return None


def test_trace_equals_golden():
    fresh = fresh_trace()
    if os.environ.get("VALIDATION_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(scripted.trace_json(json.loads(json.dumps(fresh))), encoding="utf-8")
        pytest.skip(f"golden rewritten: {GOLDEN} ({sum(len(s['calls']) for s in fresh)} calls)")
    assert GOLDEN.exists(), f"no golden trace at {GOLDEN}; record one with VALIDATION_UPDATE_GOLDEN=1"
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    diff = first_difference(golden, fresh)
    assert diff is None, "model calls differ from the golden trace. First difference:\n" + diff


def test_the_trace_is_deterministic_within_one_process():
    """Two runs in one process are identical, so a difference from the golden
    file is the code's and not the harness's."""
    first, second = fresh_trace(), fresh_trace()
    diff = first_difference(first, second)
    assert diff is None, "two runs of the same sessions differ. First difference:\n" + diff


def test_every_model_call_site_is_reached():
    """The sessions reach every `.structured(` call in assistant/."""
    _, sites = scripted.run_all()
    hit, miss = scripted.coverage(sites)
    assert not miss, f"model call sites no session reaches: {miss}"
