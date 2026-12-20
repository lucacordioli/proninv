"""`BUILD.json` -- what a run directory was built from, so two backends'
numbers can be shown to rest on the same input.

The three claim stores are supposed to receive the identical claim set
(one extractor, one cache); the harness assumed it. `fingerprint()`
hashes what the store actually holds -- every unit, active or
superseded, as (subject, text, meeting, turns) -- and `write()` puts the
hash beside the models, the cache salt, the split and the episode count.
Two claim stores built from the same input print the same
`claims_hash`; a different one means the input differed and the
comparison is void. The wiki's hash is over its pages: not comparable
to the claim stores' (different units), but stable across identical
builds and different across salts, which is what `MEMORY_LLM_CACHE_SALT`
builds are checked with.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from memory.config import MemoryConfig


def _units(store) -> list[tuple]:
    if hasattr(store, "_all_pages"):                                   # the wiki: pages are the units
        return sorted((p.subject, p.body, "", -1, -1) for p in store._all_pages())  # noqa: SLF001
    claims = store.search("", {"include_superseded": True, "k": 10**9})
    # Whitespace-normalised: a claim file strips the body it reads back,
    # sqlite keeps the draft verbatim, and 18 drafts on the test split
    # began with a space -- the same claims hashed differently per store.
    return sorted(((c.subject or "").strip(), " ".join(c.text.split()), c.meeting_id or "",
                   c.turn_start if c.turn_start is not None else -1,
                   c.turn_end if c.turn_end is not None else -1) for c in claims)


def fingerprint(store) -> tuple[str, int]:
    units = _units(store)
    digest = hashlib.sha256(json.dumps(units, ensure_ascii=False).encode()).hexdigest()[:16]
    return digest, len(units)


def write(config: MemoryConfig, store, episodes: int, extra: dict | None = None) -> dict:
    digest, n = fingerprint(store)
    record = {
        "store": config.store, "dataset": config.dataset, "segmenter": config.segmenter,
        "split": os.environ.get("MEMORY_QMSUM_SPLIT", "test"), "meetings": os.environ.get("MEMORY_QMSUM_MEETING", ""),
        "queries": os.environ.get("MEMORY_QMSUM_QUERIES", "specific"),
        "episodes": episodes, "units": n, "claims_hash": digest,
        "model": os.environ.get("MEMORY_LLM_MODEL", ""), "wiki_model": os.environ.get("MEMORY_WIKI_MODEL", ""),
        "cache_salt": os.environ.get("MEMORY_LLM_CACHE_SALT", ""),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    path = Path(config.data_dir) / "BUILD.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def line(record: dict) -> str:
    return (f"build: units={record['units']} claims_hash={record['claims_hash']} episodes={record['episodes']} "
            f"salt={record['cache_salt'] or '-'} -> {record['store']}/BUILD.json")
