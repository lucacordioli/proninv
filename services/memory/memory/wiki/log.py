"""`log.md` -- the wiki's append-only record of what happened and when.

One of the two special files the pattern names. The gist's format:

    ## [2026-04-02] ingest | Article Title

with "a consistent prefix so it stays parseable" --
`grep "^## \\[" log.md | tail -5` works.

It matters more here than in a document wiki. The three flat backends
keep every claim forever, so history is the store. A wiki folds claims
into pages, so a page shows *current* state and the history has to live
somewhere -- here, and in git. Every rewrite that changed a page's body
is recorded as a `supersede` entry carrying the previous body, which is
what keeps the representation auditable rather than lossy. (An earlier
version declared the `supersede` operation and never emitted it.)

Operations:

    ingest      one episode folded in; lists the pages it touched
    supersede   one page's body replaced; carries the old body
    query       one question answered; lists the pages cited
    lint        one lint pass; counts findings by kind
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

Operation = Literal["ingest", "supersede", "query", "lint"]

HEADER = "# Wiki log\n\nAppend-only. Newest entries at the bottom.\n"
# Stripped from what the model is shown: the wall-clock date of a run
# is not context, and leaving it in would change every prompt -- and so
# every cache key -- from one day's rerun to the next.
_DATE_RE = re.compile(r"^## \[[^\]]*\] ")


def append(
    log_path: Path,
    operation: Operation,
    subject: str,
    detail: str = "",
    now: Optional[datetime] = None,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.write_text(HEADER)

    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    line = f"\n## [{stamp}] {operation} | {subject}"
    if detail:
        line += f"\n{detail}"
    with log_path.open("a") as f:
        f.write(line + "\n")


def quote(text: str) -> str:
    """A body as a markdown blockquote, so an old version sits in the log
    without being mistaken for a heading or a new entry."""
    return "\n".join(f"> {line}" if line else ">" for line in text.strip().splitlines()) or ">"


def recent(log_path: Path, n: int = 8) -> str:
    """The last `n` entries, headings only, newest last -- the gist's
    "helps the LLM understand what's been done recently". Shown to the
    model on routing and page selection. Headings only: a supersede
    entry carries a whole old body, which is history, not context.
    """
    heads = [_DATE_RE.sub("", e.splitlines()[0]) for e in read_entries(log_path)]
    return "\n".join(heads[-n:]) if heads else "(nothing yet)"


def read_entries(log_path: Path) -> list[str]:
    """Every logged operation, oldest first. Used by anything that needs
    the history a folded page no longer carries.
    """
    if not log_path.exists():
        return []
    return [f"## {chunk.strip()}" for chunk in log_path.read_text().split("\n## ")[1:]]
