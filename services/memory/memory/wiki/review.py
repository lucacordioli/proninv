"""**Review** -- the gist's ingest step two, "discusses key takeaways
with you", as a seam rather than a chat.

    "I like to ingest sources one at a time and stay involved -- I read
     the summaries, check the updates, and guide the LLM on what to
     emphasize. But you could also batch-ingest many sources at once
     with less supervision."

Ingest is split in two. `propose()` reads the source and comes back with
its **takeaways**: the summary the model wrote, and the pages it wants to
touch (which of them exist, which would be new). A **reviewer** sees
that, and may drop a page, add one, or attach an emphasis note. Then
`commit()` does the rewrites, with the note in every rewrite prompt.

The default reviewer approves everything, so a corpus run is unchanged
and costs nothing extra -- that is the batch mode the gist permits.
`cli_reviewer` is the interactive version for a manual run: it prints
the takeaways and reads one line of instructions. Whatever the reviewer
changed is written into the ingest log entry, so the editorial decision
is on record next to the model's.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Callable, Optional
from uuid import UUID

from .fold import RoutedPage
from .page import KINDS, Kind


@dataclass
class Takeaways:
    """What the model proposes to do with one source, before it does it."""

    episode_id: UUID
    label: str
    summary: str
    pages: list[RoutedPage]
    existing: set[str] = field(default_factory=set)   # subjects (lower-cased) that already have a page
    emphasis: str = ""                                  # the reviewer's note, shown on every rewrite
    dropped: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)

    def drop(self, subject: str) -> None:
        key = subject.strip().lower()
        before = len(self.pages)
        self.pages = [p for p in self.pages if p.subject.lower() != key]
        if len(self.pages) < before:
            self.dropped.append(subject.strip())

    def add(self, subject: str, kind: Kind = "concept") -> None:
        subject = " ".join(subject.split())
        if not subject or any(p.subject.lower() == subject.lower() for p in self.pages):
            return
        self.pages.append(RoutedPage(subject=subject, kind=kind if kind in KINDS else "concept"))
        self.added.append(subject)

    def emphasise(self, note: str) -> None:
        self.emphasis = note.strip()

    @property
    def changed(self) -> bool:
        return bool(self.dropped or self.added or self.emphasis)

    def describe_changes(self) -> str:
        parts = []
        if self.dropped:
            parts.append("dropped " + ", ".join(f"`{s}`" for s in self.dropped))
        if self.added:
            parts.append("added " + ", ".join(f"`{s}`" for s in self.added))
        if self.emphasis:
            parts.append(f'emphasis: "{self.emphasis}"')
        return "; ".join(parts)

    def render(self) -> str:
        lines = [f"# {self.label}", "", self.summary or "(no summary)", "", "Pages this source would update:"]
        for page in self.pages:
            flag = "" if page.subject.lower() in self.existing else "  (new)"
            lines.append(f"  - {page.subject} ({page.kind}){flag}")
        if not self.pages:
            lines.append("  (none -- the model found nothing worth recording)")
        return "\n".join(lines)


Reviewer = Callable[[Takeaways], Optional[Takeaways]]
"""Given the takeaways, return them (edited or not) to commit, or `None`
to skip this source entirely."""


def approve_all(takeaways: Takeaways) -> Takeaways:
    """Batch mode: the gist's "less supervision". The default."""
    return takeaways


def cli_reviewer(takeaways: Takeaways, stdin=None, stdout=None) -> Optional[Takeaways]:
    """Interactive mode: print the takeaways, read one line.

        <enter>            approve as proposed
        - subject          drop a page
        + subject [kind]   add a page
        ! note             emphasis for the rewrites
        skip               file the source page, touch no other page

    Several instructions can be given on one line separated by `;`.
    """
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    print(takeaways.render(), file=stdout)
    print("review> ", end="", file=stdout, flush=True)
    line = stdin.readline().strip()
    if line.lower() == "skip":
        return None
    for instruction in (part.strip() for part in line.split(";")):
        if not instruction:
            continue
        if instruction.startswith("-"):
            takeaways.drop(instruction[1:])
        elif instruction.startswith("+"):
            words = instruction[1:].split()
            if words and words[-1] in KINDS:
                takeaways.add(" ".join(words[:-1]), words[-1])  # type: ignore[arg-type]
            else:
                takeaways.add(" ".join(words))
        elif instruction.startswith("!"):
            takeaways.emphasise(instruction[1:])
    return takeaways
