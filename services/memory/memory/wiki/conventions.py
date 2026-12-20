"""`conventions.md` -- the gist's **third layer**, the schema.

    "A schema document (e.g. CLAUDE.md) ... defines wiki structure,
     naming conventions, and operational workflows. Evolves
     collaboratively between user and LLM."

Before this file existed the store *claimed* AGENTS.md and
architecture.md were its schema, but the model never read either -- all
of its behaviour was three hard-coded prompts. That is not a schema, it
is a prompt. The schema layer only exists if the model is given it on
every call and a human can change it without touching code.

So: `conventions.md` lives at the wiki root, is seeded from
`DEFAULT_CONVENTIONS` the first time a wiki is opened, and its current
text is appended to every ingest, query and lint prompt. Edit the file
and the next call obeys the edit. Nothing here is parsed by code -- it is
read by the model, exactly as the gist describes.
"""

from __future__ import annotations

import os
from pathlib import Path

FILENAME = "conventions.md"

DEFAULT_CONVENTIONS = """\
# Conventions

This wiki is built from meeting transcripts about an ongoing project. It
is maintained by a language model; a person edits this file to steer it.

## Page kinds

- **entity** — a person, team, tool, system, document or place.
  One page per real thing; "the PM" and "project manager" are one page.
- **concept** — a topic, decision, plan, requirement, risk or open
  question. One page per genuine subject, not per sentence.
- **analysis** — a synthesised answer to a question, filed so the work
  is not lost. Written by the query path, never by ingest.

## Naming

- Subjects are short descriptive phrases (3–6 words), lower case, no
  trailing punctuation: `the friday deploy window`, `remote control
  design`, `the industrial designer`.
- Reuse an existing subject exactly as written whenever one fits.
  Create a new page only when the wiki has no page for the thing.

## What a page says

- A page states what is **currently true** about its subject. When a
  newer source changes something, say the new thing — and keep exactly
  one short line noting what the earlier source said, marked as
  superseded, so a reader sees the conflict. The full earlier wording is
  in `log.md`. A page written for the first time has nothing to
  supersede: never write such a line on a new page.
- Write only what the sources support. No speculation, no filler.
- A few plain sentences, or a short list where that reads better. Never
  paste transcript wording; say what it means.
- Sources name who said each line (`[12] Professor C: ...`). When a
  person took a position, asked for something, or committed to
  something, say **who** — "Professor C wants the consent form signed
  first" — so a reader can answer "what did C think about X". A person
  who takes positions gets an entity page.
- Link to another page only when it exists in the index or this source
  introduces it. A link to a page that does not exist is a defect.

## Two special pages

- `overview.md` — what this wiki covers: the project, the people, the
  main topics, and where to look. A map for a newcomer: the pages,
  grouped, one line each. Never a chronicle of events, never a
  superseded line.
- `synthesis.md` — what the wiki currently concludes: the decisions in
  force, the state of the work, who owns what, the open questions.
  Rewritten as a whole after every source — the current position, not a
  list of "new source notes" appended one under the other.

## How this wiki is operated

- Sources are closed transcript episodes from a corpus or from live
  capture. Each one is first **proposed** (its summary and the pages it
  would update), then **committed**. In batch mode the proposal is
  approved automatically; in review mode a person reads it and may drop
  a page, add one, or say what to emphasise before the pages are
  rewritten. Whatever the reviewer changed is written into the ingest
  log entry.
- After the fact, a reviewer reads: the source pages under `sources/`,
  the `supersede` entries in `log.md` (each quotes the wording it
  replaced), `synthesis.md`, and the lint report.
- Every source gets a summary page, is routed to at most fifteen pages,
  and is logged. A model call that fails is logged as `FAILED`, never
  as "nothing to record".
- Change this file, not the code, when the wiki should behave
  differently.

## What is worth recording

Decisions, commitments, assignments, deadlines, preferences, requirements,
disagreements, positions people took, and facts about people and things.
Not pleasantries, not process chatter, not the order in which people
spoke.
"""


def path_for(root: Path) -> Path:
    return root / FILENAME


def seed_text() -> str:
    """What a new wiki's conventions.md starts as. `MEMORY_WIKI_CONVENTIONS`
    picks it: empty for the meeting default above, `lecture` for the course
    variant shipped next to this file (conventions-lecture.md: one page per
    topic taught, not per fact), or a path to a file of your own. Read only
    when the file is seeded; afterwards the wiki's own copy is the schema."""
    choice = (os.environ.get("MEMORY_WIKI_CONVENTIONS") or "").strip()
    if not choice:
        return DEFAULT_CONVENTIONS
    if "/" not in choice and "\\" not in choice:
        candidate = Path(__file__).with_name(f"conventions-{choice}.md")
        if candidate.exists():
            return candidate.read_text()
        shipped = sorted(p.name[len("conventions-"):-3] for p in Path(__file__).parent.glob("conventions-*.md"))
        raise FileNotFoundError(
            f"MEMORY_WIKI_CONVENTIONS={choice!r}: no {candidate.name} next to {Path(__file__).name} "
            f"(shipped variants: {shipped or 'none -- the package was built without its wiki/*.md data files'}); "
            "give a path to a conventions file, or leave it empty for the meeting default"
        )
    return Path(choice).read_text()


def ensure(root: Path) -> str:
    """Seed the file if missing; return its current text either way."""
    path = path_for(root)
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(seed_text())
    return path.read_text()
