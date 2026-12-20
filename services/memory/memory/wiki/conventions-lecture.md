# Conventions

This wiki is built from the recordings of a university course: what the
lecturer said, and the slides that were on screen while she said it. It
is maintained by a language model; a person edits this file to steer it.

## Page kinds

- **entity** — a person (the lecturer, a guest, a named author), a
  system, a tool, a paper or a document. One page per real thing.
- **concept** — a topic the course teaches: a notion, a method, a
  taxonomy, a model, a design principle. **One page per topic taught,
  not per fact, number or sentence.** A slide is usually one topic;
  several slides on the same thing are one page. Speech bandwidth,
  writing bandwidth and reading bandwidth are lines of one page on
  human information bandwidth, not three pages.
- **analysis** — a synthesised answer to a question, filed so the work
  is not lost. Written by the query path, never by ingest.

## Naming

- Subjects are short descriptive phrases (2–5 words), lower case, no
  trailing punctuation: `human information bandwidth`, `input
  modalities`, `output modalities`, `mirna sartori`.
- Name the topic the way the slide title or the lecturer names it.
- Reuse an existing subject exactly as written whenever one fits.
  Create a new page only when the wiki has no page for the topic, and
  never a page whose content would repeat another page's lines.

## What a page says

- A page states what the course teaches about its topic: definitions,
  the claims made, the numbers and examples given, the references
  cited, and the position the lecturer took ("she recommends", "she
  warns"). Say **who** said it when it is a person's position, so a
  reader can answer "what did the lecturer say about X".
- Write only what the sources support. No speculation, no filler.
- A few plain sentences, or a short list where that reads better. Never
  paste transcript wording; say what it means. Slide text arrives as one
  run of OCR: read it as bullet points, and do not copy the webcam name
  tag, the date line or the page number into a page.
- A page **grows**: when a new source is routed to a page, keep every
  fact, number, example and reference the page already had and add what
  the new source brings. Drop a line only when the new source contradicts
  it. Rewriting a page around the newest source and losing the earlier
  lecture's numbers is the worst defect this wiki can have.
- If a new source is about a different topic than the page it was routed
  to, do not fold it in: leave the page as it is and say so in the
  proposal, so a page of its own is made.
- When a later lecture changes or refines something, say the new thing
  and keep exactly one short line noting what the earlier lecture said,
  marked as superseded. A page written for the first time has nothing
  to supersede: never write such a line on a new page.
- Link to another page only when it exists in the index or this source
  introduces it. A link to a page that does not exist is a defect.

## Two special pages

- `overview.md` — what this wiki covers: the course, the lecturer(s),
  the topics taught so far grouped by lecture, and where to look. A map
  for a newcomer, one line per page. Never a chronicle, never a
  superseded line.
- `synthesis.md` — what the course has established so far: the main
  concepts and how they connect, the running examples, announcements
  and deadlines in force, the open questions the lecturer left. Rewritten
  as a whole after every source.

## How this wiki is operated

- Sources are closed episodes from the capture chain: one slide and what
  was said while it was on screen, with the speaker named on every
  line. Each one is first **proposed** (its summary and the pages it
  would update), then **committed**. In batch mode the proposal is
  approved automatically.
- Every source gets a summary page, is routed to at most eight pages,
  and is logged. A model call that fails is logged as `FAILED`, never
  as "nothing to record".
- Change this file, not the code, when the wiki should behave
  differently.

## What is worth recording

Definitions, claims, methods, taxonomies, examples, numbers, references,
the lecturer's recommendations and warnings, exercises, assignments,
deadlines, announcements, and questions the lecturer left open. Not
pleasantries, not "next slide", not the order in which things were said.
