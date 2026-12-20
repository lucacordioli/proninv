# Second instantiation: scenarios and acceptance criteria

Written on 2026-12-07, before any code of `services/web-assistant/` existed.
The question: do the architectural model's shared responsibilities, its three
extension points and its candidate lifecycle contract hold in a second domain,
without changing the core that was frozen for the first one
(`experiments/architectural-validation/freeze/core-manifest.json`)?

## The second domain

An assistant inside the browser, for tasks on a web site. Fixture: a small
trip-booking site served inside the test container (trip list, trip page,
booking form, cancellation policy). Nothing reaches a real network; the model
is scripted.

| Model element | ProNInv | Web instance |
|---|---|---|
| Observation | a turn of speech, a line of screen text | a page as loaded or changed: its regions, its form, its URL |
| Personal memory | wiki pages | the person's profile (name, email, passport) |
| Evidence and its version | a memory claim and its version | a page region or profile entry and the hash of its text |
| Informational candidate | an answer from memory | an answer from visited pages, linked to the region |
| Operational candidate | a mail draft, an event, a note | a filled form, a navigation of several steps |
| Host that executes | AppleScript on the Mac | a script in the page |
| Interfaces | banner and main window | in-page overlay and side panel |
| Initiative signals | pause in the talk, call playing | typing in a field, page settled |

## What counts as the core

The frozen core of the first validation, unchanged: `services/assistant/assistant/`
(of which the web instance may import the lifecycle ledger, the queue, the
initiative policies, the capability registry, the confirm gate, execution, the
shared models and the extension API), `apps/proninv/ui/` minus `adapters/`, and
the contract suites. A change to any of these files is an *escape*: it is
recorded with the scenario that needed it. The check is
`experiments/architectural-validation/tools/manifest.py verify`.

The web instance may not import `assistant.app` (ProNInv's own assembly), nor
anything of its recall and action heads beyond the proposal, the card, the
confirm gate, execution and the capability registry.

## Scenarios

Each criterion is observable behaviour: candidate identifiers and revisions,
model calls, what was executed in the page.

### Capabilities (what)

- **W-C1 Answer from visited pages.** After visiting the cancellation policy,
  the person asks "can I cancel for free?". *Criterion:* a card with the answer
  and the region it came from (`/policy#cancellation`); when that region's text
  changes, the card is marked stale the next time it is read.
- **W-C2 Fill a form.** On the booking form the assistant prepares the fields
  from the profile; approval fills and submits the form in the page.
  *Criterion:* the submitted values are those of the approved revision; one
  submission per approval; a value the evidence does not hold is left blank and
  marked; a failed submission is recorded as failed and not retried.
- **W-C3 Navigate in several steps.** "Book the Lisbon trip" from the home
  page: open the trip, open its booking form. *Criterion:* after approval the
  page ends on the booking form of that trip; if the page a later step rests on
  changed after approval, the run stops there and the outcome is failed.

### Initiative policies (when)

- **W-P1 While typing.** *Criterion:* an unasked card prepared while the person
  types in a field is not shown; it appears when the typing stops, with the same
  candidate id and revision and no model call; a requested card is shown at
  once, typing or not.
- **W-P2 Page settled.** *Criterion:* an unasked card is held until the page
  has not changed for a configured time, then shown as prepared.
- **W-P3 Time window, unmodified.** ProNInv's `extensions/time_window.py` is
  loaded as it is. *Criterion:* it holds and releases an unasked web card by the
  hour, with no edit to the file.

### Presentation (how)

- **W-A1, W-A2 Two interfaces.** The in-page overlay and the side panel show
  the same candidate. *Criterion:* an edit in one is the next revision in the
  other; an approval from one that names a revision the other has since edited
  executes nothing; both approving at once produce one submission.
- **W-A3 A web view.** A view that shows a form proposal as the page's fields
  (each target field outlined in the page). *Criterion:* it registers through
  the card's view registry and decides only through the card's decision path.

### Initiative configurations

Ask (typed in the side panel), Press (a key, nothing typed) and Proactive (the
assistant offers unasked) reach the same construction: *criterion:* the three
produce a candidate of the same capability and content for the same page.

## What is measured

1. **Core files changed** by the whole instance (target: none; every escape
   attributed to its scenario).
2. **Lifecycle rules I1 to I7**, `services/assistant/validation/lifecycle/rules.py`
   and the generated sequences of `test_lifecycle_machine.py`, unchanged, on a
   driver of the web instance (`--sut=web`); two interfaces approving at once,
   200 trials.
3. **Contract suites** of the first validation, unmodified, on the web
   capabilities and policies.
4. **Size** of the instance by responsibility and extension point, and the core
   modules it reuses.
5. **Misfits**: every place where the model, a contract or a core module
   assumed ProNInv's domain. Reported whether or not it needed a core change.

## Expected misfits (written before the code, to be confirmed or not)

- The shared `Situation` and the core signals name speech (`recent_transcript`,
  `quiet_seconds`).
- The ledger compares evidence when a candidate is presented and when it is
  approved; an action of several steps keeps running after that.
- An execution outcome is done, failed or unknown; a navigation can stop
  half-way.
- The card's view code reaches its host through the desktop shell's bridge.
