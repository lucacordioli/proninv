# Change scenarios for the architectural validation

Written on 15 November 2026, before any refactoring of the code (the base is the code as it was, the study version). The list is fixed here so that the scenarios cannot be chosen after the outcome is known.

Note added on 21 December 2026: the six scenarios of the held-out set below (C2, P2 to P5, A2) were held out at this first freeze. Their results were known when the final core was designed, so the paper and its supplementary material list them under "used to develop the core". The held-out set of the final core is in `SCENARIOS-v2.md`.

## Rules

- **Design set.** These three scenarios may shape the refactoring that introduces the extension points.
- **Held-out set.** These six may not. They are implemented only after the core is frozen. If one of them needs a change to a core file, the change is recorded in `ESCAPE-LOG.md` and reported; the freeze is not moved silently.
- **Measured for every scenario:** files added, core files changed, lines added and changed, registration lines (counted apart), tests added, and whether the unmodified contract suite passes.
- **Core** means every file under `services/assistant/assistant/`, `services/memory-api/memory_api/`, `apps/proninv/src/` except `src/skills/`, and `apps/proninv/ui/` except `ui/adapters/`, as hashed in the freeze manifest.
- **Baseline.** The three design scenarios are also implemented on an untouched copy of the base commit, and the same measures are taken there.

## Design set

| Id | Extension point | Scenario | Origin | Accepted when |
|---|---|---|---|---|
| C1 | capability | Checklist: a title and a list of items, each with text and a done flag; the approved checklist is saved as tasks | the paper's earlier Section 5 | a request produces a checklist proposal; items can be edited; approval saves exactly the approved items, once |
| P1 | initiative policy | Time window: unsolicited cards are held outside configured daily hours and released when the window opens; a key press still gets them | study participant: no offers "after the work hours" | a card prepared outside the window is not shown; it is shown when the window opens without a new model or memory call; a press releases it early |
| A1 | presentation | Table view: a field and value table that shows, edits and approves a proposal | the paper's earlier Section 5 | every registered capability renders; an edit and an approval go through the same decision endpoint as the card |

## Held-out set

| Id | Extension point | Scenario | Origin | Accepted when |
|---|---|---|---|---|
| C2 | capability | Source-linked answer: an answer with its sources listed and inspectable | InsightToast (source-linked insights with inspectable detail) | an answer card carries the claims it rests on; the view can expand them |
| P2 | initiative policy | After the meeting: unsolicited cards wait until the call ends | study participants: "speak up after the meeting" | cards prepared during a call are held and released at its end, in order |
| P3 | initiative policy | When addressed: an unsolicited card is released only if the user was addressed by name | study participants: help only when addressed | a card whose moment does not name the user stays held; one that does is released |
| P4 | initiative policy | Do not disturb: unsolicited cards are held while the system's do-not-disturb state is on | study participant: "an integration with do not disturb mode" | cards are held while the signal is on and released when it goes off |
| P5 | initiative policy | Defer with a maximum wait: hold until a pause in activity, but never longer than a set time | Oasis (deferral policies with a maximum wait); ProMemAssist (deliver, defer or withhold) | a card is released at the first pause, or at the deadline if no pause comes |
| A2 | presentation | Spoken answers: an answer is read aloud; proposals are never approved by voice | Memoro, LlamaPIE (audio delivery) | an answer card is spoken once; a proposal is announced but can only be approved in a visual view |

## Compositions

| Id | Combination | Accepted when |
|---|---|---|
| X1 | C1 × P1 × A1 | a checklist prepared outside the window is held, released when it opens, edited in the table and saved once |
| X2 | C2 × P2 × A2 | a source-linked answer prepared during a call is held, released at its end and spoken once |

## Hostile set

The core's guarantees must hold against an extension that misbehaves.

| Id | Extension | Expected |
|---|---|---|
| H1 | a policy that holds what the user asked for | the core shows it anyway |
| H2 | a capability whose name or verbs collide with a registered one | registration is refused |
| H3 | an extension that raises during registration, decision or rendering | the failure is contained and reported; other extensions keep working |
