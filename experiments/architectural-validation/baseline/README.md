# Baseline: three features on the code as it stands

What it costs to add three features to the assistant before any
architectural refactoring. Each feature was implemented on a copy of the
current code in the most direct way that really works, with no new
abstraction, registry or plug-in mechanism, and the changes were then
measured per feature.

- Base: the code as it was before the refactoring (the study version), in the development repository.
- Date: 2026-11-15.
- Result: [`baseline_measures.md`](baseline_measures.md) (tables), [`baseline_measures.json`](baseline_measures.json) (the same, for scripts).

| File | What it is |
|---|---|
| `baseline_measures.md`, `baseline_measures.json` | the measurement: per feature, new files and existing files changed, with the reason for each |
| `C1.patch`, `P1.patch`, `A1.patch` | the three changes, `diff -ruN` between consecutive snapshots; they apply in this order |
| `measure.py` | the script that produced all of the above (standard library only) |
| `README.md` | this file |

## Summary

Non-blank lines; a changed line counts once as removed and once as added.

| Feature | Existing files changed | Lines added | Lines removed | New files | New lines |
|---|---:|---:|---:|---:|---:|
| C1 Checklist capability | 13 | 61 | 18 | 4 | 371 |
| P1 Time-window policy | 3 | 106 | 5 | 2 | 190 |
| A1 Table view | 2 | 66 | 2 | 2 | 203 |

No existing test file had to change for any feature; every existing-file
change is production code.

## How the baseline was produced

1. Two copies of the code, `orig/` and `work/`, outside the repository
   (a scratch folder). Each holds `services/assistant` (without
   `validation/`, caches; `pyproject.toml` and `docker-compose.yml` as they
   are at the base commit, since the working copies had been edited) and
   `apps/proninv` limited to `src/`, `ui/`, `tests/`, `scripts/check-ui.sh`,
   `Cargo.toml`, `Cargo.lock`, `build.rs`, `tauri.conf.json`,
   `capabilities/`, `Info.plist`, `entitlements.plist`. `orig/` was never
   edited.
2. The features were implemented in `work/` one after the other, and
   `work/` was copied to a snapshot after each: `after_C1/`, `after_P1/`,
   `after_A1/`. So every change belongs to exactly one feature:
   `orig -> after_C1` is C1, `after_C1 -> after_P1` is P1,
   `after_P1 -> after_A1` is A1.
3. `measure.py` compared the consecutive snapshots and wrote the tables
   and the patches.

The repository itself was not touched, apart from this folder.

## The three features, as implemented

### C1 Checklist capability

A fifth skill, `checklist`: a title and items, each a text and a done flag.

- Backend: `action/skills/checklist.py` (`Checklist`, `ChecklistItem`,
  `ChecklistSkill`), registered in `default_registry()`. Then every place
  that knows the skills by name: the Request reader's `Literal` and prompt,
  the proactive reader's `Literal` and prompt, the Skill router's verb
  table, the cue words of the no-verdict fallback, slot filling's
  placeholder table, prompt rules 3 and 16, and its checks (an empty
  `items` goes back to the model; the off-topic check reads the items), the
  card reviser's prompt, the study log's card text and the experimenter's
  live view.
- App: `src/skills/reminders.rs`, a host skill for the `Checklist`
  component: one reminder per approved item in Reminders.app through
  AppleScript, in the list the title names (created when missing) or the
  default list; a ticked item is saved as completed. The script returns how
  many reminders it made and the skill compares that with the number asked
  for. Registered in `skills/mod.rs`.
- UI: `ui/card.js` shows the title and the items in the banner and in the
  window, and the window's form has one row per item (tick box and text).
  Adding and removing rows was not required and is not built (a row whose
  text is emptied is dropped).

Decisions worth knowing when comparing with the refactored version:

- The checklist is the first schema that nests a model. Most of the
  changes outside the "list of skills" places come from code that assumed a
  field is a flat value or a list of strings (`card.js` summary, form and
  reader; the study log; the wizard page; slot filling's checks).
- Changes that were considered and left out because the feature works
  without them: the one-line description of the card on screen given to
  the Request reader on a Regenerate (`app._card_line` shows a checklist's
  title, not its items), the proactive loop's cue regex, and the key-only
  press of the study (`_screen_wants`).

### P1 Time-window policy

Unasked cards (an intent with `user_initiated == False`) only inside daily
hours, `ASSISTANT_UNASKED_HOURS=09:00-18:00` (a window may cross midnight;
empty means no hours; a malformed value stops the start).

- `pipeline/pause_gate.py`: `daily_hours()` parses the value; `PauseGate`
  takes `hours` and an injectable wall clock `now`, and `is_open()` is false
  for an unasked intent outside the hours. What the person asked for
  passes.
- `pipeline/surface_queue.py`: a card that waits because of the hours does
  not expire, gets its lifetime back when it is shown (in place, so the
  confirm gate's copy of a draft is valid too), and can be found by a press
  (`held_for_hours`, with the existing `release`). Showing it is a
  promotion in the queue: no model call and no memory search.
- `app.py`: the variable and the clock are read in `create_app()`
  (`unasked_hours`, `local_now` for tests), on the user's time zone
  (`ASSISTANT_TIMEZONE`); a key press with nothing typed while a card is
  kept back brings the oldest kept card up (`_press_held`) without
  listening and without any call.
- `ENV_EXAMPLE_ADDITIONS.txt` holds the lines for the repository's
  `.env.example`, which is outside the copy. The patch creates this file at
  the repository root; move its lines into `.env.example` and delete it.

### A1 Table view

A second view in the main window, "Table": the live draft as field / value
rows with editable values and Approve / Reject.

- `ui/table_view.js`: a pure module (no DOM, no bridge): the rows of a
  content object, the table's HTML, how a cell is read back, the edited
  content and the overrides to send. The rows come from the shape of the
  content, not from the component's name, so all five capabilities render;
  a list of objects (the checklist's items) becomes one row per value in
  each object.
- `ui/index.html`: the nav button, the section and its style, the script
  tag and the wiring. The decision goes through `invoke('execute', …)`,
  the same Tauri command the card uses (`src/press.rs`), so the backend
  decision path is the same (`POST /confirm`, then the host skill).
- `scripts/check-ui.sh`: the new module is added to the syntax check.
- No Rust change: a view in the main window needs no registration in the
  app; the files under `ui/` are bundled as they are.

Limits: an event's start and end are edited as their ISO text (the card's
date helpers are private to `card.js`); an empty list is edited as a list of
words, so items cannot be added to an empty checklist here; the fields a
host skill still needs but the content lacks are not added as rows (the
host's check reports them when Approve is pressed).

## What was verified, and how

| What | Command | Result |
|---|---|---|
| Python, base | `cd orig/services/assistant && COMPOSE_PROJECT_NAME=valb0 docker compose run --rm assistant-test python -m pytest -q` | 556 passed |
| Python, after C1 | same, in `work/` | 570 passed (14 new) |
| Python, after P1 and after A1 | same, in `work/` | 589 passed (19 new) |
| UI, base | `cd orig/apps/proninv && bash scripts/check-ui.sh` | 18 passed |
| UI, after A1 | same, in `work/` | 34 passed (6 for C1, 10 for A1); every page script parses |
| Rust host skills | a scratch crate that includes `src/skills/mod.rs` by `#[path]`, `cargo test --offline` | 22 passed (6 new, `reminders.rs`) |
| Table view wiring | the wiring block of `index.html` run verbatim in headless Chrome against a stubbed bridge | 7 rows for a checklist; an edit sent to `execute` as `overrides.items`; the table cleared after the decision |
| Patches | applied in order to `git archive` of the base commit | clean; the result is byte-identical to `after_A1/` |

Not verified:

- `cargo test --lib` of the whole app does not run in a bare copy:
  `tauri-build` stops at `resource path binaries/screenpipe-aarch64-apple-darwin
  doesn't exist` (the bundle's binaries and icons are not in the copy). The
  only Rust changed is the skills module, which was compiled and tested on
  its own as above; `press.rs` and `lib.rs` are unchanged.
- No AppleScript was run. The Reminders script was checked as text (the
  tests) and through the dry-run switch `PRONINV_SKILLS_DRY_RUN`; it has not
  been executed against Reminders.app.
- No real model was called: the checklist prompt additions are untested
  against a model (the unit tests script the model, as everywhere else).
- The app was not built or run; the banner and the window were tested
  through their JavaScript, not on screen.

The scratch crate for the Rust check is two files:

```toml
# Cargo.toml
[package]
name = "skills-check"
version = "0.0.0"
edition = "2021"
[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

```rust
// src/lib.rs
#![allow(dead_code)]
#[path = "<repo>/apps/proninv/src/skills/mod.rs"]
mod skills;
```

## Outside the copy, so not in the patches or the counts

A real change to the development repository would also need these; they
are the same for the baseline and for any refactored version unless the
refactoring changes them, so they are listed, not measured (the design
documents, the exported prompts and the READMEs they name are not part of
this repository):

- `docs/architecture/services/assistant.md`: a row for
  `action/skills/checklist.py` (`tests/test_architecture_map.py` requires a
  row per module), and the changed behaviour of `pause_gate.py` and
  `surface_queue.py`.
- `prompts/`: regenerate with `scripts/export-prompts.py` (four prompts
  changed: request reader, proactive reader, slot filling, card reviser).
- `.env.example`: the lines of `ENV_EXAMPLE_ADDITIONS.txt`.
- `apps/proninv/README.md` and the service README, if they list the skills
  or the views.

## How to re-apply it to the base commit

From the repository root, on a checkout of the base commit:

```sh
B=experiments/architectural-validation/baseline
patch -p1 < $B/C1.patch
patch -p1 < $B/P1.patch
patch -p1 < $B/A1.patch
```

The patches are cumulative and must be applied in this order (P1 edits
`app.py` after C1 did). Each can be checked first with `patch -p1 --dry-run`.
`P1.patch` creates `ENV_EXAMPLE_ADDITIONS.txt` at the root (see above).

Then the tests:

```sh
cd services/assistant && COMPOSE_PROJECT_NAME=valb0 docker compose run --rm assistant-test python -m pytest -q   # 589 passed
cd apps/proninv && bash scripts/check-ui.sh                                                                      # 34 passed
cd apps/proninv && cargo test --lib                                                                              # needs the full app checkout (binaries, icons)
```

## How to measure again

`measure.py` needs the four snapshots side by side. To rebuild them from the
base commit and the patches (`BASE_COMMIT` is the `git_head_at_freeze` field of
`../freeze/core-manifest.json`; it names a commit of the development
repository, so this cannot be run in this one):

```sh
B=$PWD/experiments/architectural-validation/baseline
T=$(mktemp -d)
mkdir $T/orig && git archive "$BASE_COMMIT" services/assistant apps/proninv | tar -x -C $T/orig
cp -R $T/orig $T/after_C1 && (cd $T/after_C1 && patch -p1 -s < $B/C1.patch)
cp -R $T/after_C1 $T/after_P1 && (cd $T/after_P1 && patch -p1 -s < $B/P1.patch)
cp -R $T/after_P1 $T/after_A1 && (cd $T/after_A1 && patch -p1 -s < $B/A1.patch)
python3 $B/measure.py --root $T --out $T/out
```

The counts do not depend on which unchanged files the snapshots hold. The
reason given for each changed file is a table in `measure.py` (`REASONS`),
written by hand; the script stops if a changed file has no reason, so the
same script can measure a refactored version once its own reasons are
filled in.

## What was awkward in the current structure

- The set of skills is written down in eight backend files and two app
  files, in four forms: constructor calls, two `Literal` types,
  two prompt lists, and tables keyed by skill or component name (verbs,
  cue words, placeholders, banner fields, button labels). Nothing fails
  when one is missed: a skill absent from the reader's `Literal` makes the
  whole reading invalid, absent from the verb table it costs a model call,
  absent from `card.js` it renders as `[object Object]`.
- `base.py` says "adding a skill means adding a module here and
  registering it; nothing in the pipeline changes". That held for a flat
  schema only: 13 existing files changed.
- The same field-walking logic exists five times (card summary, card form,
  study log, wizard page, card reviser's description), each assuming flat
  values.
- A typed request with a colon loses its first clause in the no-verdict
  fallback: `app._person_lines` reads "make a checklist for the release:" as
  a speaker label. Left as it is (not part of the feature); the fallback
  test uses a request without a colon.
- The policy for unasked cards has no place of its own. "May this be shown
  now" lives in the Pause gate, "does it still exist" in the queue's expiry,
  and "what does a press do" in `app.py`; the hours needed a change in all
  three, and the gate now holds three unrelated reasons to wait.
- A card's lifetime is fixed when it is composed, so holding a card for
  longer than its lifetime needed a flag on the queue entry and a renewal
  at promotion, mutating the card in place because the confirm gate keeps
  its own reference to the same object.
- `create_app()` is one 1900-line closure: the gate, the queues and the
  press are reachable only from inside it, so a test of the policy goes
  through the whole app.
- A view of the desktop app is not a unit: its markup, style and wiring are
  inline in `index.html`, the card's helpers (labels, date conversion) are
  private to `card.js`, and `check-ui.sh` lists modules by name. The table
  view could reuse nothing of the card but the `execute` command.
