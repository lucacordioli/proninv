# Architectural validation

> This file describes the first freeze (three extension points, seven
> lifecycle rules, nine extensions). The final core that the paper reports,
> with preparation and authorization policies, run-time initiative and the
> eighth rule, is described in [`SUMMARY-v2.md`](SUMMARY-v2.md) and follows
> the same method. The "code as it was" (the study version) lives in the
> development repository and is not part of this one: its patches and
> results are recorded here, and `WITH_B0=1` cannot be run.
> [`freeze/PUBLICATION.md`](freeze/PUBLICATION.md) says how the freeze relates
> to the published files.

What it costs to extend the assistant, and whether its lifecycle rules hold, measured on the code itself. Everything here runs in Docker and node with a scripted model: no network, no paid call.

## The question and the design

1. **Before.** On the code as it was (base commit in `freeze/core-manifest.json`), three extensions were implemented in place and their cost recorded (`baseline/`), and seven lifecycle rules were written as an executable test and run (`services/assistant/validation/lifecycle/`, results `b0_*`).
2. **Refactoring.** The code was given three extension points (capability, initiative policy, view) and one lifecycle ledger, with the behaviour of the existing system held fixed: its test files untouched and green, its model-call trace identical (`services/assistant/validation/trace/`), its card renderings byte-identical (`apps/proninv/tests/ui/card_golden.json`).
3. **Freeze.** The core was hashed (`freeze/core-manifest.json`, copy in `freeze/core-at-freeze.tar.gz`).
4. **After.** Nine extensions, two compositions and a hostile set were implemented on the frozen core under `extensions/PROTOCOL.md`. The scenarios and their acceptance criteria were fixed before the refactoring (`services/assistant/validation/SCENARIOS.md`): three could shape it (design set), six could not (held-out set). "Held-out" is meant against this first freeze only: three of the six needed a core change, and the final core (`SUMMARY-v2.md`) includes those changes, so against the final core all nine are development scenarios and the tables label the six "after first freeze". A core change an extension needed is an escape, recorded in `extensions/escapes/`.

## Run it

```sh
experiments/architectural-validation/run-all.sh
```

About 10 minutes. `WITH_ABLATION=1`, `WITH_LARGE=1` and `WITH_B0=1` add the longer runs (see the script's header). The tables are written to `tables/` (CSV, LaTeX, and `SUMMARY.md` with all of them) by `tools/tables.py`, which counts lines itself from the recorded files.

## What is where

| Path | What it is |
|---|---|
| `services/assistant/validation/SCENARIOS.md` | the scenarios, their origin and acceptance criteria, written before the refactoring |
| `baseline/` | the three design scenarios on the code before the refactoring: patches and measures |
| `freeze/` | the hash of every core file at the freeze, and a copy of those files |
| `tools/manifest.py` | `verify` lists the core files that differ from the freeze |
| `extensions/PROTOCOL.md` | the rules every extension followed |
| `extensions/<ID>.json` | one record per scenario: files, registration, tests, core changes, acceptance |
| `extensions/escapes/` | each core change made after the freeze, and why |
| `extensions/hostile.json` | the hostile cases: expected, observed, verdict |
| `services/assistant/extensions/` | the Python extensions (capabilities, policies) and their guide |
| `apps/proninv/ui/adapters/`, `apps/proninv/src/skills/` | the views and the host skills |
| `services/assistant/tests/contracts/`, `apps/proninv/tests/ui/contracts/` | the contract suites every extension passes unmodified, and the conformance checks |
| `services/assistant/validation/lifecycle/` | the lifecycle rules, the drivers of both code states, the results |
| `tables/` | the generated tables |

## How lines are counted

Non-blank lines. A changed line is one removed and one added. In a Rust file, everything from the first `#[cfg(test)]` on is test code. Registration lines are counted apart from an extension's own code.

## Limits

- One author implemented both the refactoring and the extensions, with the scenarios fixed beforehand; no outside developer has used the extension points.
- The desktop app was not built or run for this validation: Rust changes were read and their pure helpers compiled in a scratch crate; views run on a test DOM; host signals (call state, do-not-disturb) are posted by small scripts that were not run against the real system state.
- Extensions run in the assistant's process and in the app's page. The contracts catch mistakes; they do not confine hostile code (see the cases marked "not contained" in `extensions/hostile.json`).
- The lifecycle rules are checked by generated sequences, not proved, and lifecycle records do not survive a restart.
