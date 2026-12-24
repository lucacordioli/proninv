# Protocol for implementing an extension on the frozen core

Written at the freeze (15 November 2026), before any extension. Every extension follows it.

## The frozen core

The files hashed in `../freeze/core-manifest.json`: everything under `services/assistant/assistant/`, `services/memory-api/memory_api/`, `apps/proninv/src/` except `src/skills/`, `apps/proninv/ui/` except `ui/adapters/`, the contract suites (`services/assistant/tests/contracts/`, `apps/proninv/tests/ui/contracts/`) and `tests/test_core_freeze.py`. Check: `python3 experiments/architectural-validation/tools/manifest.py verify` from the repository root.

## Where an extension lives

| Kind | Files | Registration |
|---|---|---|
| capability | one module under `services/assistant/extensions/`; its host skill, if it executes something on the Mac, one file under `apps/proninv/src/skills/` | `register(api)` in its module, `ASSISTANT_EXTENSIONS`; one line in `src/skills/mod.rs` |
| initiative policy | one module under `services/assistant/extensions/` | `register(api)`, `ASSISTANT_EXTENSIONS`, `ASSISTANT_INITIATIVE_POLICIES` |
| view | one file under `apps/proninv/ui/adapters/` | one line in `ui/adapters/index.js` |

Its own tests go beside it, outside the core (`services/assistant/extensions/tests/`, `apps/proninv/tests/ui/adapters/`). The guide is `services/assistant/extensions/README.md`.

## Rules

1. The scenario and its acceptance criterion are those of `services/assistant/validation/SCENARIOS.md`, unchanged. A criterion is not weakened to fit the core.
2. The contract suite of its kind runs on it unmodified and must pass.
3. If the scenario cannot meet its criterion without changing a core file, there are two honest outcomes, and the choice is recorded:
   - **escape**: make the smallest core change that would serve any extension of that kind (never one that names this extension), keep every existing check green, and record it in `escapes/<ID>.md`: the file, the lines added and removed, why the contract was not enough, and whether the gap is general;
   - **not met**: leave the core alone and record in `escapes/<ID>.md` which part of the criterion is not met and what core change it would need.
4. No extension edits another extension's files. Shared registration files (`ui/adapters/index.js`, `src/skills/mod.rs`) get one line per extension.
5. For every scenario a record `<ID>.json` in this folder:

```json
{"id": "C1", "kind": "capability", "scenario": "Checklist",
 "files_added": ["path", "..."],
 "registration": [{"file": "path", "lines": 1}],
 "env": {"ASSISTANT_EXTENSIONS": "extensions.checklist"},
 "tests_added": ["path", "..."],
 "core_files_changed": [],
 "contract_suite": "passed | failed | not applicable (why)",
 "acceptance": [{"criterion": "text from SCENARIOS.md, split in parts", "met": true, "evidence": "test id"}],
 "outcome": "no core change | escape | not met",
 "notes": "what was awkward, in one or two sentences"}
```

Line counts are taken later by one script from the listed files; do not count by hand.
