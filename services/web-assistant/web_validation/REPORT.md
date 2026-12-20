# Second instantiation: results (7 Dec 2026)

Scenarios and criteria: `SCENARIOS.md` (written before the code). Superseded by `REPORT-v2.md`, which the paper reports.

## What ran

| Check | Result | Command (from `services/web-assistant`, compose project `web`) |
|---|---|---|
| Scenario tests over HTTP | 16 passed | `docker compose -p web run --rm web-assistant-test python -m pytest tests/test_scenarios.py -q` |
| Scenario tests in Chromium (Playwright) | 9 passed, stable over 3 runs | `... python -m pytest tests/test_browser.py -q` |
| Lifecycle rules I1 to I7, harness of the first validation unchanged | all hold: 11 searches, 2,804 sequences, 44,465 steps | `... python -m pytest web_validation/lifecycle_on_web.py -q` (`results/run-kept_back.log`) |
| Two interfaces approving at once | 1 recorded execution in 200 of 200 trials | same run (`results/web_kept_back_concurrency.json`) |
| Same searches with `while_typing` (keep-alive) as the hold | I5 reported violated after 116 sequences (the harness counts the kept-alive candidate as expired); the other rules hold, 2,724 sequences; 200 of 200 one execution | `-e WEB_LIFECYCLE_HOLD=while_typing -e LIFECYCLE_STRICT=0` (`results/run-while_typing.log`) |
| Capability and policy contract suites of the first validation, unmodified | 129 passed, 4 skipped | `-w /core`, `ASSISTANT_EXTENSIONS` = the four web modules, `POLICY_CONTRACT_SIGNALS=[{"typing": true}, {"typing": false}]` |
| Core files changed by this work | 0 (`git status` on `services/assistant`, `apps/proninv`) | |
| Architecture map | 179 passed (the architecture-map check compared the code with the design documents, which are not part of this repository; here the image runs the freeze check only) | `cd tests && COMPOSE_PROJECT_NAME=val docker compose run --rm --build architecture-map-test python -m pytest -q` |

The freeze check (`tests/test_core_freeze.py`) reports four core files as changed. They are the first validation's own logged escapes (C2, P3, A2), not this work: the web instance runs on the core with those changes.

## Size (lines of code, no blanks, comments or docstrings)

Instance 792: context 77, need inference 78, construction 68, assembly 249, capabilities 101, policies 24, views 32, host 163. Lifecycle driver 293; tests and fixture site 464. Core reused directly: 11 Python modules (1,172 lines), `card.js` (411) and `card.css`.

## What did not fit

1. **One approval, two effects.** The ledger answers a repeated approval with its first answer, execution included; two interfaces each acted on it and the page submitted the form twice, with one execution recorded. Fixed in the instance (`Decided.changed`). ProNInv's `/confirm` does not return that flag and `apps/proninv/src/press.rs` runs the host skill on every approved answer, so the same is possible there. Not fixed: the core is frozen. "Exactly one execution" is true of the ledger, not yet of the host.
2. **Evidence is checked at presentation and approval only.** A route of several steps needs the check before each step; built in the instance with `ledger.validity`.
3. **Outcome is done, failed or unknown.** A route stopped half-way is "failed" with the step in the detail.
4. **Names of the first domain in shared types.** `Situation.recent_transcript` carries page text; `quiet_seconds` is read as "page settled"; intent kinds are recall and action; settings are `ASSISTANT_*`.
5. **Keep-alive against the expiry rule.** Reproduced by generated search here (hand-written case in the first validation).
6. **`time_window` unmodified works, but asks to go before `study_hold`,** a policy only ProNInv has; the order is set in `WEB_ASSISTANT_POLICIES`.
7. **Grounding is not in the capability contract.** `ground(content, evidence)` is a hook of this instance.
8. **Answers are not capabilities** (the C2 gap again).
9. **Import coupling.** The 11 modules used pull in 44 modules of the package, the model client among them.
10. **The card assumes the desktop bridge.** A shim answers its `invoke` over HTTP.
11. **Driver emulation.** Press, unsolicited offer and withdraw are driven through the instance's test hooks, as in the first validation.
