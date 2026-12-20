# Second instantiation on the extended core: results (8 Dec 2026)

Scenarios and criteria: `SCENARIOS-v2.md`, written before the code. The first
run (v1 core, seven rules) is in `REPORT.md` and its results in `results/`;
this run's are in `results/v2/`. The paper reports
this run in its section on the cross-domain instantiation.

## What ran

Commands are run from `services/web-assistant` with `docker compose -p webv2 run --rm web-assistant-test ...`.

| Check | Result | Command |
|---|---|---|
| Step 0, the port: the instance as committed for v1, on the v2 core, unchanged | 25 tests passed; lifecycle: all eight rules hold, 12 searches, 2,975 sequences, 48,982 steps; 200 of 200 one execution | `python -m pytest tests -q`; `python -m pytest web_validation/lifecycle_on_web.py -q` (`results/v2/port-kept_back.log`) |
| v2 scenarios over HTTP (W-Q1, W-Q2, W-Z1, W-Z2, W-R1, W-X1, W-X2, W-H1 to W-H3) | 16 passed | `python -m pytest tests/test_v2.py -q` |
| v2 scenarios in Chromium | 6 passed | `python -m pytest tests/test_browser_v2.py -q` |
| Everything together, final code | 47 passed (32 HTTP, 15 browser) | `python -m pytest tests -q` |
| Contract suites of the v2 core, unmodified, all four kinds | 153 passed, 4 skipped; 40 of them are checks on the seven web extensions (7 per capability, 6 per initiative policy, 4 on the preparation policy, 5 per authorization policy) | `-w /core`, `ASSISTANT_EXTENSIONS` = the seven web modules, `ASSISTANT_INITIATIVE_POLICIES=while_typing,page_settled`, `ASSISTANT_PREPARATION_POLICIES=prepare_in_form`, `ASSISTANT_AUTHORIZATION_POLICIES=attended_while_typing,route_after_veto`, `POLICY_CONTRACT_SIGNALS=[{"typing": true, "form_focus": true}, {"typing": false, "form_focus": false}]`, `python -m pytest tests/contracts -q` |
| Core files changed | 0: `python3 experiments/architectural-validation/tools/manifest.py verify` says "99 frozen core files; none differ" | |
| Architecture map and freeze test | 180 passed, 1 skipped (the architecture-map check compared the code with the design documents, which are not part of this repository; here the image runs the freeze check only) | `cd tests && COMPOSE_PROJECT_NAME=valv2 docker compose run --rm --build architecture-map-test python -m pytest -q` |
| Lifecycle, rules I1 to I8, v2 harness unchanged; hold `while_typing` (keeps alive), no authorization policy | all hold: 12 searches, 3,081 sequences, 49,382 steps; 200 of 200 one execution | `-e WEB_LIFECYCLE_HOLD=while_typing -e WEB_LIFECYCLE_AUTH=0 ... python -m pytest web_validation/lifecycle_on_web.py -q` (`results/v2/run-while_typing.log`) |
| Same, with an authorization policy that approves a route after a veto window | all hold: 3,064 sequences, 48,847 steps; a route left past the window executed once, a filled form never; 200 of 200 | `-e WEB_LIFECYCLE_AUTH=1` (`run-while_typing_auth.log`) |
| Same policy, hold `kept_back` (no keep-alive) | all hold: 3,009 sequences, 49,327 steps; 200 of 200 | `-e WEB_LIFECYCLE_HOLD=kept_back -e WEB_LIFECYCLE_AUTH=1` (`run-kept_back_auth.log`) |

On the first core the `while_typing` run reported I5 (REPORT.md); with K5 the expectation written in SCENARIOS-v2.md before the run was that it holds, and it does.

## Size (lines of code, no blanks, comments or docstrings)

| Role | First core | Extended core |
|---|---:|---:|
| Context | 77 | 77 |
| Need inference | 78 | 78 |
| Construction | 68 | 68 |
| Assembly | 249 | 334 |
| Capabilities | 101 | 102 |
| Initiative policies | 24 | 24 |
| Preparation policy | | 10 |
| Authorization policies | | 26 |
| Views | 32 | 32 |
| Host (bridge, page script, styles) | 163 | 173 |
| **Instance** | **792** | **924** |

Following v2 cost 132 lines, 85 of them assembly. Core reused directly: 13
Python modules (1,424 lines on v2; the two new ones are
`pipeline/preparation.py` and `pipeline/authorization.py`), `card.js` and
`card.css`. Lifecycle driver 321; tests 739; fixture site 49.

## What did not fit (v2)

1. **The chains are reusable, their wiring is not.** ProNInv asks the
   preparation chain from its proactive loop (`proactive_loop.py`) and
   decides due approvals in `app.py` (`_authorize_shown`, `_authorize_due`, a
   timer thread). Both are its assembly, so the instance repeats them
   (`prepare_unasked`, `authorize_shown`, `authorize_due`).
2. **No loop, no tick.** A deferral here ends only when something asks
   again: an observation, a host signal, a reading of the queue. Due
   approvals are decided when the queue is read. With no page open nothing
   is decided, which is right for a page-bound host and would not be for a
   background one.
3. **The hand-over of a policy-approved action to a host is not in the
   core.** In ProNInv's tests the assistant's executor runs it; the desktop
   app does not. Here the page does: `GET /queue` hands the draft out once.
   That is the second place (after the double submission of the first run)
   where "once" had to be guaranteed outside the ledger.
4. **`PreparationContext` speaks of speech**: `last_heard` is here when the
   page last changed, `readings` the unasked preparations so far,
   `unread_since` since when a cue has been deferred.
5. **A policy is asked once, when a draft is first shown.** A route shown
   while typing stays the person's after the typing stops (W-Z2 says so).
   A policy that wanted to start its window later cannot.
6. **The card has no place for a veto window.** The desktop card is loaded
   unchanged; the notice ("Done in N s unless you close or change it") is
   shown by the host beside it.
7. **`hold_for_key` asks to go before `study_hold`**, as `time_window` did;
   and `ExtensionAPI.select` names `ASSISTANT_*` settings in its errors.
8. The first run's list (`REPORT.md`) still stands, except item 5 there:
   v2's K5 made rule I6 precise, and the keep-alive run now holds (below).
