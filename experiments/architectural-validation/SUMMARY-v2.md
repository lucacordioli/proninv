# Architectural validation, architecture v2

What changed from v1 and what it cost, the scenarios of
`services/assistant/validation/SCENARIOS-v2.md` (written before any code), and the lifecycle rules on the v2 code. Same method as v1
(README.md): scenarios first, the core changed with the existing behaviour
held, frozen, then the held-out scenarios on the frozen core.

## The change v1 -> v2 (cost of evolving the architecture)

| | Files | Non-blank lines |
|---|---:|---|
| core files changed | 8 | +311, -11 |
| core files added | 2 (`pipeline/preparation.py`, `pipeline/authorization.py`) | +222 |
| contract suites added | 2 (`test_preparation_contract.py`, `test_authorization_contract.py`) | +240 |

Per file: `app.py` +96 -1, `lifecycle.py` +76 -3, `extension_api.py` +69 -3,
`proactive_loop.py` +38, `confirm_gate.py` +14 -4, `skills/base.py` +7,
`initiative.py` +7, `skills/notes.py` +4 (the first frozen core against the final one, over the
core roots, non-blank lines).

Behaviour held: the existing test files untouched and green (784 passed), the
model-call trace identical (27 sessions, 215 calls), no prompt or view
changed, v1's extensions, compositions and hostile cases green on v2 (155
passed).

Freeze: `freeze/core-manifest-v2.json`, 99 core files.

## Scenarios on the frozen v2 core

| Id | Set | Extension point | Files | Lines | Core files changed | Contract suite | Accepted |
|---|---|---|---:|---:|---|---|---|
| Q1 | design | preparation | 1 | 33 | none | passed | yes |
| Z1 | design | authorization | 1 | 31 | none | passed | yes |
| Q2 | held-out | preparation | 1 | 34 | none | passed | yes |
| Q3 | held-out | preparation | 1 | 35 | none | passed | yes |
| Z2 | held-out | authorization | 1 | 24 | none | passed | yes |
| R1 | held-out | run time initiative + initiative policy | 1 | 19 | none | passed | yes |
| X3 | composition | Q1 x hold_for_key (Press with prepared help) | 0 | 0 | none | - | yes |
| X4 | composition | Z1 x P1 (v1) | 0 | 0 | none | - | yes |

Records: `extensions-v2/<ID>.json` (files, settings, tests, acceptance with the
test that shows each part). No escape: `tools/manifest.py verify` finds the 99
frozen files unchanged after all of them. Q1 and Z1 were written before the
freeze (the design set may shape the core); Z1 shaped it (notes declares
authority "policy").

## Hostile set

| Id | Extension | Verdict |
|---|---|---|
| H4 | an authorization policy that approves an email | contained: not even asked; a forced policy approval is refused |
| H5 | an authorization policy approving a stale, rejected or expired note | contained: nothing executes |
| H6 | a preparation policy that raises or answers nonsense | contained: counted as PASS, logged once, the loop reads |
| H7 | a preparation policy asked about a press | contained: never asked |

Record: `extensions-v2/hostile.json`.

## Lifecycle rules on v2

| System | I1-I7 | I8 | Sequences | Concurrent approvals (200) |
|---|---|---|---:|---|
| b1 (v2, no authorization policy) | hold | holds (nothing executes by itself) | 2953 | 1 execution each |
| b2 (v2, an authorization policy, `sut_b2.py`) | hold | holds | 2995 | 1 execution each |

Results: `services/assistant/validation/lifecycle/results/v2/` (b1 on v2) and
`results/b2_*`. v1's recorded b1 results are unchanged.

**Found by the rules before the freeze.** The I8 search on b2 found that a
note prepared unasked and held in the queue was approved by the policy when
its window ended, without ever being shown: a new candidate is "open" (not
over) from the start, so registering it started the window. The ledger now
tracks whether the queue has put a candidate in front of the person
(`shown`); a regression test is in `tests/test_architecture_v2.py`. Rule I6
made precise (K5) turned v1's xfail case g into a passing assertion.

## Limits

- Same as v1: one author implemented the core change and the extensions,
  with the scenarios fixed beforehand; the desktop app was not built. The app
  does not show the veto countdown nor run policy-approved actions on the Mac:
  execution is the assistant's executor in tests.
- Q3 reads the front application from the core's `app_name` signal; the
  contract suite could not vary it (a host may not report a core signal).
- Line counts are non-blank lines from the files; they are not effort.
