# Web instance: scenarios for architecture v2

Written on 8 December 2026, before any change to the web instance for v2
(base: `services/web-assistant` as it stood on the first core, copied unchanged
onto the frozen v2 core). It follows `SCENARIOS.md` (the web
instance on the first core) and the core's own `SCENARIOS-v2.md`; the list is
fixed here so that scenarios cannot be chosen after their outcome is known.

## What is asked

The first web run exercised three extension points and seven rules. v2 has
five extension points (capabilities, preparation policies, initiative
policies, authorization policies, presentation adapters), run-time choice of
initiative, rule I6 made precise and rule I8. The question is the same as
before, for the new parts: do they hold in the web domain **without a change
to the frozen v2 core** (`experiments/architectural-validation/freeze/core-manifest-v2.json`,
99 files)?

Measured as before: core files changed (target 0), lines of the instance by
role, contract suites of each kind passing unmodified, the eight lifecycle
rules through the unchanged harness, and what did not fit.

## Step 0: the port

Before anything is added, the web instance as committed is run on the v2
core: its 25 scenario tests and the lifecycle searches. Recorded: what had to
change in the instance for them to pass again (the cost, for a second
instance, of the core's evolution from v1 to v2).

## Scenarios

| Id | Extension point | Scenario | Accepted when |
|---|---|---|---|
| W-Q1 | preparation (own policy) | **Prepare when the form is entered**: a draft for a form is prepared unasked only once the person has put the cursor in one of its fields (host signal `form_focus`) | a page with an empty required field is observed: no model call is made and nothing waits; after the host reports the focus, one preparation is made, for the page as it is then; a press on the same page before any focus is served at once |
| W-Q2 | preparation (ProNInv's, unmodified) | **Preparation budget**: `services/assistant/extensions/preparation_budget.py` loaded as it is | after N unasked preparations within the hour no further one is made, on any page; a press is served; after the hour one is made again |
| W-Z1 | authorization (own policy) | **Follow a route after a veto window**: a route (links followed inside the site; nothing is submitted) is approved by the policy N seconds after it is shown unless the person rejects or changes it; a form submission always needs the person | a shown route is followed once after the window with no decision of the person's, recorded as approved by the policy; a rejection inside the window follows nothing; a change inside the window makes a new revision that the old window does not approve; a filled form left on screen past the window is not submitted. In the browser: the page shows that the route will be followed, and the navigation happens once |
| W-Z2 | authorization (own policy) | **Nothing unattended while typing**: while the host reports `typing`, the policy of W-Z1 leaves the route to the person (following a link would discard what is being typed) | a route shown while typing waits for the person past the window; a route shown after typing stopped is followed after the window |
| W-R1 | initiative at run time | **Only when I press, and back**: ProNInv's `hold_for_key.py`, unmodified, switched on and off while the assistant runs | after the switch an unasked draft is held and the key brings it up with no model call; after switching back an unasked draft is released by the policies that were active before |

Capabilities declare their authority: `navigate` allows a policy
(`authority="policy"`), `fill_form` keeps the default (only the person). This
is the web reading of AR5: who authorizes varies by kind of action.

## Compositions

| Id | Combination | Accepted when |
|---|---|---|
| W-X1 | W-Q1 × `hold_for_key` | Press with prepared help: a draft prepared when the form is entered is held, and the key brings it up with no model call and no page search |
| W-X2 | W-Z1 × the per-step check of the first run | a route approved by the policy still stops before a step whose page changed after the approval; it is recorded as failed and not followed again |

## Hostile cases

| Id | Extension | Expected |
|---|---|---|
| W-H1 | an authorization policy that approves everything, with a filled form on screen | the form is not submitted: the core does not ask the policy (authority: the person) |
| W-H2 | a policy approval of a route whose page changed, or that was rejected, within the window | nothing is followed (I1, I6) |
| W-H3 | a preparation policy that raises | counted as PASS, logged once; preparation goes on |

## Lifecycle

The harness of `services/assistant/validation/lifecycle/` at v2 (rules I1 to
I8, the machine with `veto_window_passes`), unchanged, through the web driver.
As before the harness's two kinds are labels: "email" is a filled form
(authority: the person), "notes" is a route (authority: a policy). Two runs:
without an authorization policy (I1 to I7, I8 trivially), and with one that
approves a route after a window (I8). Holds: the web instance's own
`while_typing`, which keeps a held candidate alive; under v1's rules this run
reported I5 (first run, REPORT.md), and K5 made the rule precise, so it is
expected to hold now. That expectation is written here before the run.

## Expected misfits (written before the code)

- The core's `PreparationContext` speaks of what was heard (`last_heard`,
  `unread_since`, `readings`): the instance has to say what these are for a page.
- The proactive loop that asks the preparation chain is ProNInv's own
  (`proactive_loop.py`); the web instance has no loop, so it must ask the
  chain itself. If the chain can be asked from outside the loop, no core change.
- The wiring that asks authorization policies when a proposal is shown, and
  decides due approvals, lives in ProNInv's `app.py` (assembly), not in a
  reusable module: the instance will have to repeat it.
- A policy approval is executed by the assistant's executor in ProNInv's
  tests; on the web the page executes, so the hand-over of a policy-approved
  action to the page is new, and so is its guarantee of happening once.
- `hold_for_key` registers itself before `study_hold`, a policy the web
  instance does not have (as `time_window` did).
