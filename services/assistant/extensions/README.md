# Extensions

How to add to the assistant without editing its core. There are five
extension points (three since v1; the preparation and authorization
policies since architecture v2, `validation/SCENARIOS-v2.md`). Each has one contract suite that every implementation
passes unmodified; the suites, like the core, are frozen
(`experiments/architectural-validation/tools/manifest.py`), so an extension
never edits them. If one cannot be written without a core change, that change
is an escape: log it, do not make it quietly.

A Python extension (a capability, a policy) is a module in this folder. It
imports from the `assistant` package only `assistant.extension_api`, exposes
`register(api)`, and is switched on by `ASSISTANT_EXTENSIONS=extensions.<module>`
(comma-separated for several; `.env`, or `-e` on a test run).

All commands run from `services/assistant` unless they say otherwise.

## 1. A capability (something the assistant drafts for approval)

| It consists of | |
|---|---|
| `extensions/<name>.py` | a pydantic model (the draft's fields) and a skill class: `name`, `component`, `description`, `meta = CapabilityMeta(...)`, a `schema` property returning the model, `execute(content)` |
| one registration line | `def register(api): api.register_capability(MySkill())` |
| the setting | `ASSISTANT_EXTENSIONS=extensions.<name>` |
| on the Mac, to run an approved draft | a host skill: one file in `apps/proninv/src/skills/` and its line in `skills/mod.rs` |

`CapabilityMeta` is everything the shared stages need to know: at least `noun`
(what the prompts call the draft) and `confirm_label` (what the button says);
`verbs` to route a request without a model call; the rest is optional and
described field by field in `assistant/action/skills/base.py`. If the model's
validators reject plain sample values, give it an example:
`model_config = ConfigDict(json_schema_extra={"examples": [{...}]})`.

Contract: `tests/contracts/test_capability_contract.py`.

    COMPOSE_PROJECT_NAME=val docker compose run --rm -e ASSISTANT_EXTENSIONS=extensions.<name> \
        assistant-test python -m pytest tests/contracts -q

Then export the description the app's tests render from, and run them:

    COMPOSE_PROJECT_NAME=val docker compose run --rm -T -e ASSISTANT_EXTENSIONS=extensions.<name> assistant-test \
        python scripts/export-capabilities.py > ../../apps/proninv/tests/ui/capabilities.fixture.json
    ../../apps/proninv/scripts/check-ui.sh

## 2. An initiative policy (when a card nobody asked for may be shown)

| It consists of | |
|---|---|
| `extensions/<name>.py` | a class with a `name` and `decide(ctx) -> Decision`: `Decision.hold(reason, keep_alive=, key_releasable=)`, `Decision.release()` or `Decision.passes()` |
| one registration line | `def register(api): api.register_policy(MyPolicy())` (`before="pause"` to be asked before a built-in one) |
| the settings | `ASSISTANT_EXTENSIONS=extensions.<name>` and `ASSISTANT_INITIATIVE_POLICIES=<policy name>` |

`ctx` holds `now` (use it; never the wall clock), the `candidate`, its
`intent`, `waiting_since` and `signals`: the core's own (`quiet_seconds`,
`study_hold`, `app_name`, `window_name`, `transcript`) and whatever the host
reports with `POST /initiative/signals`. A policy's own settings are its own
environment variables, read in `register`.

Contract: `tests/contracts/test_policy_contract.py`. A policy that reads a
host signal tells the suite which values to try:

    COMPOSE_PROJECT_NAME=val docker compose run --rm \
        -e ASSISTANT_EXTENSIONS=extensions.<name> -e ASSISTANT_INITIATIVE_POLICIES=<policy name> \
        -e 'POLICY_CONTRACT_SIGNALS=[{"my_signal": true}, {"my_signal": false}]' \
        assistant-test python -m pytest tests/contracts -q -rs

`-rs` prints what was skipped and why: a policy that never holds with
`keep_alive` in the states tried has nothing to keep alive, and says so.

## 3. A preparation policy (when unasked help may start being prepared)

| It consists of | |
|---|---|
| `extensions/<name>.py` | a class with a `name` and `decide(ctx) -> PreparationDecision`: `PreparationDecision.skip(reason)` or `.passes()` |
| one registration line | `def register(api): api.register_preparation_policy(MyPolicy())` |
| the settings | `ASSISTANT_EXTENSIONS=extensions.<name>` and `ASSISTANT_PREPARATION_POLICIES=<policy name>` |

Asked by the proactive loop once per round, before it reads, after its own
minimum gap and cool-down. It can only defer: the loop never reads more often
than its rations allow, and what was said in a deferred round is read by a
later one. `ctx` holds `now`, the `situation` about to be read,
`unread_since`, `last_heard`, the times of earlier `readings` and `signals`
(the same as the initiative policies'). Never asked about a press or a typed
request.

Contract: `tests/contracts/test_preparation_contract.py`, with
`-e ASSISTANT_PREPARATION_POLICIES=<policy name>` (and `POLICY_CONTRACT_SIGNALS`
as above when it reads a host signal).

## 4. An authorization policy (whether a shown proposal may be approved by the policy)

| It consists of | |
|---|---|
| `extensions/<name>.py` | a class with a `name` and `decide(ctx) -> AuthorizationDecision`: `AuthorizationDecision.user(reason)`, `.auto_after(seconds, reason)` or `.passes()` |
| one registration line | `def register(api): api.register_authorization_policy(MyPolicy())` |
| the settings | `ASSISTANT_EXTENSIONS=extensions.<name>` and `ASSISTANT_AUTHORIZATION_POLICIES=<policy name>` |

Asked once per proposal, when it is first in front of the person. `auto_after`
approves it after a veto window unless the person rejects or changes it
first; the approval goes through the same ledger decision as the person's and
is recorded with the policy's name. The core does not ask about a capability
whose `CapabilityMeta.authority` is `"user"` (the default; of the built-in
ones only notes says `"policy"`). `ctx` holds `now`, the `proposal`, its
`skill`, the capability's `authority` and `signals`.

Contract: `tests/contracts/test_authorization_contract.py`, with
`-e ASSISTANT_AUTHORIZATION_POLICIES=<policy name>`.

## 5. A view (another way to show a card, in the Mac app)

| It consists of | |
|---|---|
| `apps/proninv/ui/adapters/<name>.js` | `CardUI.views.register({ name, applies(ctx), render(el, ctx) })` |
| one registration line | the file's name in `apps/proninv/ui/adapters/index.js` |
| the setting | none: a listed view is asked for every card, and shows those it applies to |

`ctx` is `{ card, layout, compact, capability, capabilities, decide(card, overrides, approved) }`.
A view reaches the app only through it: no `invoke`, no `fetch`. If it offers
a decision, the control that approves has class `confirm`, the one that
rejects `reject`, an editable field `data-field="<key>"`, and each calls
`ctx.decide`. A view with no `confirm` shows the card and leaves the decision
to another view.

Contract: `apps/proninv/tests/ui/contracts/` (needs node 18 or later), from the repository root:

    apps/proninv/scripts/check-ui.sh

## What the core guarantees, whatever an extension does

- **Loading.** A module that raises when imported or in `register` is left
  out: the assistant starts, the other extensions load, nothing it registered
  stays, and the failure is an error in the log and a row of `GET /extensions`.
  A module name that does not exist, or a policy name nothing registered,
  stops the start: that is a typo in the configuration.
- **Registration.** A capability whose name, component or verb is already
  taken, or that cannot describe itself, is refused with an error that says
  which. Metadata of the wrong shape (`verbs=("pack")`, a string) is refused
  where it is written.
- **A capability that raises later** (composing, validating an edit, running
  after approval, describing itself) fails that one request with an answer
  that says so. The next request, and every other capability, is served. A
  failed run is recorded and never repeated without a new approval.
- **A policy that raises** in `decide`, or answers with something that is not
  a `Decision`, counts as PASS and is logged once.
- **No policy holds what the person asked for.** The queue shows it before
  any policy is asked; no preparation policy is asked about it either.
- **No policy approves what only the person may approve**, and a policy's
  approval is checked by the ledger like the person's: not before its veto
  window, not after a rejection or an edit, at most once (rule I8).
- **A view that throws**, at once or later (a rejected promise), is replaced
  by the default card and logged once.
- **One decision path.** Every approval and rejection, from any view or page,
  goes through the card's `decide` and names the candidate and the revision;
  the lifecycle ledger runs an approved revision at most once.

## Checks to run before calling an extension done

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest -q        # the service's own tests
    COMPOSE_PROJECT_NAME=val docker compose run --rm -e ASSISTANT_EXTENSIONS=... assistant-test python -m pytest tests/contracts -q -rs
    ../../apps/proninv/scripts/check-ui.sh                                                    # the app's UI tests and the view contract
    (cd ../../tests && COMPOSE_PROJECT_NAME=val docker compose run --rm --build architecture-map-test python -m pytest -q)   # the freeze: no core file changed
