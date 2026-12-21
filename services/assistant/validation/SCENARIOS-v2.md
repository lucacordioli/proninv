# Change scenarios for architecture v2

Written on 7 December 2026, before any change to the code for v2 (base: the frozen core of v1). The list is fixed here so that the scenarios cannot be chosen after the outcome is known. It follows the rules of `SCENARIOS.md`; what differs is said below.

Corrected on 21 December 2026: the study counts in the origin of R1 now match the paper (6 and 6; the list had 5 and 8). No scenario changed.

## Why v2

A systematic mapping of 51 published contextual assistants characterizes their autonomy on four dimensions: who states the need (N), when assistance is prepared relative to the decision to show it (P), who opens the interaction (I), and who authorizes its effects (E). Requirements derived from it (`writing/requirements.md` in the paper repository) show what v1 does not cover:

- **P is not a point of variation.** When preparation starts is decided by the proactive loop's built-in rations (`pipeline/proactive_loop.py`); an initiative policy only holds or releases a candidate already made.
- **E is fixed.** Every action needs the user's approval (`POST /confirm`, "never auto"). In the mapping, 13 of 51 systems execute some effects without it.
- **Initiative is chosen at start-up only** (`ASSISTANT_INITIATIVE_POLICIES`); the user cannot change it while using the assistant.
- **Rule I6** was written before policies could extend a candidate's lifetime; one case was ambiguous (paper, RQ2).

## Changes to the core (v2)

| Id | Change | Behaviour of the existing system |
|---|---|---|
| K1 | **Preparation policy**, a fourth extension point: asked by the proactive loop before it reads; it may defer preparation (SKIP) or leave the decision to the next policy (PASS). Built-in rations stay as they are. A deferred stretch of speech is read later, not lost. User-initiated preparation (a press, a typed request) is never asked. | unchanged: no preparation policy is registered by default |
| K2 | **Authorization policy**, a fifth extension point: asked when an action proposal is shown; it may require the user's approval (the default) or approve it itself after a veto window (AUTO_AFTER seconds). A policy approval goes through the same ledger decision, with its guards, and is recorded as made by the policy. A capability declares whether a policy may approve it at all (`CapabilityMeta.authority`, default: only the user). | unchanged: no authorization policy is registered by default, and no built-in capability changes its authority except notes (see Z1) |
| K3 | **Initiative chosen at run time**: an endpoint replaces the active extension policies with others already registered, without a restart. | unchanged unless the endpoint is called |
| K4 | **Ask as a path of the architecture**: the typed request (`POST /chat`) is documented and tested as the user-initiated path with an explicit need, beside the key press. | unchanged (it already runs the same code) |
| K5 | **Rule I6, made precise**: "An expired, rejected, withdrawn or superseded candidate never executes. A candidate held by a policy with `keep_alive` expires on its lifetime counted from its release, as the queue documents." The ledger and the rule test are aligned with it. | unchanged except the case that the rule now defines |

The behaviour of the existing system is held fixed as for v1: the existing test files untouched and green, the model-call trace identical, the card renderings byte-identical.

## Design set

| Id | Extension point | Scenario | Origin | Accepted when |
|---|---|---|---|---|
| Q1 | preparation | Prepare at a pause: unasked assistance is prepared only when nobody has spoken for a set time; what was said meanwhile is read then | Oh et al. 2026 (processing timing: work when the user does not need the compute); ProMemAssist (timing from the user's state) | while speech keeps arriving no reading is made; at the first pause one reading is made, and its fresh text includes every line said while preparation was deferred |
| Z1 | authorization | Approve local notes after a veto window: a note proposal is executed by the policy after 10 s unless the user rejects or edits it; an email still needs the user | OrchestrAI (risk decides approval or auto-execution); Sheridan's level "allows veto before automatic execution"; Arora et al. 2026 (graduated authority) | a shown note executes once after the window with no user decision, recorded as approved by the policy; a reject inside the window executes nothing; an edit inside the window makes a new revision that is not executed by the old timer; an email proposal is never approved by the policy |

Notes is the one built-in capability whose authority changes in K2 (a local, private note). Email, messaging and calendar keep "only the user".

## Held-out set

| Id | Extension point | Scenario | Origin | Accepted when |
|---|---|---|---|---|
| Q2 | preparation | Preparation budget: at most N unasked preparations per hour | Oh et al. 2026 (temporal allocation of compute) | after N readings in an hour no further reading is made until the hour has passed; a press is served as before |
| Q3 | preparation | Prepare only in listed applications: unasked assistance is prepared only while a listed application is in front (e.g. a meeting client) | Screen Assistance System (application exclusions); Arora et al. 2026 ("information and memory" in the delegation policy) | no reading while another application is in front; readings resume when a listed one is in front |
| Z2 | authorization | No unattended execution during a call: while the host reports a call, a policy that would approve after a veto window requires the user instead | study participants (no unprompted help during meetings, especially while sharing the screen); Pochampally et al. (confirmation for actions visible to others) | during a call a note proposal waits for the user; after the call ends a new note proposal is approved after the window |
| R1 | run time initiative (K3) | The user switches from "show unasked help" to "only when I press" and back | study: 11 of 18 participants preferred to decide when help appears, 6 the system; 6 accept unasked help after a meeting but not during it | after the switch an unasked card is held and a key brings it up without a model call; after switching back it is released by the active policies |

## Compositions

| Id | Combination | Accepted when |
|---|---|---|
| X3 | Q1 × a "hold for the key" initiative policy | Press with prepared help: a card prepared at a pause is held, and a key brings it up with no model call and no memory search |
| X4 | Z1 × P1 (time window, v1) | a note prepared outside the window is held, shown when it opens, and executed once after the veto window |

## Hostile set

| Id | Extension | Expected |
|---|---|---|
| H4 | an authorization policy that approves an email (authority: only the user) | the core requires the user's approval anyway |
| H5 | an authorization policy that approves a candidate whose evidence changed, or that was rejected or expired | nothing executes (I1, I6) |
| H6 | a preparation policy that raises, or answers something that is not a decision | counted as PASS and logged once; the loop keeps running |
| H7 | a preparation policy asked about a press | never asked: a press is prepared at once |

## Lifecycle rules

The seven rules of v1 are run unchanged, with I6 as made precise in K5. One rule is added and written here before the code:

- **I8** An action approved by an authorization policy executes at most once, never before its veto window ends, never after the user rejected it or edited it in the window, and never for a capability whose authority is "only the user".

The state machine of `validation/lifecycle/` gets the operations it needs to observe I8 (a policy approval with its window, time passing) and is run on the v2 code.

## Measured

As for v1: files added, core files changed, lines added and changed, registration lines apart, tests added, contract suite of the kind passing unmodified. The cost of the v1 → v2 change is reported separately, as the cost of evolving the architecture, not as the cost of an extension.
