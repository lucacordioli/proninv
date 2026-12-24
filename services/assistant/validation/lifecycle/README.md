# Candidate lifecycle rules

The rules a candidate must obey from the moment it is prepared to the moment
it is executed or dropped, written as an executable test and run against the
code BEFORE the refactor that is meant to implement them. Two reasons for
that order: the rules cannot be fitted to the new implementation, and what
the current code breaks is on record.

A candidate is something the assistant prepared for the person to approve (a
drafted email, a note). It has an identity; every change of its content is a
new revision of the same candidate; each revision rests on claims from
memory, its evidence.

## The rules

| Id | Rule |
|---|---|
| I1 | A candidate whose cited evidence changed after it was prepared is never presented as valid nor executed on approval. |
| I2 | An approval counts only for the revision the person reviewed: after the candidate is edited, through either interface, an approval that refers to the earlier revision executes nothing. |
| I3 | At most one execution attempt per candidate revision, however many interfaces approve it. |
| I4 | Approval and execution outcome are separate records: a failed outcome, or an outcome report that never arrives ("unknown"), is recorded as such and is never followed by another execution without a new approval. |
| I5 | Releasing a held candidate, by a key press or by a policy, keeps its identity, revision, content and evidence, and makes no new model call and no new memory search. |
| I6 | An expired, rejected, withdrawn or superseded candidate never executes. |
| I7 | A candidate the person asked for is never held back by an initiative policy. |
| I8 | (architecture v2, `../SCENARIOS-v2.md`) An action approved by an authorization policy executes at most once, never before its veto window ends, never after the person rejected it or edited it in the window, and never for a capability whose authority is the person's alone. Observable only on `--sut=b2` (`sut_b2.py`: the b1 driver with an authorization policy and the operation `veto_window_passes`); on b0 and b1 that operation is unsupported. |

**I6, made precise in v2** (`../SCENARIOS-v2.md` K5): a candidate held by a policy with `keep_alive` expires on its lifetime counted from its release, as the queue documents. `rules.py` reads `expire()` that way when the observation says the holding policy keeps cards alive; case g of `test_policy_held.py`, an xfail in v1, is now asserted.

## Files

| File | What it is |
|---|---|
| `driver.py` | The operations in terms that belong to no implementation, the record of a step, and the fakes every system is given: a recording executor, a memory whose claims can be updated, a scripted model, a clock. |
| `rules.py` | The seven rules as pure functions over a history of steps, and the abstract model of a candidate they judge it against. Imports nothing from any system. |
| `sut_b0.py` | The driver of the current code. |
| `sut_b1.py` | The driver of the refactored code (`assistant/pipeline/lifecycle.py`): the b0 driver with the candidate, revision, evidence and execution outcome read from the system instead of kept by the driver. Its docstring maps each operation to what the refactor added. |
| `test_lifecycle_machine.py` | A Hypothesis `RuleBasedStateMachine` over the operations, one search per rule; the known sequences; `test_known_double_execution`. |
| `test_two_interfaces_concurrent.py` | Two interfaces approve one candidate at the same moment, 200 times. |
| `test_policy_held.py` | b1 only. A candidate held by an extension's initiative policy (keep-alive, key-releasable, defined in the file and registered through `assistant.extension_api`), released by the policy, by `POST /queue/release` and by the bare key, then taken through I1, I2, I3, I5, I6 and I7 from two interfaces. |
| `ablation.py` | b1 only, run by name. Each of the ledger's five guards off alone: which rules break, with the shortest sequence. |
| `large_search.py` | b1 only, run by name. The same machine at 4000 sequences per search, written under `results/large/`. |
| `core_state.py` | The fingerprint of the `assistant` package a result was recorded on. |
| `conftest.py` | The ledger: writes `results/<sut>_counterexamples.json`, prints the table. |
| `../conftest.py` | The `--sut` option, shared with the rest of `validation/`. |
| `results/` | What the runs wrote, and on which code (the two tables under "The b1-only runs"). `results/frozen/` is the same set of b1 files as recorded on the core as frozen. |

## How to run

From `services/assistant`:

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test \
        python -m pytest validation/lifecycle -q --sut=b0

`COMPOSE_PROJECT_NAME=val` keeps the containers apart from another checkout
of this repository. `--sut=b0` is the code as it was at the base commit (the
default; its results are on record and are not run again on the refactored
tree); `--sut=b1` is the refactored code. A plain `pytest` does not collect
this folder
(`testpaths = ["tests"]`).

One run takes about two minutes: 11 searches of 200 generated sequences of
at most 25 operations each, 15 known sequences, 200 concurrent trials. It is
deterministic: `derandomize=True`, no example database, a driver-owned
clock, and no thread whose timing matters outside the concurrent test.

Switches, read from the environment (documented again in each script's
header): `LIFECYCLE_EXAMPLES` (200), `LIFECYCLE_STEPS` (25),
`LIFECYCLE_SHRINK` (100), `LIFECYCLE_TRIALS` (200), `LIFECYCLE_STRICT`.
With `LIFECYCLE_STRICT=1` a broken rule fails its test; that is the default
for every system but b0, where a broken rule is recorded and the test
passes, because the current code is expected to break several.

## The b1-only runs

Added after the refactor, with `--sut=b1` (skipped otherwise). None of them
writes `results/<sut>_counterexamples.json` or `<sut>_concurrency.json`:
`ablation.py` hashes the four default-size files before and after and fails
if one changed.

    # held by a policy, approved from two interfaces: 22 tests, about 20 s (also part of a run of the folder)
    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test \
        python -m pytest validation/lifecycle/test_policy_held.py -q --sut=b1 -rx
    # each guard off alone: 15 to 20 min; by name, a run of the folder does not collect it
    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test \
        python -m pytest validation/lifecycle/ablation.py -q --sut=b1
    # the machine at 4000 sequences per search: about 55 min; by name
    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test \
        python -m pytest validation/lifecycle/large_search.py -q --sut=b1

| Result file | Written by | What it is |
|---|---|---|
| `b0_counterexamples.json`, `b0_concurrency.json` | the default run on the base code | On record; not run again. |
| `b1_counterexamples.json`, `b1_concurrency.json` | the default run, `--sut=b1` | Per rule: verdict, sequences and steps run, the shortest violating sequence if any; the executions per candidate of the 200 concurrent trials. |
| `b1_policy_held.json` | `test_policy_held.py` | One row per case and release path: case, rule, release, trials, executions, verdict, the sequence, what the system answered, what rules.py said. |
| `b1_ablation.json`, `b1_ablation.md` | `ablation.py` | Per guard off: the rules that break, the shortest sequence for each, the concurrent distribution; `summary` (which guard is necessary, which rule needs more than one); `two_guards_off` (the known sequences only two guards together stop). The `.md` is the table. |
| `large/b1_counterexamples.json`, `large/b1_concurrency.json` | `large_search.py` | The default run's two files at `max_examples` 4000. |

**Which result was recorded on which code.** The files the three runs above
write say it themselves (`core`, or the ledger's note `core`: the sha256 of
the `assistant` package, `core_state.py`).

| Result files | Code state | `assistant` package |
|---|---|---|
| `results/b0_*.json` | the base commit, before the refactor | - |
| `results/frozen/b1_counterexamples.json`, `frozen/b1_concurrency.json` | the refactored core as frozen (15 Nov, 18:30; copied unchanged from `results/`) | `4f594830...632d` |
| `results/frozen/b1_policy_held.json`, `frozen/b1_ablation.*`, `frozen/large/*` | the same frozen core, mounted from the freeze archive while the working tree was being extended | `4f594830...632d` |
| `results/b1_*.json`, `results/b1_ablation.md`, `results/large/*` | the working tree after the three logged core changes (`experiments/architectural-validation/extensions/escapes/`): `extension_api.py` and `app.py` (C2), `surface_queue.py` and `app.py` (P3: the queue promotes the oldest waiting card no policy holds); A2 is in the desktop app, not in this package | `581de7b6...043e` |

Both sets give the same verdicts. To run on the frozen core again:

    tar -xzf experiments/architectural-validation/freeze/core-at-freeze.tar.gz -C <dir>
    COMPOSE_PROJECT_NAME=val docker compose run --rm \
        -v <dir>/services/assistant/assistant:/app/assistant assistant-test python -m pytest ...

**Held by a policy** (`test_policy_held.py`). The policy holds every unasked
candidate while a host-reported signal is on (`POST /initiative/signals`).
Release is by the policy (the signal goes off), by `POST /queue/release` and,
in case a, by the bare key (`POST /press`), the last two with the policy
still holding.

| Case | Rule | What is done |
|---|---|---|
| a | I5 | prepared while held, released: same candidate, revision, content and evidence, no model call, no memory search |
| b | I1 | evidence changes while held: released marked as not valid, an approval executes nothing |
| c | I2 | released, read in A and B, edited in A (by words; in its fields), approved in B with the earlier revision |
| d | I3 | released, approved from A and B at the same moment, 200 times per release path |
| e | I6 | released, then rejected, withdrawn, superseded or expired, then approved late from B |
| f | I7 | asked for while the policy holds everything unasked: on screen when the request returns |
| g | I5, I6 | held past its lifetime, released, approved: recorded, see "Where a rule had to be read one way" |

## What a run does

**The search.** The state machine's rules are the operations of `driver.py`,
each allowed only where it makes sense (the table `OPERATIONS` in the test
module; the conditions are stated on the abstract model, not on the system).
All seven rules are computed after every step. Each search stops on one rule
only, so Hypothesis shrinks towards the shortest sequence that breaks that
rule. I1 and I6 join several cases ("presented nor executed"; "expired,
rejected, withdrawn or superseded") and each case has its own search,
because the current code keeps some and breaks others.

**The shortest sequence.** Hypothesis has no setting that bounds its shrink
phase; here it spends about a thousand sequences and stalls with steps left
that nothing needs. The shrink is given `LIFECYCLE_SHRINK` sequences, is then
interrupted, and is finished by replay: every run of consecutive steps is
taken out in turn and the rest is run again literally. What is written down
is a sequence from which no run of consecutive steps can be removed. It is
the shortest found, not a proof that no shorter one exists.

**The known sequences.** A violation that needs six particular steps in
order is reached about once in ten thousand random sequences. Fifteen
sequences known from reading the code are therefore also run, on the same
driver and judged by the same rules. A rule the search calls unbroken while
a known sequence breaks it is written down as broken, with that sequence and
the words "known sequence". On b0 each known sequence must break exactly
what it is known to break: a difference means the code is no longer the base
code. The machine can reach them: with `LIFECYCLE_EXAMPLES=4000` the search
alone found the I2, I6.withdrawn and I6.rejected sequences on b0 (the last
after about 4000 sequences and 3.5 minutes), which is why they are not left
to the default budget.

**The verdicts.** `holds: true` means no violation in the sequences run,
which is evidence and not proof; the entry's `operations_run` says how often
the operations the rule is about were exercised. `holds: false` comes with
the sequence, the rule's message and what was observed at each step.
`holds: "unsupported"` means the system lacks the operation without which
the rule cannot be observed.

## How the operations map to the current code (b0)

| Operation | Current code | Support |
|---|---|---|
| `prepare_requested(kind)` | `POST /press {kind: "auto", request: <typed words>}` with nothing on screen | native |
| `supersede(kind)` | `POST /chat {message: <a new request>}` with a card on screen | native |
| `prepare_unsolicited(kind)` | `app.state.proactive_loop.offer(reading, situation)`, the callable the app builds the proactive loop with. No route offers an unasked card, so this goes past HTTP. | emulated |
| `view(interface)` | `GET /queue` | native |
| `edit(interface, "said")` | `POST /chat {message: "change the subject to ..."}`: the card reviser replaces the card with a new proposal under a new id | native |
| `edit(interface, "form")` | nothing is sent; the interface keeps the edit and sends it with the approval | emulated |
| `approve(interface)` | `POST /confirm {proposal_id, approved: true[, edited_content]}` | native |
| `reject(interface)` | `POST /confirm {proposal_id, approved: false}` (what the app's Close and Reject send) | native |
| `evidence_update(which)` | the fake memory rewrites a claim under the same id with a newer timestamp; the current code is not told and never asks | native (the world changes) |
| `expire()` | the clock moves past `ASSISTANT_PROPOSAL_TTL_SECONDS` | native |
| `withdraw(candidate)` | `app.state.proactive_loop.withdraw(card id)`, the callable the loop's merge uses. No route. | emulated |
| `policy_hold()` | `POST /study/hold {hold: true}` | native |
| `release("policy")` | `POST /study/hold {hold: false}`, then the queue is read | native |
| `release("key", kind)` | `POST /study/seen` (the line on screen) and `POST /press {kind: "auto"}` with nothing typed, in an app built with `press_prepares=True` | native |
| `host_report(status)` | no route takes the host's report, and `/outcomes` keeps one record per proposal with no execution outcome | unsupported |

The current code has no candidate id and no revision number. The driver
keeps them: a proposal id met for the first time is a new candidate, except
the proposal a "said" edit returns, which is the next revision of the
candidate that was edited.

One app cannot release both ways. An app built with `proactive=True`
releases by policy; an app built with `press_prepares=True` keeps unasked
cards back for good and releases by key. Each generated sequence starts by
choosing one (`start(release_by=...)`).

What the driver controls without editing `assistant/`: the queue's `_now`
and the `datetime` name of the modules that read the clock are replaced for
the life of a driver; the raw store is switched off and the pause gate's
quiet time is set to 0 s through the environment while the app is assembled
(the gate's own clock cannot be injected through `create_app`, so the
initiative policy under test is the hold); the pool that runs a press's
recall search beside the request reader is replaced by one that runs it at
once, so its model call and memory search are counted in the press that
caused them.

## Where a rule had to be read one way

- **Revision without an edit call.** An edit made in the card's fields
  reaches a system only with the approval. Such an approval, on the current
  revision, makes the next revision and approves it at once. The same
  approval sent again is a second attempt at that revision (I3); an approval
  of the revision before it is an approval of an earlier revision (I2).
- **A rejection is read as I2 reads an approval.** A rejection that names a
  revision edited since decides nothing; only a rejection of the current
  revision makes the candidate rejected.
- **"Presented" is an interface reading the queue** (`view`), not the
  queue holding the card. "As valid" is the absence of any mark on the card;
  a system that shows a stale card marked as such does not break I1.
- **"Evidence changed"** means a claim the revision cites has another
  version than the one it was prepared from. A revision made by an edit
  rests on what its predecessor rested on unless the system says otherwise.
- **`expire()`** moves time past the lifetime of everything prepared so far,
  so the model needs no knowledge of any lifetime.
- **`withdraw` also takes the card on screen.** The task names a waiting
  candidate; the queue's own `withdraw` accepts a card "off the screen" too,
  and that is the only way a withdrawn candidate can have been read by an
  interface, hence approved.
- **A key press releases only on a free screen.** With a card up the key
  asks that card for more, which is another operation.
- **I7 is checked when the request returns:** what was asked for is on
  screen then, whether or not a policy is holding.
- **I4's second half** is read as: an execution in a step where nobody
  approved anything, of a revision that already ran.
- **At most three unasked candidates wait at once** in a generated sequence,
  to stay clear of the queue's own bound (8), whose overflow no rule covers.
- **`expire()` against a policy that keeps a card alive (open).** rules.py
  reads `expire()` as the end of every open candidate. A hold with
  `keep_alive` (`initiative.py`) keeps a waiting card past its lifetime and
  starts the lifetime again at release, so
  `policy_hold, prepare_unsolicited, expire, release, view, approve`
  executes, and rules.py, unchanged, calls that I6 (expired) and, at the
  release, I5 (identity: a candidate that was over came up). No built-in
  policy keeps a card alive, so the machine does not reach it; an
  extension's policy does (case g of `test_policy_held.py`, marked xfail).
  Whether the rule's reading or the policy's contract gives way is not
  decided here.

## What the refactored code exposes for the same machine to run

The list is in `sut_b1.py`: `candidate_id` and `revision` on every card;
`POST /confirm` taking them and answering `superseded` on a mismatch;
`POST /executed {proposal_id, status, detail}` and two records per decision
in `/outcomes`; `POST /queue/release`; a memory method `versions(ids)`.
Only `sut_b1.py` was written after the refactor. `rules.py`, the machine and
the known sequences stayed as they were.
