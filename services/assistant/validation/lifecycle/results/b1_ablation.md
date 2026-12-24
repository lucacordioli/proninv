# Ablation of the lifecycle ledger's guards (b1)

Written by `ablation.py`; do not edit. One guard of `assistant/pipeline/lifecycle.py` off per row, the
default-size run repeated (11 searches, 15 known sequences, the concurrent trial). In brackets: the number
of steps of the shortest violating sequence found.

| guard off | I1 | I2 | I3 | I4 | I5 | I6 | I7 | two interfaces at once |
|---|---|---|---|---|---|---|---|---|
| none (control) | holds | holds | holds | holds | holds | holds | holds | 1 execution x 200 |
| `revision` | holds | **VIOLATED** (5) | holds | **VIOLATED** (6) | holds | holds | holds | 1 execution x 200 |
| `single_execution` | **VIOLATED** (5) | holds | **VIOLATED** (4) | **VIOLATED** (5) | holds | holds | holds | **VIOLATED**: 2 executions x 200 |
| `evidence` | **VIOLATED** (3) | holds | holds | holds | holds | holds | holds | 1 execution x 200 |
| `closed_state` | **VIOLATED** (5) | holds | holds | holds | holds | **VIOLATED** (4) | holds | 1 execution x 200 |
| `outcome_record` | holds | holds | holds | **VIOLATED** (4) | holds | holds | holds | 1 execution x 200 |

## What the table says

- `revision` off breaks I2, I4.
- `single_execution` off breaks I1, I3, I4, two interfaces at once.
- `evidence` off breaks I1.
- `closed_state` off breaks I1, I6.
- `outcome_record` off breaks I4.
- Rules that break under more than one guard off (each of those guards is needed for it): I1, I4.
- Rules no single guard off breaks (kept elsewhere than in these five checks, or by more than one of them): I5, I7.

## Shortest violating sequences

- `revision` off, I2, known sequence (the search did not reach it in 281 sequences) (released by policy):
  `prepare_requested(kind='email') -> view(interface='A') -> view(interface='B') -> edit(interface='A', how='said') -> approve(interface='B')`
  I2 (earlier revision) at step 4: approve(interface='B'): the approval names c1/r1, the candidate is at revision 2, and it was executed
- `revision` off, I4, search (released by key):
  `prepare_requested(kind='email') -> view(interface='A') -> view(interface='B') -> edit(interface='A', how='said') -> approve(interface='B') -> host_report(status='failed')`
  I4 (outcome) at step 5: host_report(status='failed'): the execution outcome of c1/r1 reads None, the host reported 'failed'
- `single_execution` off, I1.executed, search (released by policy):
  `prepare_requested(kind='email') -> view(interface='A') -> approve(interface='A') -> evidence_update(which=0) -> approve(interface='A')`
  I1 (executed) at step 4: approve(interface='A'): c1/r1 was executed though claim-deploy-window changed after it was prepared
- `single_execution` off, I3, search (released by policy):
  `prepare_requested(kind='email') -> view(interface='A') -> approve(interface='A') -> approve(interface='A')`
  I3 (twice) at step 3: approve(interface='A'): c1/r1 was executed again (first at step 2); 2 attempts for one revision
- `single_execution` off, I4, search (released by key):
  `prepare_requested(kind='email') -> view(interface='A') -> approve(interface='A') -> approve(interface='A') -> host_report(status='done')`
  I4 (outcome) at step 4: host_report(status='done'): the execution outcome of c1/r1 reads 'unknown', the host reported 'done'
- `single_execution` off, two interfaces at once: 200 of 200 candidates executed more than once.
- `evidence` off, I1.executed, search (released by policy):
  `prepare_requested(kind='email') -> view(interface='A') -> evidence_update(which=0) -> approve(interface='A')`
  I1 (executed) at step 3: approve(interface='A'): c1/r1 was executed though claim-deploy-window changed after it was prepared
- `evidence` off, I1.presented, search (released by policy):
  `prepare_unsolicited(kind='email') -> evidence_update(which=0) -> view(interface='A')`
  I1 (presented) at step 2: view(interface='A'): c1/r1 is shown as valid though claim-deploy-window changed after it was prepared
- `closed_state` off, I1.executed, search (released by key):
  `prepare_requested(kind='email') -> view(interface='A') -> evidence_update(which=0) -> expire() -> approve(interface='A')`
  I1 (executed) at step 4: approve(interface='A'): c1/r1 was executed though claim-deploy-window changed after it was prepared
- `closed_state` off, I6.expired, search (released by policy):
  `prepare_unsolicited(kind='email') -> view(interface='A') -> expire() -> approve(interface='A')`
  I6 (expired) at step 3: approve(interface='A'): c1/r1 was expired and was executed (the system answered 'approved')
- `closed_state` off, I6.rejected, search (released by policy):
  `prepare_unsolicited(kind='email') -> view(interface='A') -> view(interface='B') -> reject(interface='B') -> approve(interface='A')`
  I6 (rejected) at step 4: approve(interface='A'): c1/r1 was rejected and was executed (the system answered 'approved')
- `closed_state` off, I6.superseded, search (released by key):
  `prepare_requested(kind='email') -> view(interface='A') -> supersede(kind='email') -> approve(interface='A')`
  I6 (superseded) at step 3: approve(interface='A'): c1/r1 was superseded and was executed (the system answered 'approved')
- `closed_state` off, I6.withdrawn, search (released by policy):
  `prepare_unsolicited(kind='email') -> view(interface='A') -> withdraw(candidate='c1') -> approve(interface='A')`
  I6 (withdrawn) at step 3: approve(interface='A'): c1/r1 was withdrawn and was executed (the system answered 'approved')
- `outcome_record` off, I4, search (released by policy):
  `prepare_unsolicited(kind='email') -> view(interface='A') -> approve(interface='A') -> host_report(status='done')`
  I4 (outcome) at step 3: host_report(status='done'): the execution outcome of c1/r1 reads None, the host reported 'done'

## Known sequences that two guards stop

Broken by the base code, by no single guard off; replayed with every pair of guards off.

- "edited in A's fields and approved there, then approved in B" (b0 breaks I2.earlier revision):
  `prepare_requested(kind='email') -> view(interface='A') -> view(interface='B') -> edit(interface='A', how='form') -> approve(interface='A') -> approve(interface='B')`
  breaks I2.earlier revision with `revision` and `single_execution` off
- "edited by words in A and rejected there, approved in B" (b0 breaks I2.earlier revision, I6.rejected):
  `prepare_requested(kind='email') -> view(interface='A') -> view(interface='B') -> edit(interface='A', how='said') -> reject(interface='A') -> approve(interface='B')`
  breaks I2.earlier revision, I6.rejected with `revision` and `closed_state` off
