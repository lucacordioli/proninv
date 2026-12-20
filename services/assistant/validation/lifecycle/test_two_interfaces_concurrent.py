"""Two interfaces approve the same candidate at the same moment.

The state machine (test_lifecycle_machine.py) approves one interface after
the other. Here both approvals are in flight together: one thread per
interface, let go by a `threading.Barrier`, each with its own HTTP client,
against one candidate both have read. Repeated, and the number of
executions per candidate is counted. I3 allows exactly one.

The distribution is written to `results/<sut>_concurrency.json`.

    LIFECYCLE_TRIALS   candidates approved this way (default 200)
"""

from __future__ import annotations

import json
import os
from collections import Counter

from .conftest import RESULTS
from .driver import INTERFACES, make_driver
from .rules import I3

TRIALS = int(os.environ.get("LIFECYCLE_TRIALS", "") or 200)


def test_two_interfaces_approve_at_the_same_moment(sut: str, ledger) -> None:
    executions: Counter = Counter()
    answers: Counter = Counter()
    driver = make_driver(sut)
    try:
        for _ in range(TRIALS):
            assert driver.prepare_requested("email").made is not None
            for interface in INTERFACES:
                assert driver.view(interface).shown is not None
            both = driver.approve_together(INTERFACES)
            executions[len(both.executions)] += 1
            answers["+".join(sorted(str(both.decision).split("+")))] += 1
        broke = I3(driver.history)
    finally:
        driver.close()

    result = {
        "sut": sut, "trials": TRIALS, "interfaces": list(INTERFACES),
        "executions_per_candidate": {str(n): executions[n] for n in sorted(executions)},
        "answers": dict(sorted(answers.items())),
        "I3_holds": not broke, "I3_violations": len(broke),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{sut}_concurrency.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ledger.concurrency = result

    assert set(executions) <= {1, 2}, f"an approved candidate executed {sorted(executions)} times"
    if sut == "b0":
        # Known: nothing in the base code makes the second approval a no-op.
        assert executions[2] > 0, "the base code is known to execute twice here; if it no longer does, it is not the base code"
    else:
        assert set(executions) == {1}, f"one candidate, one execution: {dict(executions)}"
