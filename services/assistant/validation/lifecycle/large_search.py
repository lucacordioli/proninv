"""The larger search: the same machine, known sequences and concurrent trial
as a default run, with twenty times the generated sequences, kept apart from
the default-size results.

Not collected by a run of the folder (its name is not `test_*.py`); run it by
name, from `services/assistant`:

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test \
        python -m pytest validation/lifecycle/large_search.py -q --sut=b1

It adds no test of its own. The tests of `test_lifecycle_machine.py` and
`test_two_interfaces_concurrent.py` are imported, so pytest collects them
here a second time, and the two things that say where a result is written
are replaced for this module only: the `ledger` fixture (its file) and the
`RESULTS` name the concurrent test writes under. Everything lands in
`results/large/<sut>_counterexamples.json` and `<sut>_concurrency.json`;
`results/<sut>_*.json` are not opened. A second run merges over the first,
as the ledger always does.

Runs with `--sut=b1` only (anything else is skipped: the base code's results
are on record and are not run again on the refactored tree).

Switch of this script (environment, read once, before the machine is
imported):

    LIFECYCLE_EXAMPLES   sequences generated per search here (default 4000;
                         the machine's own default is 200)

About 55 minutes for the 11 searches at 4000 (about 58 000 sequences and
900 000 steps); the result file's `settings.max_examples` says what a run
used.
"""

from __future__ import annotations

import os

os.environ["LIFECYCLE_EXAMPLES"] = os.environ.get("LIFECYCLE_EXAMPLES", "").strip() or "4000"

import pytest  # noqa: E402

from . import test_two_interfaces_concurrent as concurrent  # noqa: E402
from .conftest import _KEY, RESULTS, Ledger  # noqa: E402
from .core_state import CORE  # noqa: E402
from .test_lifecycle_machine import (  # noqa: E402,F401  (collected here a second time)
    known, test_known_double_execution, test_known_sequences, test_rule,
)
from .test_two_interfaces_concurrent import test_two_interfaces_approve_at_the_same_moment  # noqa: E402,F401

LARGE = RESULTS / "large"


@pytest.fixture(scope="session")
def ledger(request, sut) -> Ledger:
    """The run's ledger, writing under `results/large/`."""
    if sut != "b1":
        pytest.skip("the larger search runs on the refactored code only (--sut=b1)")
    LARGE.mkdir(parents=True, exist_ok=True)
    made = Ledger(sut)
    made.path = LARGE / f"{sut}_counterexamples.json"
    # Which core this ran on (core_state.py), kept where the ledger keeps its notes.
    made.notes["core"] = f"{CORE['package']} sha256 {CORE['sha256']} ({CORE['files']} files)"
    request.config.stash[_KEY] = made
    return made


@pytest.fixture(autouse=True)
def _results_under_large(monkeypatch) -> None:
    # The concurrent test writes `RESULTS / <sut>_concurrency.json` itself.
    monkeypatch.setattr(concurrent, "RESULTS", LARGE)
