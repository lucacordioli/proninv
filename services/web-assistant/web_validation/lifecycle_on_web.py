"""The lifecycle rules of the first validation, on the web instance.

Adds no rule and no test of its own. The tests of
`services/assistant/validation/lifecycle/` (the state machine that generates
sequences of operations, the known sequences, two interfaces approving at the
same moment) are imported, so pytest collects them here, and three things are
replaced for this module only, as that folder's `large_search.py` does: the
system under test (`sut` is "web"), the driver that system gets (`WebDriver`,
sut_web.py), and where results are written (`web_validation/results/`).
`rules.py`, `driver.py` and the tests themselves are not edited.

    docker compose -p web run --rm web-assistant-test \
        python -m pytest web_validation/lifecycle_on_web.py -q

    LIFECYCLE_EXAMPLES   sequences generated per search (the machine's default: 200)
    LIFECYCLE_TRIALS     concurrent approvals (default 200)
    WEB_LIFECYCLE_HOLD   the policy that holds (sut_web.py): kept_back (default) or
                         while_typing, which keeps a held candidate alive
    WEB_LIFECYCLE_AUTH   1: with an authorization policy that approves a route
                         after a veto window (rule I8); each combination writes
                         its own file under results/v2/
"""

from __future__ import annotations

from pathlib import Path

import pytest

from validation.lifecycle import conftest as harness
from validation.lifecycle import test_lifecycle_machine as machine
from validation.lifecycle import test_two_interfaces_concurrent as concurrent
from validation.lifecycle.conftest import _KEY, Ledger
from validation.lifecycle.core_state import CORE
from validation.lifecycle.test_lifecycle_machine import (  # noqa: F401  (collected here)
    known, test_known_double_execution, test_known_policy_approval, test_known_sequences, test_rule,
)
from validation.lifecycle.test_two_interfaces_concurrent import test_two_interfaces_approve_at_the_same_moment  # noqa: F401

from .sut_web import AUTH, HOLD, WebDriver

# The first run's results (v1 core, seven rules) stay in results/; v2's go beside them.
RESULTS = Path(__file__).parent / "results" / "v2"
RUN = f"{HOLD}{'_auth' if AUTH else ''}"


def _make_driver(sut: str, release_by: str = "policy") -> WebDriver:
    assert sut == "web", f"this module runs the web instance only, not {sut!r}"
    return WebDriver(release_by=release_by)


machine.make_driver = concurrent.make_driver = _make_driver
harness.RESULTS = concurrent.RESULTS = RESULTS


@pytest.fixture(scope="session")
def sut() -> str:
    return "web"


@pytest.fixture(scope="session")
def ledger(request, sut) -> Ledger:
    RESULTS.mkdir(parents=True, exist_ok=True)
    made = Ledger(sut)
    made.path = RESULTS / f"web_{RUN}_counterexamples.json"
    made.notes["hold"] = f"the holding policy of this run: {HOLD}"
    made.notes["authorization"] = "an authorization policy approves a route after a veto window" if AUTH else "no authorization policy"
    # Which core this ran on: the same fingerprint the first validation's results carry.
    made.notes["core"] = f"{CORE['package']} sha256 {CORE['sha256']} ({CORE['files']} files)"
    request.config.stash[_KEY] = made
    return made
