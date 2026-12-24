"""Options shared by everything under validation/ (the architectural
validation, 2026-11-15). Nothing here is collected by a plain `pytest`
(`testpaths = ["tests"]`): validation runs only when named.

    --sut=b0    the code as it is at the base commit (default)
    --sut=b1    the refactored code, once it exists
    --sut=b2    architecture v2 with an authorization policy (rule I8)
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser) -> None:
    parser.addoption("--sut", action="store", default="b0", choices=("b0", "b1", "b2"),
                     help="the system under test: b0 = the current code, b1 = the refactored code, b2 = v2 with an authorization policy")


@pytest.fixture(scope="session")
def sut(request) -> str:
    return request.config.getoption("--sut")
