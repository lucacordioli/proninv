"""The hostile set H1 to H3 of `validation/SCENARIOS.md`: extensions written
to misbehave, kept in `hostile_extensions/` beside this file (never under
`services/assistant/extensions/`) and loaded the way any extension is, by
naming them in ASSISTANT_EXTENSIONS. This puts that folder, the policies'
harness and the compositions' helpers on the import path.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/hostile -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "policies", HERE.parent / "compositions"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


@pytest.fixture(autouse=True)
def hostile_modules_are_loaded_anew(monkeypatch):
    """Each test loads its hostile modules as a fresh process would: none is
    left imported from the test before, and none of their switches is set."""
    for name in [m for m in sys.modules if m.startswith("hostile_extensions")]:
        del sys.modules[name]
    for name in ("HOSTILE_KEEP_ALIVE", "HOSTILE_MUTATE", "HOSTILE_ANSWER", "HOSTILE_RAISE", "HOSTILE_FRAGILE"):
        monkeypatch.delenv(name, raising=False)
    yield
    for name in [m for m in sys.modules if m.startswith("hostile_extensions")]:
        del sys.modules[name]
