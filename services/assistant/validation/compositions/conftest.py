"""The compositions X1 and X2 of `validation/SCENARIOS.md` reuse the policies'
harness (`validation/policies/harness.py`: the app as the daemon builds it, an
injected clock, a counting memory). It is put on the import path here, since
pytest only does so for a folder it collects tests from.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python -m pytest validation/compositions -q
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "policies"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
