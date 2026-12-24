"""Writes what the assistant answers with when a held card is released, for
the app's half of each composition to render (joined.py says how the halves
are joined): `joined/x1.released.json` and `joined/x2.released.json`.

Each file is the route's own JSON, not a description of it: `card` and
`layout` are `GET /queue`'s live card and its layout at the moment of the
release, `capabilities` is `GET /capabilities` of the same app.

    COMPOSE_PROJECT_NAME=val docker compose run --rm assistant-test python validation/compositions/export_released.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "policies")]

import joined  # noqa: E402


def export(name: str, scenario) -> None:
    patch = pytest.MonkeyPatch()
    try:
        run = scenario(patch)
        if run.released is None:
            sys.exit(f"{name}: no card was released (held: {run.held})")
        path = joined.write_joined(name, {
            "written_by": "services/assistant/validation/compositions/export_released.py",
            "configuration": run.configuration,
            "card": run.released, "layout": run.layout,
            "capabilities": run.rig.client.get("/capabilities").json(),
        })
        print(f"{path.relative_to(HERE)}: {run.released['kind']} {run.released['id']} revision {run.released['revision']}")
    finally:
        patch.undo()


if __name__ == "__main__":
    export("x1.released.json", joined.x1_backend)
    export("x2.released.json", joined.x2_backend)
