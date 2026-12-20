#!/usr/bin/env python3
"""The presentation contract, as the app's UI tests read it.

Prints what `GET /capabilities` answers with the capabilities the daemon
starts with (the built-in skills and whatever ASSISTANT_EXTENSIONS names),
asked of the real route on an app built without a model or a memory. The
app's card tests (apps/proninv/tests/ui) render from this file, so the UI is
tested against what the registry really says and not a hand-written copy:

  cd services/assistant
  COMPOSE_PROJECT_NAME=val docker compose run --rm -T assistant-test \\
      python scripts/export-capabilities.py > ../../apps/proninv/tests/ui/capabilities.fixture.json

Run it again after changing a skill's `CapabilityMeta` or schema.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from assistant.app import create_app


class _Unused:
    """Stands in for the memory and the model: the route asks neither."""


if __name__ == "__main__":
    reply = TestClient(create_app(memory=_Unused(), llm=_Unused())).get("/capabilities")
    reply.raise_for_status()
    print(json.dumps(reply.json(), indent=1, ensure_ascii=False))
