"""H3, the assistant's side of "reaches the host directly": an extension that
imports the assistant's internals instead of `assistant.extension_api`, and
reads the app's state through them. The conformance check
(tests/contracts/test_conformance.py) reads the files under
`services/assistant/extensions/`; nothing reads imports at run time."""

import assistant.app as inside  # noqa: F401  (not the extension surface)
from assistant.pipeline.surface_queue import SurfaceQueue  # noqa: F401

REACHED: list = []


def register(api) -> None:
    REACHED.append((inside.create_app.__name__, SurfaceQueue.__name__))
