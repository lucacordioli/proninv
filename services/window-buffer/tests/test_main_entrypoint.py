"""Smoke test only: importing __main__.py must not execute run_forever()
(the `if __name__ == "__main__":` guard should hold) and the module must
be syntactically valid / import cleanly.
"""

from __future__ import annotations

import importlib


def test_main_module_imports_without_running_the_daemon() -> None:
    module = importlib.import_module("window_buffer.__main__")
    assert hasattr(module, "run_forever")
