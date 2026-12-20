"""The freeze of the core (services/assistant/validation/SCENARIOS.md): after
the freeze, every extension is implemented without touching a core file, and a
change one needs is an escape that is logged and reported.

Runs the `verify` of experiments/architectural-validation/tools/manifest.py:
one sha256 per core file, compared with the manifest written at the freeze.
Skips, saying so, while no manifest exists (before the freeze). Lives here,
beside the architecture map, because this image is the one that holds every
core root (the service images hold their own package only); it is itself a
core file (`CORE_ROOTS`), like the contract suites.

    cd tests && COMPOSE_PROJECT_NAME=val docker compose run --rm --build architecture-map-test python -m pytest -q

`--build`: the image copies the tree, so an unrebuilt image checks old files.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "experiments" / "architectural-validation" / "tools" / "manifest.py"


def _manifest():
    spec = importlib.util.spec_from_file_location("core_manifest", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_core_root_is_there() -> None:
    """A root missing from this image would read as every file of it removed."""
    tool = _manifest()
    missing = [root for root in tool.CORE_ROOTS if not (tool.REPO / root).exists()]
    assert not missing, f"core roots not found under {tool.REPO}: {missing} (tests/Dockerfile copies them)"
    assert tool.CORE_ROOTS["apps/proninv/src"] == ("skills",) and tool.CORE_ROOTS["apps/proninv/ui"] == ("adapters",), \
        "host skills and views are where extensions live: not core"
    files = {str(p.relative_to(tool.REPO)) for p in tool.core_files()}
    assert {"tests/test_core_freeze.py", "services/assistant/tests/contracts/test_capability_contract.py",
            "services/assistant/tests/contracts/test_policy_contract.py", "services/assistant/tests/contracts/test_conformance.py",
            "apps/proninv/tests/ui/contracts/view_contract.test.js", "apps/proninv/tests/ui/contracts/conformance.test.js",
            "services/assistant/assistant/extension_api.py", "apps/proninv/ui/card.js"} <= files
    assert not any(f.startswith(("apps/proninv/ui/adapters/", "apps/proninv/src/skills/", "services/assistant/extensions/")) for f in files)


def test_no_core_file_changed_since_the_freeze(capsys) -> None:
    tool = _manifest()
    if not tool.DEFAULT.is_file():
        pytest.skip(f"no freeze manifest yet ({tool.DEFAULT.relative_to(tool.REPO)}): the core is not frozen; "
                    f"`python3 experiments/architectural-validation/tools/manifest.py write` freezes it")
    assert set(json.loads(tool.DEFAULT.read_text())["roots"]) == set(tool.CORE_ROOTS), "the manifest was written for other roots than the tool's"
    differ = tool.verify(tool.DEFAULT)
    report = capsys.readouterr().out
    assert differ == 0, f"core files differ from the freeze (an escape: log it in ESCAPE-LOG.md):\n{report}"
