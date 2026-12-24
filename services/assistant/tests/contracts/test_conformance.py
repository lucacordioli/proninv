"""Conformance of the extension boundary (`assistant/extension_api.py`,
architecture.md section 9; not a box on a diagram): which way the imports go.
Part of the frozen core.

- Every module under `services/assistant/extensions/` takes from the
  `assistant` package only `assistant.extension_api`
  (`from assistant.extension_api import ...`, or
  `from assistant import extension_api`). Anything else it needs from the core
  is missing from that module, and adding it is a core change.
- No module under `assistant/` imports from `extensions`: the core does not
  know an extension by name; it loads what ASSISTANT_EXTENSIONS names.

Read from the source (the AST), so a module that cannot be imported is still
checked. An import built from a string at run time is seen only when the name
is written out (`import_module("assistant.models")`).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[2]
EXTENSIONS = sorted(p for p in (SERVICE / "extensions").rglob("*.py") if "__pycache__" not in p.parts)
CORE = sorted(p for p in (SERVICE / "assistant").rglob("*.py") if "__pycache__" not in p.parts)
ALLOWED = "assistant.extension_api"


def imported(path: Path) -> list[tuple[int, str]]:
    """Every module a file imports, absolute, with its line: `import a.b`,
    `from a import b` (as both `a` and `a.b`) and a written-out
    `import_module("a.b")` / `__import__("a.b")`."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found += [(node.lineno, f"{node.module}.{alias.name}") for alias in node.names]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__"):
            found += [(node.lineno, arg.value) for arg in node.args[:1] if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
    return found


def within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def test_the_extensions_folder_is_there_and_outside_the_package() -> None:
    assert (SERVICE / "extensions" / "__init__.py").is_file() and not (SERVICE / "assistant" / "extensions").exists()


@pytest.mark.parametrize("path", EXTENSIONS, ids=lambda p: str(p.relative_to(SERVICE)))
def test_an_extension_imports_from_the_core_only_the_extension_api(path: Path) -> None:
    beyond = [f"line {line}: {module}" for line, module in imported(path) if within(module, "assistant") and not within(module, ALLOWED)]
    assert not beyond, (f"{path.relative_to(SERVICE)} reaches into the core past {ALLOWED}: {'; '.join(beyond)}. "
                        f"What an extension may use is re-exported there; a name it lacks is a change to the core.")


@pytest.mark.parametrize("path", CORE, ids=lambda p: str(p.relative_to(SERVICE)))
def test_the_core_imports_no_extension(path: Path) -> None:
    known = [f"line {line}: {module}" for line, module in imported(path) if within(module, "extensions")]
    assert not known, f"{path.relative_to(SERVICE)} names an extension: {'; '.join(known)}"


def test_the_check_sees_every_way_an_import_is_written(tmp_path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text("import assistant.models as m\nfrom assistant import app, extension_api\nfrom assistant.extension_api import Decision\n"
                     "from assistant.pipeline.initiative import Signals\nfrom . import sibling\nimport importlib\n"
                     "importlib.import_module('assistant.action')\n__import__('extensions.x')\n")
    modules = [module for _, module in imported(probe)]
    assert modules == ["assistant.models", "assistant.app", "assistant.extension_api", "assistant.extension_api.Decision",
                       "assistant.pipeline.initiative.Signals", "importlib", "assistant.action", "extensions.x"]
    assert [m for m in modules if within(m, "assistant") and not within(m, ALLOWED)] == \
        ["assistant.models", "assistant.app", "assistant.pipeline.initiative.Signals", "assistant.action"]
