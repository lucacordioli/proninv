"""The ledger: what a call cost, read from the provider's own numbers.

Before 2026-09-23 it recorded prompt and completion tokens only, so the
cached slice (a tenth of the price on Azure) was billed at the full rate
and a run served from the local disk cache looked like a run that did
less work. Both are now rows of their own.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from memory.wiki.fold import Folder, _ledger, _ledger_dir, ledger_line
from test_wiki_fold import calls, episode  # noqa: F401 - fixtures


def reply(prompt=2000, cached=1536, completion=120, reasoning=0):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        ),
    )


def test_a_row_carries_the_cached_slice_and_the_provider_s_own_cost() -> None:
    line = ledger_line("memory.wiki", "azure/gpt-5-nano", "PageUpdate", reply(reasoning=64))
    assert line["prompt_tokens"] == 2000 and line["cached_tokens"] == 1536
    assert line["completion_tokens"] == 120 and line["reasoning_tokens"] == 64
    assert line["who"] == "memory.wiki" and line["what"] == "PageUpdate"
    assert isinstance(line["usd"], float) and "cache" not in line


def test_a_local_model_without_the_detail_fields_still_writes_a_row() -> None:
    bare = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=900, completion_tokens=80, completion_tokens_details=None))
    line = ledger_line("ollama_chat/gemma3:4b", "ollama_chat/gemma3:4b", "PageUpdate", bare)
    assert line["cached_tokens"] == 0 and line["reasoning_tokens"] == 0 and line["prompt_tokens"] == 900


def test_a_disk_cache_hit_is_its_own_row(tmp_path: Path) -> None:
    _ledger("azure/gpt-5-nano", "PageUpdate", None, tmp_path, cache="disk")
    line = json.loads((tmp_path / "ledger.jsonl").read_text().strip())
    assert line["cache"] == "disk" and line["prompt_tokens"] == 0 and line["usd"] == 0.0


def test_without_a_cache_dir_nothing_is_written_anywhere(tmp_path: Path, monkeypatch) -> None:
    """Tests and scripts run with no cache dir; they used to append to
    whatever `.local/cache` was relative to the working directory, which
    is how hundreds of `test/model` rows reached the repository's ledger."""
    monkeypatch.delenv("MEMORY_LLM_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert _ledger_dir(None) is None
    _ledger("test/model", "PageUpdate", reply(), None)
    assert list(tmp_path.rglob("ledger.jsonl")) == []

    monkeypatch.setenv("MEMORY_LLM_CACHE_DIR", str(tmp_path / "c"))
    _ledger("test/model", "PageUpdate", reply(), None)
    assert (tmp_path / "c" / "ledger.jsonl").exists()


def test_the_conventions_lead_the_system_prompt_so_every_call_shares_one_prefix() -> None:
    """The provider caches an exact prefix; with the task prompt first,
    each call type had its own and the conventions were paid every time."""
    folder = Folder(model="test/model", conventions="CONVENTION ONE\nCONVENTION TWO")
    system = folder._system("Your task is to route the episode.")
    assert system.startswith("The wiki's conventions")
    assert system.index("CONVENTION ONE") < system.index("Your task is to route")
    assert Folder(model="test/model", conventions="  ")._system("bare") == "bare"


def test_the_shared_excerpt_leads_a_rewrite_and_the_page_follows(calls) -> None:  # noqa: F811
    calls.reply = json.dumps({"body": "the page", "links": []})
    Folder(model="test/model").rewrite("the deploy window", "old body", episode())
    user = calls.kwargs[0]["messages"][1]["content"]
    assert user.index("deploy moved to friday") < user.index("Page subject:")


def _cost_script():
    """scripts/cost.py is a script, not a package; load it by path."""
    import importlib.util

    here = Path(__file__).resolve().parents[3] / "scripts" / "cost.py"
    spec = importlib.util.spec_from_file_location("cost_script", here)
    module = importlib.util.module_from_spec(spec)
    import sys

    argv = sys.argv
    sys.argv = ["cost.py", "--ledger", "/nonexistent"]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


def test_the_cost_script_bills_the_cached_slice_at_a_tenth() -> None:
    cost = _cost_script()
    row = {"model": "azure/gpt-5-nano", "prompt_tokens": 2000, "cached_tokens": 1536, "completion_tokens": 120, "reasoning_tokens": 0}
    fresh = {**row, "cached_tokens": 0}
    assert cost.cost_of(row) < cost.cost_of(fresh)
    # 464 fresh + 1536 cached input, 120 output
    assert cost.cost_of(row) == pytest.approx(464 * 0.05e-6 + 1536 * 0.005e-6 + 120 * 0.40e-6)
    # the provider's own figure wins when the row carries one
    assert cost.cost_of({**row, "usd": 0.5}) == 0.5
