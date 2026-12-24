"""Picks a store by name (env var MEMORY_STORE).

`karpathy_llm_wiki` is the store the application runs: one page per
subject, with what each source says folded into it. `in_memory` is the
zero-dependency stand-in the tests and the default configuration use.
Every factory receives the full MemoryConfig and reads only the fields
relevant to it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .base import MemoryStore
from .in_memory import InMemoryStore
from .karpathy_llm_wiki import KarpathyLLMWikiStore

if TYPE_CHECKING:
    from memory.config import MemoryConfig

_REGISTRY: dict[str, Callable[["MemoryConfig"], MemoryStore]] = {
    "in_memory": lambda config: InMemoryStore(),
    # NOT a MemoryStore: no write(claim), and search() returns pages; see
    # store/karpathy_llm_wiki.py for why it cannot satisfy the contract.
    "karpathy_llm_wiki": lambda config: KarpathyLLMWikiStore(
        directory=config.wiki_dir,
        folder=_wiki_folder(),
        subject_similarity_threshold=config.wiki_subject_similarity_threshold,
        reviewer=_wiki_reviewer(),
    ),
}


def _wiki_folder():
    """The wiki's model boundary, wired the same way `LLMClaimExtractor`
    is in `memory-api`: the cache lives at
    `MEMORY_LLM_CACHE_DIR`. Before this existed the registry built the
    store with a default `Folder()` -- no cache -- so the documented
    "reproducible via cache" property was true in tests and false in
    every real run, and every rerun repaid the whole ingest.
    """
    from memory.wiki.fold import Folder

    cache_dir = os.environ.get("MEMORY_LLM_CACHE_DIR")
    return Folder(cache_dir=Path(cache_dir) if cache_dir else None)


def _wiki_reviewer():
    """Who reviews each source's takeaways before they are committed --
    the gist's "discusses key takeaways with you". `MEMORY_WIKI_REVIEW`:
    unset or `batch` approves everything (a corpus run); `cli` prints
    each proposal and reads one line of instructions from stdin (a
    manual run, or showing someone how the wiki is steered)."""
    from memory.wiki.review import approve_all, cli_reviewer

    mode = os.environ.get("MEMORY_WIKI_REVIEW", "batch")
    if mode == "cli":
        return cli_reviewer
    if mode != "batch":
        raise ValueError(f"MEMORY_WIKI_REVIEW must be 'batch' or 'cli', got {mode!r}")
    return approve_all


def get_store(name: str, config: "MemoryConfig") -> MemoryStore:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown MEMORY_STORE {name!r}; available: {available}") from None
    return factory(config)
