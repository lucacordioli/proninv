"""Reads the two axis choices (segmenter, store), plus each store
backend's own settings, from the environment. The defaults need no
configuration at all: a zero-setup starting point, not a placeholder for
something missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class MemoryConfig:
    segmenter: str = "event_boundary"
    store: str = "in_memory"

    # Root for this service's persistent state; the paths below default
    # to subpaths under it.
    data_dir: str = "./data/memory"
    wiki_dir: str = ""  # "" -> f"{data_dir}/wiki"

    # Similarity floor of the wiki's subject matcher (token-overlap F1,
    # see store/subject_matcher.py); calibrated empirically, not guessed.
    wiki_subject_similarity_threshold: float = 0.6

    # Where distill_episode() persists closed episodes for auditability
    # (trace a claim back to the exact source text it came from) --
    # not one of the axes, always on regardless of MEMORY_STORE.
    # Defaults to a subpath under data_dir too.
    episodes_dir: str = ""  # "" -> f"{data_dir}/episodes"

    def __post_init__(self) -> None:
        if not self.wiki_dir:
            self.wiki_dir = f"{self.data_dir}/wiki"
        if not self.episodes_dir:
            self.episodes_dir = f"{self.data_dir}/episodes"

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        return cls(
            segmenter=os.environ.get("MEMORY_SEGMENTER", "event_boundary"),
            store=os.environ.get("MEMORY_STORE", "in_memory"),
            data_dir=os.environ.get("MEMORY_DATA_DIR", "./data/memory"),
            wiki_dir=os.environ.get("MEMORY_WIKI_DIR", ""),
            wiki_subject_similarity_threshold=float(os.environ.get("MEMORY_WIKI_SUBJECT_SIMILARITY_THRESHOLD", "0.6")),
            episodes_dir=os.environ.get("MEMORY_EPISODES_DIR", ""),
        )


def cache_salt() -> str:
    """'' when unset; otherwise a suffix that changes every model-call
    cache key, so `MEMORY_LLM_CACHE_SALT=1,2,3` in turn gives three
    independent builds of the same store under the same cache directory."""
    salt = os.environ.get("MEMORY_LLM_CACHE_SALT", "").strip()
    return f"\x00salt={salt}" if salt else ""
