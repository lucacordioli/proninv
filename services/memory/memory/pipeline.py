"""Wires DataSource -> Segmenter -> Store writer, the batch way.

The per-episode half is the **Store writer** box and lives in
`store_writer.py`; this module is the loop around it that reads a whole
corpus. `services/memory-api` is the other caller of that same box, and
drives it live instead.

Dataset, segmenter, and store are the three plug-and-play axes (picked
via MemoryConfig/env vars); claim_extractor and role_binder are the fixed
middle, shared across every experiment, overridable directly for tests.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from .config import MemoryConfig
from .datasource import DataSource, get_datasource
from .distill import ClaimExtractor, PassthroughRoleBinder, RoleBinder, StubClaimExtractor
from .episode_store import EpisodeStore, FileEpisodeStore
from .models import Episode
from .segmenter import Segmenter, get_segmenter
from .store import MemoryStore, get_store
from .store_writer import distill_episode

logger = logging.getLogger(__name__)


def run_pipeline(
    config: Optional[MemoryConfig] = None,
    datasource: Optional[DataSource] = None,
    segmenter: Optional[Segmenter] = None,
    claim_extractor: Optional[ClaimExtractor] = None,
    role_binder: Optional[RoleBinder] = None,
    store: Optional[MemoryStore] = None,
    episode_store: Optional[EpisodeStore] = None,
) -> MemoryStore:
    """Every stage is independently overridable (for tests); anything not
    passed explicitly falls back to the env-configured axis choice.
    """
    config = config or MemoryConfig.from_env()
    datasource = datasource or get_datasource(config.dataset)
    segmenter = segmenter or get_segmenter(config.segmenter)
    store = store or get_store(config.store, config)
    claim_extractor = claim_extractor or StubClaimExtractor()
    role_binder = role_binder or PassthroughRoleBinder()
    episode_store = episode_store or FileEpisodeStore(config.episodes_dir)

    rows = datasource.load()
    episodes = segmenter.segment(rows)
    total = len(episodes)
    logger.info("run_pipeline: %d episodes to process (dataset=%s, store=%s)", total, config.dataset, config.store)
    for index, episode in enumerate(episodes, start=1):
        start = time.monotonic()
        distill_episode(episode, claim_extractor, role_binder, store, episode_store)
        logger.info("[%d/%d] episode %s processed in %.1fs", index, total, episode.id, time.monotonic() - start)

    return store
