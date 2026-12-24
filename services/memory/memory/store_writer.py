"""The **Store writer** box -- "episode + claims + frames"
(memory-architecture.svg).

The last step of DISTIL: take one closed episode, persist it, extract its
claims, bind roles, and write each claim through the store. Everything
before it in the diagram produces material; this is what commits it.

It lives in its own module because it is a box. Its caller is
`services/memory-api`'s live incremental segmenter, which hands it each
episode as it closes.
"""

from __future__ import annotations

from typing import Optional

from .distill import ClaimExtractor, RoleBinder
from .episode_store import EpisodeStore
from .models import Episode
from .store import MemoryStore


def distill_episode(
    episode: Episode,
    claim_extractor: ClaimExtractor,
    role_binder: RoleBinder,
    store: MemoryStore,
    episode_store: Optional[EpisodeStore] = None,
) -> None:
    """The DISTIL -> Store writer step for one closed episode, called by
    services/memory-api's live, incremental segmentation.

    `episode_store`, when given, persists the episode BEFORE claim
    extraction -- durability-first, so the source text is on disk even
    if extraction itself were to fail. Optional and defaults to `None`
    (skip persistence) for backward compatibility with existing callers/
    tests; both real call sites below pass a real one by default.
    """
    if episode_store is not None:
        episode_store.put(episode)

    # A representation whose ingest unit is the SOURCE, not the claim,
    # takes the episode whole. `karpathy_llm_wiki` is the one that does:
    # the gist reads a document and updates ten to fifteen pages from it,
    # which has no per-claim equivalent. Claim extraction is skipped
    # entirely for those -- the representation does its own reading.
    ingest_episode = getattr(store, "ingest_episode", None)
    if callable(ingest_episode):
        ingest_episode(episode)
        return

    for claim in claim_extractor.extract(episode):
        store.write(role_binder.bind(claim))
