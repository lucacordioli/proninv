"""Reads the three axis choices, plus each store backend's own settings,
from the environment. Defaults are the wiring-only stubs, so the
pipeline runs out of the box with no configuration at all. Real corpora
and all three real store backends exist; the stub defaults are a
zero-setup starting point, not a placeholder for something missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class MemoryConfig:
    dataset: str = "stub"
    segmenter: str = "event_boundary"
    store: str = "in_memory"

    # Root for this service's persistent state. keyword_dir/vector_db_path
    # default to subpaths under this — change data_dir alone to keep
    # separate experiment runs (e.g. karpathy vs. hybrid) from writing
    # into each other's storage.
    data_dir: str = "./data/memory"
    keyword_dir: str = ""  # "" -> f"{data_dir}/keyword"
    vector_db_path: str = ""  # "" -> f"{data_dir}/vector.db"
    wiki_dir: str = ""  # "" -> f"{data_dir}/wiki"
    screenpipe_db_path: str = ""  # "" -> f"{data_dir}/screenpipe.db"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Subject-matcher similarity floors -- two separate values because
    # they're different metrics, not one number meaning the same thing
    # everywhere. keyword_files: token-overlap F1 (see
    # store/subject_matcher.py). vector_only/hybrid: real BGE cosine
    # similarity (see store/vector_only.py's docstring for its
    # documented limitation). Both defaults were calibrated empirically,
    # not guessed -- see each module's own docstring/tests.
    subject_similarity_threshold: float = 0.6
    # The wiki routes subjects through the same lexical matcher but is
    # its own backend: it must not move when screenpipe's knob is tuned
    # (freeze-knobs exported the tuned 0.7 and every wiki rewrite went
    # cold -- found on 2026-09-09).
    wiki_subject_similarity_threshold: float = 0.6
    subject_embedding_similarity_threshold: float = 0.75

    # Where distill_episode() persists closed episodes for auditability
    # (trace a claim back to the exact source text it came from) --
    # not one of the three experiment axes, always on regardless of
    # MEMORY_STORE. Defaults to a subpath under data_dir too.
    episodes_dir: str = ""  # "" -> f"{data_dir}/episodes"

    def __post_init__(self) -> None:
        if not self.keyword_dir:
            self.keyword_dir = f"{self.data_dir}/keyword"  # was "karpathy": the keyword store never implemented the pattern
        if not self.vector_db_path:
            self.vector_db_path = f"{self.data_dir}/vector.db"
        if not self.wiki_dir:
            self.wiki_dir = f"{self.data_dir}/wiki"
        if not self.screenpipe_db_path:
            self.screenpipe_db_path = f"{self.data_dir}/screenpipe.db"
        if not self.episodes_dir:
            self.episodes_dir = f"{self.data_dir}/episodes"

    def per_store(self) -> "MemoryConfig":
        """The same config with every path under `<data_dir>/runs/<store>/`
        -- one directory per backend, so four evaluation runs keep four
        separate, inspectable sets of artefacts instead of writing over
        each other's episodes and indexes. The evaluation CLIs use this;
        `memory-api` keeps the flat layout. `MEMORY_RUN_DIR` overrides
        the whole thing when a run needs its own name."""
        run_dir = os.environ.get("MEMORY_RUN_DIR") or f"{self.data_dir}/runs/{self.store}"
        return MemoryConfig(
            dataset=self.dataset, segmenter=self.segmenter, store=self.store, data_dir=run_dir,
            embedding_model=self.embedding_model,
            subject_similarity_threshold=self.subject_similarity_threshold,
            wiki_subject_similarity_threshold=self.wiki_subject_similarity_threshold,
            subject_embedding_similarity_threshold=self.subject_embedding_similarity_threshold,
        )

    def fresh(self) -> "MemoryConfig":
        """Wipe this config's run directory so an ingest starts from
        nothing. Every evaluation command calls this before ingesting:
        without it, each run stacked new claims (fresh uuids) and new
        wiki source pages on top of the previous run's, and a second run
        compared a different store from the first. `MEMORY_RUN_KEEP=1`
        skips the wipe for a deliberate resume. Only the store's own
        paths go (keyword files, vector db, wiki, episodes); sibling run
        directories under the same root -- `holdout/`, `supersession/`,
        a domain partition -- are other runs' artefacts and stay. The
        model-call cache lives elsewhere (`MEMORY_LLM_CACHE_DIR`) and is
        never touched."""
        import shutil
        from pathlib import Path

        if os.environ.get("MEMORY_RUN_KEEP") == "1":
            return self
        # The only `rmtree` left in the services (2026-09-25). Two guards,
        # both explicit: the run directory must not be the live flat
        # layout memory-api writes to (MEMORY_DATA_DIR, or its default),
        # and every path about to go must sit INSIDE that run directory --
        # a stray MEMORY_WIKI_DIR pointing at the app's wiki is exactly
        # the config this would otherwise erase. Refusing is an error,
        # not a warning: an evaluation that starts on top of the live
        # store is wrong either way.
        root = Path(self.data_dir).resolve()
        live = Path(os.environ.get("MEMORY_DATA_DIR", "./data/memory")).resolve()
        if root == live:
            raise RuntimeError(
                f"refusing to wipe {root}: it is the live memory layout (MEMORY_DATA_DIR); "
                "evaluation runs use per_store() or MEMORY_RUN_DIR"
            )
        targets = (self.keyword_dir, self.vector_db_path, self.wiki_dir, self.screenpipe_db_path, self.episodes_dir)
        for path in targets:
            resolved = Path(path).resolve()
            if root not in resolved.parents:
                raise RuntimeError(f"refusing to wipe {resolved}: it is outside the run directory {root}")
        for path in targets:
            p = Path(path)
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                for f in (p, *p.parent.glob(p.name + "-*")):   # sqlite plus any -wal/-shm sidecar
                    if f.is_file():
                        f.unlink()
        return self

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        return cls(
            dataset=os.environ.get("MEMORY_DATASET", "stub"),
            segmenter=os.environ.get("MEMORY_SEGMENTER", "event_boundary"),
            store=os.environ.get("MEMORY_STORE", "in_memory"),
            data_dir=os.environ.get("MEMORY_DATA_DIR", "./data/memory"),
            keyword_dir=os.environ.get("MEMORY_KEYWORD_DIR", ""),
            vector_db_path=os.environ.get("MEMORY_VECTOR_DB_PATH", ""),
            wiki_dir=os.environ.get("MEMORY_WIKI_DIR", ""),
            screenpipe_db_path=os.environ.get("MEMORY_SCREENPIPE_DB_PATH", ""),
            embedding_model=os.environ.get("MEMORY_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            subject_similarity_threshold=float(os.environ.get("MEMORY_SUBJECT_SIMILARITY_THRESHOLD", "0.6")),
            wiki_subject_similarity_threshold=float(os.environ.get("MEMORY_WIKI_SUBJECT_SIMILARITY_THRESHOLD", "0.6")),
            subject_embedding_similarity_threshold=float(
                os.environ.get("MEMORY_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD", "0.75")
            ),
            episodes_dir=os.environ.get("MEMORY_EPISODES_DIR", ""),
        )
