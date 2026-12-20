"""`python -m memory.eval tune` -- each backend's knob, chosen on the
development split with the same budget, then frozen.

Before this, only the floor was chosen on `val`; the subject-match
thresholds (0.6 token-F1, 0.75 cosine) and the wiki's `select_k` were
set by hand, which is tuning on nothing or on test. One knob per
backend, one small grid, one objective for all: provenance P@1 on the
development split (the card, judged by turn overlap -- no model call,
no length bias). Ties keep the default. The chosen value is printed as
the `.env` line to freeze before the test run.

    screenpipe          MEMORY_SUBJECT_SIMILARITY_THRESHOLD            0.5 / 0.6 / 0.7
    vector_only, hybrid MEMORY_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD  0.70 / 0.75 / 0.80
    karpathy_llm_wiki   MEMORY_WIKI_SELECT_K                           3 / 5 / 8

Each grid point is a full build under `<run>/tune/<knob>=<value>/`
(ingest is cached, so a rebuild costs nothing after the first), kept
like every other run directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

from memory.config import MemoryConfig
from memory.datasource import get_datasource
from memory.distill import PassthroughRoleBinder
from memory.episode_store import FileEpisodeStore
from memory.evaluate import evaluate, get_relevance_judge
from memory.pipeline import distill_episode
from memory.segmenter import get_segmenter
from memory.store import get_store

GRIDS: dict[str, tuple[str, str, list]] = {
    # store -> (config field or "" for env-only, env name, grid)
    "screenpipe": ("subject_similarity_threshold", "MEMORY_SUBJECT_SIMILARITY_THRESHOLD", [0.5, 0.6, 0.7]),
    "vector_only": ("subject_embedding_similarity_threshold", "MEMORY_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD", [0.70, 0.75, 0.80]),
    "hybrid": ("subject_embedding_similarity_threshold", "MEMORY_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD", [0.70, 0.75, 0.80]),
    "karpathy_llm_wiki": ("", "MEMORY_WIKI_SELECT_K", [3, 5, 8]),
}


@dataclass
class TunePoint:
    value: object
    precision_at_1: float
    hit_rate: float
    n: int


@dataclass
class TuneResult:
    store: str
    env_name: str
    default: object
    points: list[TunePoint]
    chosen: object

    def env_line(self) -> str:
        return f"{self.env_name}={self.chosen}"


def run_tune(config: MemoryConfig, claim_extractor, split: str = "val", k: int = 5, grid: list | None = None) -> TuneResult:
    if config.store not in GRIDS:
        raise ValueError(f"no knob to tune for {config.store!r}; known: {sorted(GRIDS)}")
    field, env_name, default_grid = GRIDS[config.store]
    grid = grid or default_grid
    default = getattr(config, field) if field else int(os.environ.get(env_name, "5"))

    saved = {key: os.environ.get(key) for key in ("MEMORY_QMSUM_SPLIT", "MEMORY_QMSUM_MEETING", env_name)}
    os.environ["MEMORY_QMSUM_SPLIT"] = split
    os.environ["MEMORY_QMSUM_MEETING"] = os.environ.get("MEMORY_QMSUM_DEV_MEETING", "")
    try:
        source = get_datasource(config.dataset)
        rows = source.load()
        queries = source.load_evaluation_queries()
        if not queries:
            raise ValueError(f"tune: split {split!r} has no queries")
        episodes = get_segmenter(config.segmenter).segment(rows)
        judge = get_relevance_judge("provenance")
        points: list[TunePoint] = []
        for value in grid:
            sub = replace(config, data_dir=f"{config.data_dir}/tune/{env_name}={value}",
                          keyword_dir="", vector_db_path="", wiki_dir="", screenpipe_db_path="", episodes_dir="",
                          **({field: value} if field else {}))
            sub.__post_init__()
            sub.fresh()
            os.environ[env_name] = str(value)
            store = get_store(sub.store, sub)
            episode_store = FileEpisodeStore(sub.episodes_dir)
            for episode in episodes:
                distill_episode(episode, claim_extractor, PassthroughRoleBinder(), store, episode_store)
            res = evaluate(store, queries, k=k, relevance_threshold=0.2, relevance_judge=judge)
            points.append(TunePoint(value, res.precision_at_1, res.hit_rate_at_k, res.num_queries))
    finally:
        for key, val in saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    best = max(p.precision_at_1 for p in points)
    winners = [p.value for p in points if p.precision_at_1 == best]
    chosen = default if default in winners else winners[0]
    return TuneResult(config.store, env_name, default, points, chosen)


def render(result: TuneResult, split: str) -> str:
    rows = [f"| {result.env_name} ({result.store}, on {split}) | P@1 | hit-rate@k | n |", "|---|---|---|---|"]
    for p in result.points:
        mark = " ←" if p.value == result.chosen else ""
        rows.append(f"| {p.value}{mark} | {p.precision_at_1:.3f} | {p.hit_rate:.3f} | {p.n} |")
    rows.append(f"\nfreeze in .env before the test run:  {result.env_line()}")
    return "\n".join(rows) + "\n"
