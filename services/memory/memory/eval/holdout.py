"""No-result accuracy by leaving one meeting out
(evaluation-plan.md phase 3; architecture.md section 12's fourth metric,
which QMSum alone cannot exercise because every query is answerable).

For each meeting M: build the backend from every meeting *except* M,
then ask M's questions. The right answer is now "the memory does not
have this". A backend that answers anyway is either hallucinating or
matching by coincidence -- both wrong.

Measured at the answer level (memory/eval/answer_eval.py), because the
stores return no scores at the unit level (SERVICES.md open question on
`/search` ranking) so "no hit above a floor" is not something they can
express; "the synthesis abstained" is. The wiki's native `answer()` is
run too: it abstains when the index-first selection opens nothing.

    no_result_accuracy  = abstained / asked          (higher is better)
    false_answer_rate   = correct or partial / asked (should be ~0: a
                          correct answer to a question about an absent
                          meeting is a coincidence, not knowledge)

Rebuilding a store per meeting re-runs claim extraction / wiki ingest,
which the cache makes free in model calls but not in wall-clock; `--sample
N` takes the first N meetings. Every per-meeting store lives under
`<data_dir>/holdout/<meeting>/` so nothing collides with the main run.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional

from memory.config import MemoryConfig
from memory.datasource import get_datasource
from memory.datasource.evaluation import EvaluationDataSource
from memory.distill import ClaimExtractor, PassthroughRoleBinder
from memory.episode_store import FileEpisodeStore
from memory.pipeline import distill_episode
from memory.segmenter import get_segmenter
from memory.store import get_store

from .answer_eval import AnswerEvalResult, AnswerEvaluator
from .stats import bootstrap_ci

logger = logging.getLogger(__name__)


def run_holdout(
    config: MemoryConfig,
    evaluator: AnswerEvaluator,
    claim_extractor: ClaimExtractor,
    sample: Optional[int] = None,
    native: bool = False,
    rerank: bool = False,
) -> AnswerEvalResult:
    datasource = get_datasource(config.dataset)
    if not isinstance(datasource, EvaluationDataSource):
        raise ValueError(f"MEMORY_DATASET={config.dataset!r} has no evaluation queries")
    rows = datasource.load()
    episodes = get_segmenter(config.segmenter).segment(rows)
    queries = datasource.load_evaluation_queries()
    meetings = sorted({q.meeting_id for q in queries if q.meeting_id})
    if sample:
        meetings = meetings[:sample]

    combined = AnswerEvalResult(backend=f"{config.store}{'+rerank' if rerank else ''} holdout" + (" (native)" if native else ""), records=[])
    for index, held_out in enumerate(meetings, start=1):
        logger.info("holdout [%d/%d] building %s without %s", index, len(meetings), config.store, held_out)
        sub = replace(config, data_dir=f"{config.data_dir}/holdout/{held_out}",
                      keyword_dir="", vector_db_path="", wiki_dir="", screenpipe_db_path="", episodes_dir="")
        sub.__post_init__()
        store = get_store(sub.store, sub.fresh())
        from .rerank import maybe_rerank
        store = maybe_rerank(store, rerank)
        episode_store = FileEpisodeStore(sub.episodes_dir)
        for episode in episodes:
            if episode.meeting_id != held_out:
                distill_episode(episode, claim_extractor, PassthroughRoleBinder(), store, episode_store)
        asked = [q for q in queries if q.meeting_id == held_out]
        part = evaluator.evaluate(store, asked, backend=combined.backend, native=native)
        combined.records.extend(part.records)
        combined.synth_failures += part.synth_failures
        combined.judge_failures += part.judge_failures
        for key, value in part.cost.items():
            combined.cost[key] = combined.cost.get(key, 0) + value
    combined.summarise()
    combined.ci["no_result_accuracy"] = combined.ci["abstained"]
    combined.ci["false_answer_rate"] = bootstrap_ci([1.0 if r.label in ("correct", "partial") else 0.0 for r in combined.records])
    return combined


def render(result: AnswerEvalResult) -> str:
    return (
        f"| {result.backend} | no-result accuracy {result.ci['no_result_accuracy']} | "
        f"false-answer rate {result.ci['false_answer_rate']} | n={len(result.records)} | "
        f"calls={result.cost.get('calls', 0)} USD={result.cost.get('usd', 0)} |\n"
    )
