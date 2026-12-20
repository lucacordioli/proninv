"""Retrieval-quality evaluation harness (architecture.md section 12):
Precision@k, Recall@k, MRR, F1@k, run against whichever `MEMORY_DATASET`
also implements `EvaluationDataSource` (currently: `qmsum`).

Two relevance judges exist, selected via `MEMORY_EVAL_JUDGE`/`--judge`
(default `lexical`, backward-compatible):

- `lexical` (`lexical_overlap_f1`): token-overlap F1 between a returned
  Claim's text and the ground-truth `relevant_text` (QMSum's abstractive
  `answer` field), NOT BGE-embedding similarity. `vector_only`/`hybrid`
  already use BGE to *retrieve* -- using the same embedding to *judge*
  relevance would bias the comparison in their favor over
  `keyword_files` (pure keyword). Token overlap also fits the ground
  truth itself: `answer` is abstractive, paraphrased prose, not a
  verbatim transcript excerpt, so exact substring matching would be far
  too strict for any backend. Known limitation, found by manually
  spot-checking a real run (see `.local/qmsum-3way-experiment-results.md`):
  generic shared words (e.g. "decided", "system") fool this judge into
  false positives just as easily as genuinely shared specific words
  (e.g. "DARPA") -- no threshold value fixes this, since it's a property
  of the judge, not the retrieval.
- `provenance` (`provenance_overlap_f1`): turn-index-range overlap
  between a Claim's source episode (`meeting_id`/`turn_start`/
  `turn_end`) and the query's ground-truth `relevant_text_span`
  (`meeting_id`/`relevant_spans`) -- the mechanism architecture.md
  section 13 actually prescribes ("used directly as relevance
  judgements"), and immune to the lexical judge's generic-word
  confusion since it never looks at word overlap at all. Coarser in a
  different way: a claim's provenance is its *entire parent episode's*
  turn range (claim text is LLM-rewritten, not a verbatim sub-span), so
  every claim from one episode is scored identically.

Precision@k divides by `k`, not by the number of results the store
happened to return. That distinction is not cosmetic in a cross-store
comparison: `KeywordFilesStore.search()` returns only claims with a
keyword overlap > 0, so it can come back with fewer than `k` results and
then be scored against a smaller denominator, while `vector_only`/
`hybrid` rank the whole corpus and so always fill every slot. Dividing by
`len(results)` therefore scored the same single relevant claim higher for
one backend than for another, purely because of how many candidates each
one bothered to return -- a property of the store's search contract, not
of its retrieval quality.

`f1_at_k` is the harmonic mean of the *aggregate* precision and the
*aggregate* recall (mean-of-precisions against mean-of-recalls), i.e. the
macro-averaged form. It is NOT the mean of the per-query F1 scores, which
is what the name suggests to most readers; the two are not equal and can
differ substantially.

Recall@k here is really a *hit rate*: QMSum gives one ground-truth
answer per query, not a labeled set of relevant documents, so "recall"
can only mean "did at least one of the top-k results match it at all",
not "what fraction of all relevant items were retrieved". This applies
to both judges equally.

No-result accuracy (architecture.md section 12's fourth metric -- did
the system correctly return nothing for a query with no real answer) is
NOT measured here: QMSum's `specific_query_list` only contains
answerable queries. `memory.eval.holdout` measures it by leaving one
meeting out.

Since the evaluation audit (docs/experiments/memory/evaluation-audit.md)
this harness scores `SearchHit`s, not `Claim`s: a hit carries every
source it draws on, so a wiki page built from three episodes is judged
against all three (`memory/eval/hits.py`). Three judges exist
(`lexical`, `lexical-idf`, `provenance` -- `memory/eval/judges.py`); every
metric comes with a paired-bootstrap 95% interval; several thresholds
can be reported at once; `--repeat 2` refuses to report a number that
does not reproduce; and the run's calls, tokens, USD and seconds are
printed beside the quality numbers.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import MemoryConfig
from .cost_estimate import estimate_cost, estimate_wiki_cost
from .datasource import get_datasource
from .datasource.evaluation import EvaluationDataSource, EvaluationQuery
from .distill import ClaimExtractor, LLMClaimExtractor, PassthroughRoleBinder, RoleBinder, StubClaimExtractor
from .distill.llm_claim_extractor import DEFAULT_MODEL
from .episode_store import EpisodeStore, FileEpisodeStore
from .eval import judges as _judges
from .eval.hits import SearchHit, as_hit, search_hits
from .eval.meter import Meter
from .eval.stats import Interval, bootstrap_ci, mean
from .models import Claim
from .pipeline import distill_episode
from .segmenter import get_segmenter
from .store import MemoryStore, get_store

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

RelevanceJudge = Callable[[SearchHit, EvaluationQuery], float]


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _set_overlap_f1(set_a: set, set_b: set) -> float:
    """Kept for callers; the maths now lives in `memory.eval.judges`."""
    return _judges.set_f1(set_a, set_b)


def lexical_overlap_f1(a: str, b: str) -> float:
    """Token-overlap F1 between two free-text strings -- the `lexical`
    relevance judge (see module docstring)."""
    return _judges.set_f1(_tokens(a), _tokens(b))


def provenance_overlap_f1(unit, query: EvaluationQuery) -> float:
    """Turn-index-range overlap F1 -- the `provenance` relevance judge
    (see module docstring), taken as the best over the hit's sources.
    Accepts a `Claim` (one source) or a `SearchHit` (many).
    """
    return _judges.provenance(as_hit(unit), query)


_JUDGES: dict[str, RelevanceJudge] = {
    "lexical": lambda unit, query: lexical_overlap_f1(as_hit(unit).text, query.relevant_text),
    # Pre-registration amendment 3: `provenance` is containment (share of
    # the hit's own turns inside the relevant span); the earlier F1 form
    # stays selectable for reference.
    "provenance": _judges.provenance_containment,
    "provenance-f1": provenance_overlap_f1,
}


def get_relevance_judge(name: Optional[str] = None, idf: Optional[_judges.IdfWeights] = None) -> RelevanceJudge:
    """Resolves `MEMORY_EVAL_JUDGE`/`--judge` (default `lexical`,
    backward-compatible) to the matching judge function. `lexical-idf`
    needs the corpus' IDF weights (`memory.eval.judges.idf_from_rows`).
    """
    name = name or os.environ.get("MEMORY_EVAL_JUDGE", "lexical")
    if name == "lexical-idf":
        if idf is None:
            raise ValueError("lexical-idf needs IdfWeights built from the corpus (run_evaluation builds them)")
        return _judges.lexical_idf(idf)
    try:
        return _JUDGES[name]
    except KeyError:
        raise ValueError(f"unknown MEMORY_EVAL_JUDGE {name!r}; available: {', '.join([*_JUDGES, 'lexical-idf'])}") from None


@dataclass
class EvaluationResult:
    num_queries: int
    precision_at_k: float
    recall_at_k: float          # a hit-rate: one ground truth per query. See `hit_rate_at_k`.
    mrr: float
    f1_at_k: float
    relevance_threshold: float
    k: int
    # Per-query series, so intervals and paired tests between backends
    # can be computed without re-running anything.
    per_query_precision: list[float] = field(default_factory=list)
    per_query_hit: list[float] = field(default_factory=list)
    per_query_rr: list[float] = field(default_factory=list)
    per_query_top1: list[float] = field(default_factory=list)          # the card: is the first hit relevant?
    per_query_span_recall: list[float] = field(default_factory=list)   # section 12's Recall over all spans
    per_query_empty: list[float] = field(default_factory=list)         # nothing above the floor
    per_query_returned: list[int] = field(default_factory=list)        # how many hits came back (<= k)
    # Speaker attribution (pre-registration amendment 1): the share of a
    # query's returned hits that carry a speaker at all, and -- only for
    # queries that name a person -- the share whose speaker is that person.
    per_query_speaker_fill: list[float] = field(default_factory=list)        # queries that returned something
    per_query_speaker_match: list[float] = field(default_factory=list)       # queries that name a person and returned something
    # The same two, one entry per query (None where not applicable), for the dump.
    per_query_speaker_fill_row: list[Optional[float]] = field(default_factory=list)
    per_query_speaker_match_row: list[Optional[float]] = field(default_factory=list)
    floor: float = 0.0
    ignore_status: bool = False
    selected_by: dict[str, int] = field(default_factory=dict)   # wiki: index-first vs keyword fallback counts
    per_query_ids: list[str] = field(default_factory=list)
    ci: dict[str, Interval] = field(default_factory=dict)
    cost: dict = field(default_factory=dict)

    def dump(self, path) -> None:
        """Per-query rows, so two backends can be compared pairwise
        (`python -m memory.eval compare a.jsonl b.jsonl`)."""
        import json
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w") as f:
            for i, q in enumerate(self.per_query_ids):
                f.write(json.dumps({
                    "query": q,
                    "precision_at_k": self.per_query_precision[i],
                    "precision_at_1": self.per_query_top1[i] if i < len(self.per_query_top1) else None,
                    "hit": self.per_query_hit[i],
                    "rr": self.per_query_rr[i],
                    "empty": self.per_query_empty[i] if i < len(self.per_query_empty) else None,
                    "speaker_fill": self.per_query_speaker_fill_row[i] if i < len(self.per_query_speaker_fill_row) else None,
                    "speaker_match": self.per_query_speaker_match_row[i] if i < len(self.per_query_speaker_match_row) else None,
                }) + "\n")

    @property
    def hit_rate_at_k(self) -> float:
        return self.recall_at_k

    @property
    def precision_at_1(self) -> float:
        return mean(self.per_query_top1)

    @property
    def span_recall_at_k(self) -> float:
        return mean(self.per_query_span_recall)

    @property
    def empty_rate(self) -> float:
        return mean(self.per_query_empty)

    @property
    def speaker_fill(self) -> float:
        return mean(self.per_query_speaker_fill) if self.per_query_speaker_fill else 0.0

    @property
    def speaker_match(self) -> float:
        return mean(self.per_query_speaker_match) if self.per_query_speaker_match else 0.0

    def with_intervals(self, resamples: int = 1000) -> "EvaluationResult":
        self.ci = {
            "precision_at_k": bootstrap_ci(self.per_query_precision, resamples),
            "precision_at_1": bootstrap_ci(self.per_query_top1, resamples),
            "hit_rate_at_k": bootstrap_ci(self.per_query_hit, resamples),
            "span_recall_at_k": bootstrap_ci(self.per_query_span_recall, resamples),
            "mrr": bootstrap_ci(self.per_query_rr, resamples),
            "empty_rate": bootstrap_ci(self.per_query_empty, resamples),
        }
        if self.per_query_speaker_fill:
            self.ci["speaker_fill"] = bootstrap_ci(self.per_query_speaker_fill, resamples)
        if self.per_query_speaker_match:
            self.ci["speaker_match"] = bootstrap_ci(self.per_query_speaker_match, resamples)
        return self


def evaluate(
    store: MemoryStore,
    queries: list[EvaluationQuery],
    k: int = 5,
    relevance_threshold: float = 0.2,
    relevance_judge: Optional[RelevanceJudge] = None,
    floor: float = 0.0,
    ignore_status: bool = False,
) -> EvaluationResult:
    """`relevance_judge` defaults to the `lexical` judge (backward
    compatible with every existing caller/test) -- pass
    `provenance_overlap_f1`, or resolve one via `get_relevance_judge()`,
    to score against QMSum's turn-index ground truth instead.
    """
    if not queries:
        raise ValueError("no evaluation queries given")

    relevance_judge = relevance_judge or _JUDGES["lexical"]
    filters = {"include_superseded": True} if ignore_status else None

    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    span_recalls: list[float] = []
    top1: list[float] = []
    empties: list[float] = []
    returned: list[int] = []
    speaker_fill: list[float] = []
    speaker_match: list[float] = []
    speaker_fill_row: list[Optional[float]] = []
    speaker_match_row: list[Optional[float]] = []

    selected_by: dict[str, int] = {}
    for query in queries:
        results = search_hits(store, query.query, {**(filters or {}), "k": k}, floor=floor)[:k]
        how = getattr(store, "last_selected_by", None)
        if how:
            selected_by[how] = selected_by.get(how, 0) + 1
        relevant_flags = [relevance_judge(hit, query) >= relevance_threshold for hit in results]
        num_relevant = sum(relevant_flags)

        precisions.append(num_relevant / k if k > 0 else 0.0)
        recalls.append(1.0 if num_relevant > 0 else 0.0)
        top1.append(1.0 if relevant_flags and relevant_flags[0] else 0.0)
        empties.append(1.0 if not results else 0.0)
        returned.append(len(results))
        if query.relevant_spans:
            span_recalls.append(_span_recall(results, query))
        fill_value = match_value = None
        if results:
            fill_value = sum(1 for h in results if h.speaker) / len(results)
            speaker_fill.append(fill_value)
            who = _judges.query_speaker(query.query)
            if who:
                match_value = sum(1 for h in results if _judges.speaker_matches(who, h.speaker)) / len(results)
                speaker_match.append(match_value)
        speaker_fill_row.append(fill_value)
        speaker_match_row.append(match_value)

        reciprocal_rank = 0.0
        for rank, is_relevant in enumerate(relevant_flags, start=1):
            if is_relevant:
                reciprocal_rank = 1.0 / rank
                break
        reciprocal_ranks.append(reciprocal_rank)

    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return EvaluationResult(
        num_queries=len(queries),
        precision_at_k=precision,
        recall_at_k=recall,
        mrr=mrr,
        f1_at_k=f1,
        relevance_threshold=relevance_threshold,
        k=k,
        per_query_precision=precisions,
        per_query_hit=recalls,
        per_query_rr=reciprocal_ranks,
        per_query_top1=top1,
        per_query_span_recall=span_recalls,
        per_query_empty=empties,
        per_query_returned=returned,
        per_query_speaker_fill=speaker_fill,
        per_query_speaker_match=speaker_match,
        per_query_speaker_fill_row=speaker_fill_row,
        per_query_speaker_match_row=speaker_match_row,
        floor=floor,
        ignore_status=ignore_status,
        selected_by=selected_by,
        per_query_ids=[q.query for q in queries],
    )


def _span_recall(results: list[SearchHit], query: EvaluationQuery) -> float:
    """architecture.md section 12's Recall, proper: the fraction of the
    query's relevant spans that at least one returned hit overlaps.
    QMSum queries may have several disjoint spans (section 13); the
    hit-rate collapses them to one."""
    covered = 0
    for start, end in query.relevant_spans:
        one = query.model_copy(update={"relevant_spans": [(start, end)]})
        if any(_judges.provenance(hit, one) > 0 for hit in results):
            covered += 1
    return covered / len(query.relevant_spans)


def choose_floor(
    store: MemoryStore,
    dev_queries: list[EvaluationQuery],
    k: int = 5,
    relevance_threshold: float = 0.2,
    relevance_judge: Optional[RelevanceJudge] = None,
    grid: Optional[list[float]] = None,
    tolerance: float = 0.05,
) -> tuple[float, list[tuple[float, float, float]]]:
    """architecture.md section 12: "a development set for choosing the
    similarity floor".

    A floor can only remove hits, so any objective that counts hits
    (F1, hit-rate, P@k over k) is maximised at floor 0 and the sweep
    degenerates -- the first version did exactly that. The floor's job
    is to make *returned* hits trustworthy while keeping the answerable
    queries answerable, so the objective is: **precision over what was
    actually returned** (not over k), subject to the dev hit-rate
    staying within `tolerance` of its floor-0 value. Highest such floor
    wins. Returns the floor and the sweep as (floor, returned_precision,
    hit_rate)."""
    if not dev_queries:
        raise ValueError("choose_floor: the development split has no queries (check MEMORY_QMSUM_DEV_MEETING)")
    grid = grid or [round(0.05 * i, 2) for i in range(0, 20)]
    sweep: list[tuple[float, float, float]] = []
    for floor in grid:
        r = evaluate(store, dev_queries, k=k, relevance_threshold=relevance_threshold,
                     relevance_judge=relevance_judge, floor=floor)
        returned_precision = mean([p * k / max(1, n) for p, n in zip(r.per_query_precision, r.per_query_returned)]) if k else 0.0
        sweep.append((floor, returned_precision, r.recall_at_k))
    baseline_hit = sweep[0][2]
    admissible = [t for t in sweep if t[2] >= baseline_hit - tolerance]
    best = max(admissible, key=lambda t: (t[1], t[0]))
    return best[0], sweep


def evaluate_at_thresholds(
    store: MemoryStore,
    queries: list[EvaluationQuery],
    thresholds: list[float],
    k: int = 5,
    relevance_judge: Optional[RelevanceJudge] = None,
    floor: float = 0.0,
    ignore_status: bool = False,
) -> list[EvaluationResult]:
    """The same retrieval scored at several judge thresholds -- the
    sensitivity band the audit asks for (E9). Retrieval runs once per
    query; only the flags differ. (The *retrieval* floor is a different
    number: see `choose_floor`.)"""
    relevance_judge = relevance_judge or _JUDGES["lexical"]
    filters = {"include_superseded": True} if ignore_status else None
    retrieved = [search_hits(store, q.query, {**(filters or {}), "k": k}, floor=floor)[:k] for q in queries]
    scored = [[relevance_judge(hit, q) for hit in hits] for hits, q in zip(retrieved, queries)]
    out: list[EvaluationResult] = []
    for threshold in thresholds:
        precisions, hits, rrs, top1 = [], [], [], []
        for scores in scored:
            flags = [s >= threshold for s in scores]
            precisions.append(sum(flags) / k if k > 0 else 0.0)
            hits.append(1.0 if any(flags) else 0.0)
            top1.append(1.0 if flags and flags[0] else 0.0)
            rrs.append(next((1.0 / (i + 1) for i, f in enumerate(flags) if f), 0.0))
        p, r, m = mean(precisions), mean(hits), mean(rrs)
        out.append(EvaluationResult(
            num_queries=len(queries), precision_at_k=p, recall_at_k=r, mrr=m,
            f1_at_k=2 * p * r / (p + r) if p + r > 0 else 0.0, relevance_threshold=threshold, k=k,
            per_query_precision=precisions, per_query_hit=hits, per_query_rr=rrs, per_query_top1=top1,
            per_query_span_recall=[_span_recall(h, q) for h, q in zip(retrieved, queries) if q.relevant_spans],
            per_query_empty=[1.0 if not h else 0.0 for h in retrieved],
            floor=floor, ignore_status=ignore_status,
        ).with_intervals())
    return out


def floor_only(config, split, claim_extractor=None, role_binder=None, k: int = 5, relevance_threshold: float = 0.2,
               judge_name: Optional[str] = None, test_meetings: Optional[set] = None):
    """`--floor-only`: choose the floor on the development split and stop.
    The main split (the one `MEMORY_QMSUM_SPLIT` names -- test, during
    freeze-knobs) is read only for its query list, to refuse an overlap;
    it is neither ingested nor evaluated, so the frozen-knobs step never
    builds a test store or prints a test number (pre-registration
    section 5). `run_evaluation(choose_floor_on=...)` remains the
    in-run form, where the main store is built anyway."""
    if test_meetings is None:
        test_meetings = {q.meeting_id for q in get_datasource(config.dataset).load_evaluation_queries()}
    claim_extractor = claim_extractor or _default_claim_extractor()
    role_binder = role_binder or PassthroughRoleBinder()
    return _choose_floor_on_split(config, split, claim_extractor, role_binder, k, relevance_threshold,
                                  get_relevance_judge(judge_name), test_meetings=test_meetings)


def _choose_floor_on_split(config, split, claim_extractor, role_binder, k, relevance_threshold, relevance_judge,
                           test_meetings: Optional[set] = None):
    from dataclasses import replace

    from .config import MemoryConfig  # noqa: F401  (type only)

    # The dev split is the whole split: a MEMORY_QMSUM_MEETING filter set
    # for the test run must not empty it (MEMORY_QMSUM_DEV_MEETING can
    # restrict it separately for a cheap trial).
    dev_env = {"MEMORY_QMSUM_SPLIT": split, "MEMORY_QMSUM_MEETING": os.environ.get("MEMORY_QMSUM_DEV_MEETING", "")}
    saved = {key: os.environ.get(key) for key in dev_env}
    os.environ.update(dev_env)
    try:
        dev_source = get_datasource(config.dataset)
        dev_meetings = {q.meeting_id for q in dev_source.load_evaluation_queries()}
        if not dev_meetings:
            raise ValueError("choose_floor: the development split has no queries (check MEMORY_QMSUM_DEV_MEETING)")
        if test_meetings and dev_meetings & test_meetings:
            # A floor tuned on a meeting that is then scored is a leak.
            raise ValueError(f"choose_floor: development and test splits share meetings: {sorted(dev_meetings & test_meetings)}")
        dev_config = replace(config, data_dir=f"{config.data_dir}/dev-{split}",
                             keyword_dir="", vector_db_path="", wiki_dir="", screenpipe_db_path="", episodes_dir="")
        dev_config.__post_init__()
        dev_config.fresh()
        dev_store = get_store(dev_config.store, dev_config)
        dev_episodes = get_segmenter(dev_config.segmenter).segment(dev_source.load())
        dev_episode_store = FileEpisodeStore(dev_config.episodes_dir)
        for episode in dev_episodes:
            distill_episode(episode, claim_extractor, role_binder, dev_store, dev_episode_store)
        return choose_floor(dev_store, dev_source.load_evaluation_queries(), k=k,
                            relevance_threshold=relevance_threshold, relevance_judge=relevance_judge)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _default_claim_extractor() -> ClaimExtractor:
    """Real experiment runs use the real LLMClaimExtractor by default
    (that's the entire point of running an evaluation). A free
    MEMORY_EVAL_CLAIM_EXTRACTOR=stub escape hatch exists to sanity-check
    the rest of the harness (dataset loading, segmentation, store
    wiring, metrics) without paying for LLM calls first.

    `MEMORY_LLM_CACHE_DIR`, when set, is threaded through as the real
    extractor's cache_dir -- claim extraction is identical regardless of
    which MEMORY_STORE is being evaluated, so a 3-way store comparison
    (or a relevance_threshold tuning sweep, which only changes how
    already-extracted claims are scored) only pays for real LLM calls
    once per distinct episode, not once per run.
    """
    name = os.environ.get("MEMORY_EVAL_CLAIM_EXTRACTOR", "llm")
    if name == "stub":
        return StubClaimExtractor()
    if name == "llm":
        cache_dir = os.environ.get("MEMORY_LLM_CACHE_DIR")
        return LLMClaimExtractor(cache_dir=Path(cache_dir) if cache_dir else None)
    raise ValueError(f"unknown MEMORY_EVAL_CLAIM_EXTRACTOR {name!r}; available: llm, stub")


def run_evaluation(
    config: Optional[MemoryConfig] = None,
    k: int = 5,
    relevance_threshold: float = 0.2,
    claim_extractor: Optional[ClaimExtractor] = None,
    role_binder: Optional[RoleBinder] = None,
    episode_store: Optional[EpisodeStore] = None,
    relevance_judge: Optional[RelevanceJudge] = None,
    judge_name: Optional[str] = None,
    thresholds: Optional[list[float]] = None,
    floor: float = 0.0,
    choose_floor_on: Optional[str] = None,
    ignore_status: bool = False,
    rerank: bool = False,
) -> EvaluationResult:
    """Populates config's configured store from config's configured
    dataset (which must also implement EvaluationDataSource), then
    scores that store's search() against the dataset's own ground-truth
    queries. Mirrors pipeline.run_pipeline()'s wiring exactly, plus the
    evaluation step at the end. Also persists episodes the same way
    run_pipeline() does (default `None` -> a real FileEpisodeStore),
    since tracing a scored claim back to its source episode is just as
    useful for debugging an evaluation run as any other run.

    `role_binder` defaults to the passthrough (no real role data for
    QMSum), but an AMI-sourced evaluation run can pass a real
    `AmiRoleBinder(meeting_id=...)` here.

    `relevance_judge` defaults to `get_relevance_judge()`, i.e.
    `MEMORY_EVAL_JUDGE` (`lexical` unless set to `provenance`).
    """
    config = config or MemoryConfig.from_env()
    datasource = get_datasource(config.dataset)
    if not isinstance(datasource, EvaluationDataSource):
        raise ValueError(
            f"MEMORY_DATASET={config.dataset!r} does not implement EvaluationDataSource "
            "(load_evaluation_queries) -- pick a dataset with ground truth, e.g. qmsum."
        )

    segmenter = get_segmenter(config.segmenter)
    config.fresh()
    store = get_store(config.store, config)
    claim_extractor = claim_extractor or _default_claim_extractor()
    role_binder = role_binder or PassthroughRoleBinder()
    episode_store = episode_store or FileEpisodeStore(config.episodes_dir)

    rows = datasource.load()
    episodes = segmenter.segment(rows)
    total = len(episodes)
    logger.info("run_evaluation: %d episodes to process (dataset=%s, store=%s)", total, config.dataset, config.store)
    with Meter() as ingest_meter:
        for index, episode in enumerate(episodes, start=1):
            start = time.monotonic()
            distill_episode(episode, claim_extractor, role_binder, store, episode_store)
            logger.info("[%d/%d] episode %s processed in %.1fs", index, total, episode.id, time.monotonic() - start)

    queries = datasource.load_evaluation_queries()
    from memory.eval import build as _build
    from memory.eval.rerank import maybe_rerank
    result_build = _build.write(config, store, total)
    store = maybe_rerank(store, rerank)
    if relevance_judge is None:
        wants_idf = (judge_name or os.environ.get("MEMORY_EVAL_JUDGE")) == "lexical-idf"
        relevance_judge = get_relevance_judge(judge_name, idf=_judges.idf_from_rows(rows) if wants_idf else None)

    sweep = None
    if choose_floor_on:
        # architecture.md section 12: the floor is chosen on a development
        # split and reported on the held-out one. Build a second store from
        # the dev split under <data_dir>/dev/ and sweep the store's own
        # score there. QMSum is the only datasource with splits today.
        floor, sweep = _choose_floor_on_split(config, choose_floor_on, claim_extractor, role_binder, k,
                                              relevance_threshold, relevance_judge,
                                              test_meetings={q.meeting_id for q in queries})
        logger.info("floor chosen on %s: %.2f", choose_floor_on, floor)

    with Meter() as query_meter:
        if thresholds:
            results = evaluate_at_thresholds(store, queries, thresholds, k=k, relevance_judge=relevance_judge,
                                             floor=floor, ignore_status=ignore_status)
            result = next((r for r in results if r.relevance_threshold == relevance_threshold), results[0])
            result.cost["sensitivity"] = results
        else:
            result = evaluate(store, queries, k=k, relevance_threshold=relevance_threshold, relevance_judge=relevance_judge,
                              floor=floor, ignore_status=ignore_status).with_intervals()
    if sweep is not None:
        result.cost["floor_sweep"] = sweep
    result.cost.update({f"ingest_{name}": v for name, v in ingest_meter.row().items()})
    result.cost.update({f"query_{name}": v for name, v in query_meter.row().items()})
    result.cost["episodes"] = total
    result.cost["build"] = result_build
    return result


def _print_cost_estimate(config: MemoryConfig) -> None:
    """No LLM/network calls -- datasource.load() and segmenter.segment()
    are local, and estimate_cost() only uses litellm's local token
    counter and pricing table.
    """
    model = os.environ.get("MEMORY_LLM_MODEL", DEFAULT_MODEL)
    datasource = get_datasource(config.dataset)
    segmenter = get_segmenter(config.segmenter)
    episodes = segmenter.segment(datasource.load())

    if config.store == "karpathy_llm_wiki":
        # The wiki does its own reading -- claim extraction never runs on
        # this backend, so the extractor's estimate would be the wrong
        # number entirely.
        model = os.environ.get("MEMORY_WIKI_MODEL") or model
        wiki = estimate_wiki_cost(episodes, model=model)
        print(f"dataset={config.dataset} segmenter={config.segmenter} store={config.store} model={wiki.model}")
        print(
            f"episodes={wiki.num_episodes} llm_calls={wiki.num_calls} "
            f"(4 + {wiki.pages_per_ingest} assumed rewrites per episode; the model decides the real number)"
        )
        print(f"estimated_input_tokens={wiki.estimated_input_tokens}")
        print(f"estimated_output_tokens={wiki.estimated_output_tokens} (rough)")
        print(f"estimated_cost_usd=${wiki.estimated_cost_usd:.4f}")
        return

    estimate = estimate_cost(episodes, model=model)

    chunking_note = " (some episodes needed chunking)" if estimate.num_calls > estimate.num_episodes else ""
    print(f"dataset={config.dataset} segmenter={config.segmenter} model={estimate.model}")
    print(f"episodes={estimate.num_episodes} llm_calls={estimate.num_calls}{chunking_note}")
    print(f"estimated_input_tokens={estimate.estimated_input_tokens}")
    print(f"estimated_output_tokens={estimate.estimated_output_tokens} (rough -- actual varies with claims found)")
    print(f"estimated_cost_usd=${estimate.estimated_cost_usd:.4f}")


def main() -> None:
    # A real batch run can take tens of minutes with zero output otherwise
    # (found the hard way: a 105-episode run at ~15-20s/episode looks
    # indistinguishable from a hang with nothing printed until the very
    # end). INFO-level progress logging above needs a configured handler
    # to actually show up -- library code only ever calls
    # logging.getLogger(__name__), never basicConfig(), so this is the
    # one place (the CLI entrypoint) that's allowed to configure one.
    logging.basicConfig(
        level=os.environ.get("MEMORY_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Evaluate MEMORY_STORE's retrieval quality against MEMORY_DATASET's ground truth."
    )
    parser.add_argument("--k", type=int, default=int(os.environ.get("MEMORY_EVAL_K", "5")))
    parser.add_argument(
        "--relevance-threshold",
        type=float,
        default=float(os.environ.get("MEMORY_EVAL_RELEVANCE_THRESHOLD", "0.2")),
    )
    parser.add_argument(
        "--estimate-cost",
        action="store_true",
        help="Print a pre-flight LLM cost estimate for MEMORY_DATASET/MEMORY_SEGMENTER/MEMORY_LLM_MODEL "
        "and exit -- no evaluation runs, no real LLM calls are made.",
    )
    parser.add_argument(
        "--judge",
        choices=sorted([*_JUDGES, "lexical-idf"]),
        default=os.environ.get("MEMORY_EVAL_JUDGE", "lexical"),
        help="Relevance judge: 'lexical' (token-overlap against the abstractive answer), 'lexical-idf' "
        "(the same, IDF-weighted over meetings) or 'provenance' (turn-range overlap against "
        "relevant_text_span, best over a hit's sources -- QMSum only).",
    )
    parser.add_argument(
        "--thresholds", type=str, default=os.environ.get("MEMORY_EVAL_THRESHOLDS", ""),
        help="Comma-separated floors to report side by side (sensitivity band); --relevance-threshold is the headline one.",
    )
    parser.add_argument(
        "--repeat", type=int, default=1,
        help="Run the whole evaluation N times and refuse to print a result that differs between runs.",
    )
    parser.add_argument(
        "--floor", type=float, default=float(os.environ.get("MEMORY_EVAL_FLOOR", "0")),
        help="Similarity floor on the store's own score: hits below it are not returned (the Memory API's floor).",
    )
    parser.add_argument(
        "--choose-floor", type=str, default=None, metavar="SPLIT",
        help="Choose the floor on this split (e.g. val) by best F1, then report on MEMORY_QMSUM_SPLIT with it.",
    )
    parser.add_argument("--floor-only", action="store_true",
                        help="With --choose-floor SPLIT: choose the floor on that split and stop -- the main split is "
                             "not ingested or evaluated (scripts/freeze-knobs.sh).")
    parser.add_argument("--dump", type=str, default=None, help="Write per-query rows (JSONL) for `memory.eval compare`.")
    parser.add_argument("--rerank", action="store_true",
                        help="Give this store the wiki's query-time model call: the model picks k from the top-20 (memory/eval/rerank.py).")
    parser.add_argument(
        "--ignore-status", action="store_true",
        help="Ablation: retrieve superseded claims too (architecture.md section 12's status-blind variant).",
    )
    args = parser.parse_args()

    # One run directory per backend (data/memory/runs/<store>/): the
    # artefacts of four backends must sit side by side, never overwrite.
    config = MemoryConfig.from_env().per_store()
    logger.info("run directory: %s", config.data_dir)

    if args.estimate_cost:
        _print_cost_estimate(config)
        return

    if args.floor_only:
        if not args.choose_floor:
            raise SystemExit("--floor-only needs --choose-floor SPLIT")
        floor, sweep = floor_only(config, args.choose_floor, k=args.k, relevance_threshold=args.relevance_threshold,
                                  judge_name=args.judge)
        print(f"dataset={config.dataset} store={config.store} segmenter={config.segmenter} judge={args.judge}")
        print(f"floor={floor:.2f} (chosen on {args.choose_floor}, floor only -- the {os.environ.get('MEMORY_QMSUM_SPLIT', 'test')} "
              f"split was not built)")
        print("floor sweep (floor, returned_precision, hit_rate): " + " ".join(f"{f:.2f}/{p:.3f}/{h:.2f}" for f, p, h in sweep))
        return

    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()] or None
    if thresholds and args.relevance_threshold not in thresholds:
        thresholds = sorted({*thresholds, args.relevance_threshold})

    runs = [
        run_evaluation(config=config, k=args.k, relevance_threshold=args.relevance_threshold,
                       judge_name=args.judge, thresholds=thresholds, floor=args.floor,
                       choose_floor_on=args.choose_floor, ignore_status=args.ignore_status, rerank=args.rerank)
        for _ in range(max(1, args.repeat))
    ]
    result = runs[0]
    for other in runs[1:]:
        if (other.precision_at_k, other.recall_at_k, other.mrr) != (result.precision_at_k, result.recall_at_k, result.mrr):
            raise SystemExit(
                f"NOT REPRODUCIBLE: run 1 P/hit/MRR={result.precision_at_k:.3f}/{result.recall_at_k:.3f}/{result.mrr:.3f} "
                f"vs another run {other.precision_at_k:.3f}/{other.recall_at_k:.3f}/{other.mrr:.3f}. "
                "Check the cache directory and the model's temperature."
            )

    print(f"dataset={config.dataset} store={config.store}{' +rerank' if args.rerank else ''} segmenter={config.segmenter} judge={args.judge}")
    from memory.eval import build as _build
    print(_build.line(result.cost["build"]))
    print(f"queries={result.num_queries} k={result.k} relevance_threshold={result.relevance_threshold} "
          f"floor={result.floor:.2f}{' (chosen on ' + args.choose_floor + ')' if args.choose_floor else ''}"
          f"{' ignore_status' if result.ignore_status else ''}"
          + (f" repeated={args.repeat} (identical)" if args.repeat > 1 else ""))
    print(f"precision@1={result.ci['precision_at_1']}   <- the card")
    print(f"precision@{result.k}={result.ci['precision_at_k']}")
    print(f"hit_rate@{result.k}={result.ci['hit_rate_at_k']}")
    print(f"span_recall@{result.k}={result.ci['span_recall_at_k']}")
    print(f"f1@{result.k}={result.f1_at_k:.3f}")
    print(f"mrr={result.ci['mrr']}")
    print(f"empty_rate={result.ci['empty_rate']}   <- nothing above the floor")
    if "speaker_fill" in result.ci:
        match = f" speaker_match={result.ci['speaker_match']} (n={len(result.per_query_speaker_match)} queries name a person)" \
            if "speaker_match" in result.ci else " speaker_match=n/a (no query names a person)"
        print(f"speaker_fill={result.ci['speaker_fill']}{match}")
    if result.selected_by:
        print("selected_by: " + ", ".join(f"{how}={n}" for how, n in sorted(result.selected_by.items())))
    if args.dump:
        result.dump(args.dump)
        print(f"per-query rows written to {args.dump}")
    sweep = result.cost.get("floor_sweep")
    if sweep:
        print("floor sweep (floor, returned_precision, hit_rate): " + " ".join(f"{f:.2f}/{p:.3f}/{h:.2f}" for f, p, h in sweep))
    band = result.cost.get("sensitivity")
    if band:
        print("sensitivity:")
        for r in band:
            print(f"  threshold={r.relevance_threshold:.3f} precision={r.precision_at_k:.3f} "
                  f"hit_rate={r.recall_at_k:.3f} f1={r.f1_at_k:.3f} mrr={r.mrr:.3f}")
    cost = {name: v for name, v in result.cost.items() if name not in ("sensitivity", "floor_sweep", "build")}
    print("cost: " + " ".join(f"{name}={v}" for name, v in cost.items()))


if __name__ == "__main__":
    main()
