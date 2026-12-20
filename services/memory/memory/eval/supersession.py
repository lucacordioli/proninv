"""Supersession on an AMI scenario series (evaluation-plan.md phase 4;
architecture.md section 12's "state-aware variant ... compared with a
variant that ignores status and supersession").

AMI's scenario meetings come in series of four (IS1000a-d, ES2002a-d,
TS3003a-d): one design project, four meetings, decisions that change
between them. That is the one public setting where the wiki's design --
a page states the current truth, the old wording goes to the log --
should pay off, and where the claim stores' `status=superseded` chain is
exercised for real.

Labels are human-written (`data/labels/ami-supersession.jsonl`, one
JSON object per line):

    {"series": "IS1000",
     "query": "what is the current decision on the remote's casing material?",
     "states": [{"meeting": "IS1000b", "answer": "wood, to look natural"},
                {"meeting": "IS1000c", "answer": "rubber, for grip"}]}

`states` is ordered; after ingesting meeting X the expected answer is the
last state whose meeting is at or before X. A query with one state is a
control (nothing changed). `template()` writes a skeleton to fill in.

Run: ingest the series in order; after each meeting, ask every query of
that series through the shared synthesis (`answer_eval`) and grade
against the expected state at that point. After the last meeting, check
**history reachability**: can the earlier state still be found?

    claim stores  search(query, include_superseded=True) contains a hit
                  whose text overlaps the earlier answer (lexical F1 >=
                  `history_floor`)
    wiki          a `supersede` entry in log.md, or a page body, carries
                  the earlier answer's words at the same floor

Metrics: latest-state correctness per stage (and after the final
meeting -- the headline), stale-answer rate (the answer matches an
*earlier* state better than the current one), history reachability.
"""

from __future__ import annotations

import json
import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from memory.config import MemoryConfig
from memory.datasource.ami import AmiDataSource
from memory.datasource.evaluation import EvaluationQuery
from memory.distill import ClaimExtractor, PassthroughRoleBinder
from memory.episode_store import FileEpisodeStore
from memory.pipeline import distill_episode
from memory.segmenter import get_segmenter
from memory.store import get_store

from .answer_eval import SCORE, AnswerEvaluator
from .judges import set_f1, tokens
from .meter import Meter
from .stats import Interval, bootstrap_ci

logger = logging.getLogger(__name__)

# Repo-root data/labels/, wherever the process is started from (the
# container mounts it at /app/data/labels; the old cwd-relative path
# pointed at services/memory/data/labels, which does not exist).
DEFAULT_LABELS = Path(os.environ.get("MEMORY_LABELS_DIR") or Path(__file__).resolve().parents[4] / "data" / "labels") / "ami-supersession.jsonl"
DEFAULT_HISTORY_FLOOR = 0.3


class State(BaseModel):
    meeting: str
    answer: str


class SupersessionQuery(BaseModel):
    series: str
    query: str
    states: list[State]

    def expected_after(self, meeting: str) -> Optional[State]:
        current = None
        for state in self.states:
            if state.meeting <= meeting:
                current = state
        return current

    @property
    def changes(self) -> bool:
        return len(self.states) > 1


def load_labels(path: Path = DEFAULT_LABELS) -> list[SupersessionQuery]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            out.append(SupersessionQuery.model_validate_json(line))
    return out


def template(series: list[str], path: Path = DEFAULT_LABELS) -> None:
    """A skeleton to label: one commented example per series."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# One JSON object per line. `states` in meeting order; the last state is the current truth.",
             "# A query with a single state is a control (nothing changed)."]
    for s in series:
        lines.append(json.dumps({"series": s, "query": "what is the current decision on ...?",
                                 "states": [{"meeting": f"{s}a", "answer": "..."}, {"meeting": f"{s}c", "answer": "..."}]}))
    path.write_text("\n".join(lines) + "\n")


@dataclass
class StageRecord:
    series: str
    meeting: str          # the meeting just ingested
    query: str
    expected: str
    answer: str
    label: str
    stale: bool           # answer matches an earlier state better than the expected one
    changed: bool         # this query's truth changes across the series

    @property
    def score(self) -> float:
        return SCORE.get(self.label, 0.0)


@dataclass
class SupersessionResult:
    backend: str
    stages: list[StageRecord] = field(default_factory=list)
    history: list[tuple[str, bool]] = field(default_factory=list)   # (query, earlier state reachable)
    coactive: list[float] = field(default_factory=list)              # per query: same-subject active pairs in the top-k
    ci: dict[str, Interval] = field(default_factory=dict)
    cost: dict = field(default_factory=dict)

    def summarise(self) -> "SupersessionResult":
        final = [s for s in self.stages if s.meeting == max(x.meeting for x in self.stages if x.series == s.series)]
        changed = [s for s in final if s.changed]
        self.ci = {
            "final_correctness": bootstrap_ci([s.score for s in final]),
            "final_correctness_changed_only": bootstrap_ci([s.score for s in changed]),
            "stale_answer_rate": bootstrap_ci([1.0 if s.stale else 0.0 for s in changed]),
            "stage_correctness": bootstrap_ci([s.score for s in self.stages]),
            "history_reachable": bootstrap_ci([1.0 if ok else 0.0 for _, ok in self.history]),
            # The conflict resolver deliberately leaves two attributed claims
            # co-active and hands the choice to ranking (assistant.md); this
            # counts how often that choice is actually on the table.
            "coactive_pairs_per_query": bootstrap_ci(self.coactive),
        }
        return self


def _meetings_of(series: str) -> list[str]:
    return [f"{series}{suffix}" for suffix in "abcd"]


def run_supersession(
    config: MemoryConfig,
    evaluator: AnswerEvaluator,
    claim_extractor: ClaimExtractor,
    labels: list[SupersessionQuery],
    ami_root: Optional[Path] = None,
    history_floor: float = DEFAULT_HISTORY_FLOOR,
    k: int = 5,
) -> SupersessionResult:
    result = SupersessionResult(backend=config.store)
    segmenter = get_segmenter(config.segmenter)
    with Meter() as meter:
        for series in sorted({q.series for q in labels}):
            queries = [q for q in labels if q.series == series]
            sub = MemoryConfig(dataset="ami", segmenter=config.segmenter, store=config.store,
                               data_dir=f"{config.data_dir}/supersession/{series}",
                               embedding_model=config.embedding_model,
                               subject_similarity_threshold=config.subject_similarity_threshold,
                               subject_embedding_similarity_threshold=config.subject_embedding_similarity_threshold)
            store = get_store(sub.store, sub.fresh())
            episode_store = FileEpisodeStore(sub.episodes_dir)
            for meeting in _meetings_of(series):
                rows = AmiDataSource(meeting_id=meeting, root=ami_root).load()
                if not rows:
                    logger.warning("supersession: no rows for %s, skipping", meeting)
                    continue
                for episode in segmenter.segment(rows):
                    distill_episode(episode, claim_extractor, PassthroughRoleBinder(), store, episode_store)
                for q in queries:
                    expected = q.expected_after(meeting)
                    if expected is None:
                        continue  # the subject has not come up yet
                    eq = EvaluationQuery(query=q.query, relevant_text=expected.answer, meeting_id=meeting)
                    part = evaluator.evaluate(store, [eq], backend=config.store)
                    if not part.records:
                        continue
                    rec = part.records[0]
                    earlier = [s.answer for s in q.states if s.meeting < expected.meeting]
                    stale = any(set_f1(tokens(rec.answer), tokens(e)) > set_f1(tokens(rec.answer), tokens(expected.answer))
                                for e in earlier)
                    result.stages.append(StageRecord(series, meeting, q.query, expected.answer, rec.answer,
                                                     rec.label, stale, q.changes))
            for q in queries:
                if q.changes:
                    result.history.append((q.query, _history_reachable(store, q, history_floor, k)))
                result.coactive.append(_coactive_pairs(store, q.query, k))
    result.cost = meter.row()
    return result.summarise()


def _coactive_pairs(store, query: str, k: int) -> float:
    """Pairs of active hits in the top-k about the same subject (token-F1
    >= 0.6, the Subject matcher's floor). Zero for the wiki by
    construction -- one page per subject."""
    from memory.store.subject_matcher import subject_similarity
    hits = [c for c in store.search(query)[:k] if c.status == "active" and c.subject]
    pairs = 0
    for i, a in enumerate(hits):
        for b in hits[i + 1:]:
            if subject_similarity(a.subject, b.subject) >= 0.6:
                pairs += 1
    return float(pairs)


def _history_reachable(store, q: SupersessionQuery, floor: float, k: int) -> bool:
    earlier = [s.answer for s in q.states[:-1]]
    texts: list[str] = []
    log_path = getattr(store, "log_path", None)
    if log_path is not None:                       # the wiki: log entries and page bodies
        from memory.wiki import log as wiki_log
        for entry in wiki_log.read_entries(log_path):
            if "] supersede |" in entry:   # only the quoted previous body, not the entry's own boilerplate
                texts.append("\n".join(l[2:] for l in entry.splitlines() if l.startswith("> ")))
        texts += [p.body for p in store._all_pages()]  # noqa: SLF001
    else:                                          # a claim store: superseded claims are still there
        texts += [c.text for c in store.search(q.query, filters={"include_superseded": True})[: k * 4]]
    return any(set_f1(tokens(t), tokens(e)) >= floor for t in texts for e in earlier)


def render(results: list[SupersessionResult]) -> str:
    rows = ["| backend | final correctness | changed-only | stale-answer rate | history reachable | co-active pairs/q | stage correctness | calls | USD |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        rows.append(f"| {r.backend} | {r.ci['final_correctness']} | {r.ci['final_correctness_changed_only']} | "
                    f"{r.ci['stale_answer_rate']} | {r.ci['history_reachable']} | {r.ci['coactive_pairs_per_query'].mean:.2f} | "
                    f"{r.ci['stage_correctness']} | {r.cost.get('calls', 0)} | {r.cost.get('usd', 0)} |")
    return "\n".join(rows) + "\n"
