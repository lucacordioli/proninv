"""Is the memory load-bearing for an action? (architecture.md section 12
"Action quality"; evaluation-review.md A7/P0.8.)

The action path (services/assistant) takes a user request, the skill's
slot names and the transcript tail, retrieves several claims, and fills
the skill's schema from them -- "the only source of fact". Section 9's
own baseline is the *blank reminder*: the same request with no memory.
The memory is load-bearing when the filled slots are right with it and
wrong (or empty) without it.

Labels are human-written (`data/labels/ami-actions.jsonl`), one per line:

    {"series": "IS1000", "after": "IS1000c",
     "request": "draft the email confirming the remote's casing material",
     "skill": "email",
     "slots": {"subject": "casing material decision", "body_facts": "rubber, for grip, decided in meeting c"}}

Run: ingest the series through `after` (inclusive); build the query the
way `action_query_builder.py` does -- request + slot names + tail (here
the request alone, there being no live tail); retrieve k hits; fill the
slots with one call given the evidence, and once more given none; score
each slot against gold with token-F1 (`slot_floor`, default 0.5) and,
optionally, the LLM judge.

    with_memory_slot_accuracy    fraction of gold slots filled right, evidence given
    blank_slot_accuracy          same, no evidence (the reminder baseline)
    uplift                       the difference -- what the memory buys
    evidence_hit_rate            at least one retrieved hit overlaps a gold fact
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
from memory.distill import ClaimExtractor, PassthroughRoleBinder
from memory.episode_store import FileEpisodeStore
from memory.pipeline import distill_episode
from memory.segmenter import get_segmenter
from memory.store import get_store

from .answer_eval import render_evidence, retrieve
from .judges import set_f1, tokens
from .llm import LLMCall, cache_dir_for, model_for
from .meter import Meter
from .stats import Interval, bootstrap_ci

logger = logging.getLogger(__name__)

# Repo-root data/labels/, wherever the process is started from (the
# container mounts it at /app/data/labels; the old cwd-relative path
# pointed at services/memory/data/labels, which does not exist).
DEFAULT_LABELS = Path(os.environ.get("MEMORY_LABELS_DIR") or Path(__file__).resolve().parents[4] / "data" / "labels") / "ami-actions.jsonl"
DEFAULT_SLOT_FLOOR = 0.5

FILL_PROMPT = """You fill the fields of a {skill} from a request and the evidence given. \
The evidence is the only source of fact: a field whose value is not supported by the \
evidence stays empty. Return exactly the fields asked for, as short plain values."""


class ActionLabel(BaseModel):
    series: str
    after: str
    request: str
    skill: str = "email"
    slots: dict[str, str]


class Filled(BaseModel):
    fields: dict[str, str] = {}


@dataclass
class ActionRecord:
    series: str
    request: str
    slot: str
    gold: str
    with_memory: str
    blank: str
    with_memory_ok: bool
    blank_ok: bool
    evidence_hit: bool


@dataclass
class ActionEvalResult:
    backend: str
    records: list[ActionRecord] = field(default_factory=list)
    ci: dict[str, Interval] = field(default_factory=dict)
    cost: dict = field(default_factory=dict)

    def summarise(self) -> "ActionEvalResult":
        self.ci = {
            "with_memory_slot_accuracy": bootstrap_ci([1.0 if r.with_memory_ok else 0.0 for r in self.records]),
            "blank_slot_accuracy": bootstrap_ci([1.0 if r.blank_ok else 0.0 for r in self.records]),
            "uplift": bootstrap_ci([(1.0 if r.with_memory_ok else 0.0) - (1.0 if r.blank_ok else 0.0) for r in self.records]),
            "evidence_hit_rate": bootstrap_ci([1.0 if r.evidence_hit else 0.0 for r in self.records]),
        }
        return self


def load_labels(path: Path = DEFAULT_LABELS) -> list[ActionLabel]:
    return [ActionLabel.model_validate_json(line) for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def template(series: list[str], path: Path = DEFAULT_LABELS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# One JSON object per line. `after`: the last meeting ingested before the request is made.",
             "# `slots`: the gold value of every field the skill needs; short plain values."]
    for s in series:
        lines.append(json.dumps({"series": s, "after": f"{s}c", "request": "draft the email confirming ...",
                                 "skill": "email", "slots": {"subject": "...", "body_facts": "..."}}))
    path.write_text("\n".join(lines) + "\n")


class ActionEvaluator:
    def __init__(self, filler: Optional[LLMCall] = None, k: int = 5, slot_floor: float = DEFAULT_SLOT_FLOOR,
                 floor: float = 0.0) -> None:
        self.filler = filler or LLMCall(model_for("synth"), cache_dir_for("synth"))
        self.k = k
        self.slot_floor = slot_floor
        self.floor = floor

    def fill(self, label: ActionLabel, evidence_text: str) -> Optional[Filled]:
        user = (f"Request: {label.request}\n\nFields to fill: {', '.join(label.slots)}\n\n"
                f"Evidence:\n\n{evidence_text}")
        return self.filler(FILL_PROMPT.format(skill=label.skill), user, Filled)

    def evaluate_one(self, store, label: ActionLabel, backend: str) -> list[ActionRecord]:
        query = f"{label.request} ({', '.join(label.slots)})"      # request + slot names, as the action path does
        hits, _ = retrieve(store, query, self.k, floor=self.floor)
        with_memory = self.fill(label, render_evidence(hits))
        blank = self.fill(label, "(no evidence)")
        gold_keys = set()
        for value in label.slots.values():
            gold_keys |= tokens(value)
        evidence_hit = any(set_f1(tokens(h.text), gold_keys) >= 0.2 for h in hits)
        out: list[ActionRecord] = []
        for slot, gold in label.slots.items():
            got = (with_memory.fields.get(slot, "") if with_memory else "")
            blank_got = (blank.fields.get(slot, "") if blank else "")
            out.append(ActionRecord(
                label.series, label.request, slot, gold, got, blank_got,
                with_memory_ok=set_f1(tokens(got), tokens(gold)) >= self.slot_floor,
                blank_ok=set_f1(tokens(blank_got), tokens(gold)) >= self.slot_floor,
                evidence_hit=evidence_hit,
            ))
        return out


def run_action_eval(
    config: MemoryConfig,
    evaluator: ActionEvaluator,
    claim_extractor: ClaimExtractor,
    labels: list[ActionLabel],
    ami_root: Optional[Path] = None,
) -> ActionEvalResult:
    result = ActionEvalResult(backend=config.store)
    segmenter = get_segmenter(config.segmenter)
    with Meter() as meter:
        for series in sorted({l.series for l in labels}):
            wanted = [l for l in labels if l.series == series]
            last = max(l.after for l in wanted)
            sub = MemoryConfig(dataset="ami", segmenter=config.segmenter, store=config.store,
                               data_dir=f"{config.data_dir}/actions/{series}",
                               embedding_model=config.embedding_model,
                               subject_similarity_threshold=config.subject_similarity_threshold,
                               subject_embedding_similarity_threshold=config.subject_embedding_similarity_threshold)
            store = get_store(sub.store, sub.fresh())
            episode_store = FileEpisodeStore(sub.episodes_dir)
            for meeting in [f"{series}{x}" for x in "abcd"]:
                if meeting > last:
                    break
                rows = AmiDataSource(meeting_id=meeting, root=ami_root).load()
                for episode in segmenter.segment(rows):
                    distill_episode(episode, claim_extractor, PassthroughRoleBinder(), store, episode_store)
                for label in wanted:
                    if label.after == meeting:
                        result.records.extend(evaluator.evaluate_one(store, label, config.store))
    result.cost = meter.row()
    return result.summarise()


def render(results: list[ActionEvalResult]) -> str:
    rows = ["| backend | slots right with memory | slots right blank | uplift | evidence hit | n | calls | USD |",
            "|---|---|---|---|---|---|---|---|"]
    for r in results:
        rows.append(f"| {r.backend} | {r.ci['with_memory_slot_accuracy']} | {r.ci['blank_slot_accuracy']} | "
                    f"{r.ci['uplift']} | {r.ci['evidence_hit_rate']} | {len(r.records)} | "
                    f"{r.cost.get('calls', 0)} | {r.cost.get('usd', 0)} |")
    return "\n".join(rows) + "\n"
