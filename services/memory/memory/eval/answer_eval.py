"""Answer-level evaluation -- the headline of the 4-way comparison
(docs/experiments/memory/evaluation-plan.md, phase 2).

The unit-level harness compares five claims with five pages as if they
were the same thing (audit E4), scores the wiki on its keyword path
(E6), and lets word choice decide the winner (E2). This one asks the
question the thesis asks: **given the same meetings and the same
question, which memory lets the system answer correctly and point at
the right evidence?**

For every query and every backend:

    evidence  = retrieve(store, query, k)      -- the only thing that varies
    answer    = synthesise(query, evidence)    -- ONE prompt, ONE model, for all
    verdict   = judge(answer, gold)            -- a DIFFERENT model, fixed rubric
    citations = spans(evidence cited)  vs  QMSum relevant_text_span

Retrieval per backend: the claim stores hand over their top-k hits; the
wiki hands over the pages the gist's index-first selection would open
(`KarpathyLLMWikiStore.evidence`). The wiki's own `answer()` -- select
and synthesise with its own prompt -- is also run, as a separate row
labelled *native*, because it is the gist's path.

Two modes, because the deployed system has two surfaces
(evaluation-review.md A5/A6):

    synthesis   evidence -> one shared synthesis call -> answer. The
                *representation* test: what could this memory support?
    card        the top-1 hit's own text IS the answer; no model writes
                anything. The *deployed* test: what the recall card
                shows (`form_selector.py` keeps exactly one claim).
                Graded by the same judge against the same gold.

`floor` applies the store's similarity floor before anything is shown;
`ignore_status` is the status-blind ablation (superseded claims
retrievable).

Metrics per query, each with a paired-bootstrap interval over queries:

    correctness   1 correct · 0.5 partial · 0 incorrect / abstained (LLM judge)
    abstained     the answer said the evidence does not contain it
    rouge_l       LCS-F1 between answer and gold (cheap cross-check)
    citation_p    fraction of cited evidence whose sources overlap the gold span
    citation_r    fraction of gold-span turns covered by cited evidence

`--dump` writes every record to JSONL so a person can label a sample;
`agreement()` returns Cohen's kappa between the model judge and those
labels -- the number that says whether the judge can be trusted.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel

from memory.datasource.evaluation import EvaluationQuery

from .hits import Provenance, SearchHit, search_hits
from .judges import tokens
from .llm import LLMCall, cache_dir_for, model_for
from .meter import Meter
from .stats import Interval, bootstrap_ci, mean

logger = logging.getLogger(__name__)

Label = Literal["correct", "partial", "incorrect", "abstained"]
SCORE: dict[str, float] = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "abstained": 0.0}


class SynthAnswer(BaseModel):
    text: str = ""
    cited: list[str] = []          # evidence ids, e.g. "E2"
    abstained: bool = False


class Verdict(BaseModel):
    label: str = "incorrect"
    reason: str = ""


SYNTH_PROMPT = """You answer a question about a meeting using only the evidence given. \
Each piece of evidence has an id like E1.

Rules:
1. Answer from the evidence only. If the evidence does not contain the answer, set \
`abstained` to true and say so in one sentence.
2. Be concise and concrete: names, dates, decisions, owners. Two or three sentences at most.
3. In `cited`, list the ids of the evidence you actually used."""

JUDGE_PROMPT = """You grade an answer to a question about a meeting against a reference answer \
written by a human annotator.

Labels:
- correct: the answer states what the reference states; extra correct detail is fine.
- partial: the answer gets the main point but misses or blurs something the reference makes clear.
- incorrect: the answer contradicts the reference or answers something else.
- abstained: the answer says the information is not available.

Judge only against the reference. Do not reward fluency. Give the label and a one-sentence reason."""


@dataclass
class AnswerRecord:
    query: str
    meeting_id: Optional[str]
    gold: str
    answer: str
    label: str
    reason: str
    rouge_l: float
    citation_p: float
    citation_r: float
    selected_by: str
    n_evidence: int
    cited: list[str] = field(default_factory=list)
    kind: str = "specific"

    @property
    def score(self) -> float:
        return SCORE.get(self.label, 0.0)


@dataclass
class AnswerEvalResult:
    backend: str
    records: list[AnswerRecord]
    ci: dict[str, Interval] = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    judge_failures: int = 0     # queries dropped because the judge returned nothing (never scored as wrong)
    synth_failures: int = 0     # queries dropped because the synthesis returned nothing

    def summarise(self) -> "AnswerEvalResult":
        self.ci = _intervals(self.records)
        return self

    def strata(self) -> list["AnswerEvalResult"]:
        """One result per query kind, when there is more than one --
        the pooled number is never the only one shown."""
        kinds = sorted({r.kind for r in self.records})
        if len(kinds) < 2:
            return []
        out = []
        for kind in kinds:
            part = AnswerEvalResult(backend=f"{self.backend} · {kind}", records=[r for r in self.records if r.kind == kind],
                                    judge_failures=0, synth_failures=0)
            part.ci = _intervals(part.records)
            out.append(part)
        return out

    def series(self, metric: str) -> list[float]:
        if metric == "correctness":
            return [r.score for r in self.records]
        return [getattr(r, metric) for r in self.records]


def _intervals(records: list[AnswerRecord]) -> dict[str, Interval]:
    return {
        "correctness": bootstrap_ci([r.score for r in records]),
        "abstained": bootstrap_ci([1.0 if r.label == "abstained" else 0.0 for r in records]),
        "rouge_l": bootstrap_ci([r.rouge_l for r in records]),
        "citation_p": bootstrap_ci([r.citation_p for r in records if r.kind != "general"]),
        "citation_r": bootstrap_ci([r.citation_r for r in records if r.kind != "general"]),
    }


# --- retrieval -----------------------------------------------------------

def retrieve(store, query: str, k: int, floor: float = 0.0, ignore_status: bool = False,
             keywords_only: bool = False) -> tuple[list[SearchHit], str]:
    """The one step that differs per backend -- and it is the same call
    for all of them: `search_hits()`, what `GET /search` serves. A wiki
    answers it with its index-first selection; `keywords_only` forces
    its no-model fallback, the harness's baseline."""
    filters: dict = {"k": k}
    if ignore_status:
        filters["include_superseded"] = True
    if keywords_only:
        filters["keywords_only"] = True
    hits = search_hits(store, query, filters, floor=floor)[:k]
    return hits, getattr(store, "last_selected_by", "ranking")


def budget(hits: list[SearchHit], tokens: int, model: str) -> list[SearchHit]:
    """Cut the evidence to a total token budget, in rank order: a hit
    that does not fit is truncated to what is left, later hits are
    dropped. Five pages carry many times the text of five claims; the
    k-matched comparison gives the wiki more to answer from, the
    token-matched one (`--evidence-tokens`) gives every backend the same.
    Provenance is kept on a truncated hit (its cited turns are
    unchanged). `tokens <= 0` means no budget."""
    if tokens <= 0:
        return hits
    import litellm
    from memory.distill.llm_claim_extractor import chunk_text

    out: list[SearchHit] = []
    left = tokens
    for hit in hits:
        if left <= 0:
            break
        n = litellm.token_counter(model=model, text=hit.text)
        if n <= left:
            out.append(hit)
            left -= n
        else:
            piece = chunk_text(hit.text, model, left)[0] if left > 0 else ""
            if piece.strip():
                out.append(SearchHit(id=hit.id, text=piece, subject=hit.subject, sources=hit.sources,
                                     status=hit.status, score=hit.score))
            break
    return out


def render_evidence(hits: list[SearchHit]) -> str:
    if not hits:
        return "(no evidence)"
    lines = []
    for i, hit in enumerate(hits, start=1):
        head = f"E{i}" + (f" — {hit.subject}" if hit.subject else "")
        lines.append(f"{head}\n{hit.text}")
    return "\n\n".join(lines)


# --- scoring -------------------------------------------------------------

def rouge_l(a: str, b: str) -> float:
    """LCS-based F1 over tokens, in order. The cheap cross-check beside
    the LLM judge; never the headline."""
    x, y = _seq(a), _seq(b)
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y, start=1):
            cur.append(prev[j - 1] + 1 if xi == yj else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(x), lcs / len(y)
    return 2 * p * r / (p + r)


def _seq(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9]+", text.lower())


def citation_scores(cited: list[SearchHit], query: EvaluationQuery) -> tuple[float, float]:
    """precision: cited hits whose sources touch the gold span;
    recall: gold-span turns covered by any cited source."""
    if query.meeting_id is None or not query.relevant_spans:
        return 0.0, 0.0
    gold: set[int] = set()
    for start, end in query.relevant_spans:
        gold |= set(range(start, end + 1))
    if not cited:
        return 0.0, 0.0
    covered: set[int] = set()
    good = 0
    for hit in cited:
        turns: set[int] = set()
        for source in hit.sources:
            if source.complete and source.meeting_id == query.meeting_id:
                turns |= source.turns()
        if turns & gold:
            good += 1
        covered |= turns & gold
    return good / len(cited), len(covered) / len(gold) if gold else 0.0


# --- the run ---------------------------------------------------------------

class AnswerEvaluator:
    def __init__(
        self,
        synth: Optional[LLMCall] = None,
        judge: Optional[LLMCall] = None,
        k: int = 5,
        allow_same_judge: Optional[bool] = None,
        mode: str = "synthesis",
        floor: float = 0.0,
        ignore_status: bool = False,
        keywords_only: bool = False,
        evidence_tokens: int = 0,
    ) -> None:
        self.synth = synth or LLMCall(model_for("synth"), cache_dir_for("synth"))
        self.judge = judge or LLMCall(model_for("judge"), cache_dir_for("judge"), salted=False)
        self.k = k
        if mode not in ("synthesis", "card"):
            raise ValueError("mode must be 'synthesis' or 'card'")
        self.mode = mode
        self.floor = floor
        self.ignore_status = ignore_status
        self.keywords_only = keywords_only
        self.evidence_tokens = evidence_tokens
        allow = allow_same_judge if allow_same_judge is not None else os.environ.get("MEMORY_EVAL_ALLOW_SAME_JUDGE") == "1"
        if self.synth.model == self.judge.model and not allow:
            raise ValueError(
                f"judge model equals synthesis model ({self.judge.model}); a model must not grade its own prose. "
                "Set MEMORY_EVAL_JUDGE_MODEL, or MEMORY_EVAL_ALLOW_SAME_JUDGE=1 to accept the caveat."
            )

    def synthesise(self, query: str, hits: list[SearchHit]) -> Optional[SynthAnswer]:
        return self.synth(SYNTH_PROMPT, f"Question: {query}\n\nEvidence:\n\n{render_evidence(hits)}", SynthAnswer)

    def grade(self, query: str, answer: str, gold: str) -> Optional[Verdict]:
        return self.judge(JUDGE_PROMPT, f"Question: {query}\n\nReference answer: {gold}\n\nAnswer to grade: {answer}", Verdict)

    def evaluate(self, store, queries: list[EvaluationQuery], backend: str, native: bool = False) -> AnswerEvalResult:
        """`native=True` runs the wiki's own `answer()` (its prompt, its
        selection) instead of the shared synthesis -- the gist's path,
        reported as its own row."""
        label = f"{backend} (native)" if native else f"{backend} [{self.mode}]"
        if self.evidence_tokens and not native and self.mode == "synthesis":
            label += f" @{self.evidence_tokens}tok"
        result = AnswerEvalResult(backend=label, records=[])
        with Meter() as meter:
            for query in queries:
                record = self._one(store, query, native)
                if record is None:
                    result.synth_failures += 1
                    continue
                if record.label == "":               # the judge call failed: not a wrong answer, a missing grade
                    result.judge_failures += 1
                    continue
                result.records.append(record)
        result.cost = meter.row()
        return result.summarise()

    def _one(self, store, query: EvaluationQuery, native: bool) -> Optional[AnswerRecord]:
        if native:
            if not hasattr(store, "answer"):
                raise ValueError(f"--native is the wiki's own answer(); {type(store).__name__} has none")
            reply = store.answer(query.query, k=self.k, log_query=False)
            if reply.failed:
                return None
            text, selected_by = reply.text, reply.selected_by
            cited_hits = [SearchHit(id=uuid5(NAMESPACE_URL, f"wiki:{p.slug}"), text=p.body, subject=p.subject,
                                    sources=[Provenance(s.meeting_id, s.turn_start, s.turn_end) for s in p.sources])
                          for p in reply.pages]
            n_evidence = len(reply.pages)
            # The wiki's prompt says "I don't know" in prose; an empty
            # page list is the only structural abstain. A text answer
            # with no cited page is still graded -- the judge's
            # `abstained` label catches the prose form.
            abstained = not text.strip()
            cited_ids = [f"E{i}" for i in range(1, len(cited_hits) + 1)]
        elif self.mode == "card":
            hits, selected_by = retrieve(store, query.query, self.k, self.floor, self.ignore_status, self.keywords_only)
            n_evidence = len(hits)
            if not hits:                          # nothing above the floor: the card stays silent
                text, abstained, cited_hits, cited_ids = "", True, [], []
            else:
                text, abstained = hits[0].text, False
                cited_hits, cited_ids = [hits[0]], ["E1"]
        else:
            hits, selected_by = retrieve(store, query.query, self.k, self.floor, self.ignore_status, self.keywords_only)
            hits = budget(hits, self.evidence_tokens, self.synth.model)
            synth = self.synthesise(query.query, hits)
            if synth is None:
                return None
            text, abstained = synth.text, synth.abstained
            by_id = {f"E{i}": h for i, h in enumerate(hits, start=1)}
            cited_ids = list(dict.fromkeys(c for c in synth.cited if c in by_id))   # deduped, order kept
            cited_hits = [by_id[c] for c in cited_ids]
            n_evidence = len(hits)

        label, reason = "", ""
        if abstained:
            label, reason = "abstained", "the answer abstained" if text else "nothing above the floor"
        else:
            verdict = self.grade(query.query, text, query.relevant_text)
            if verdict is not None:
                label = verdict.label if verdict.label in SCORE else "incorrect"
                reason = verdict.reason
        p, r = citation_scores(cited_hits, query)
        return AnswerRecord(
            query=query.query, meeting_id=query.meeting_id, gold=query.relevant_text, answer=text,
            label=label, reason=reason, rouge_l=rouge_l(text, query.relevant_text),
            citation_p=p, citation_r=r, selected_by=selected_by, n_evidence=n_evidence, cited=cited_ids,
            kind=query.kind,
        )


# --- reporting -------------------------------------------------------------

def dump(result: AnswerEvalResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in result.records:
            f.write(json.dumps({"backend": result.backend, **asdict(record)}) + "\n")


def agreement(model_labels: list[str], human_labels: list[str]) -> float:
    """Cohen's kappa between the model judge and a person on the same
    items. Below ~0.6 the judge is not trustworthy on this rubric."""
    if len(model_labels) != len(human_labels) or not model_labels:
        raise ValueError("need two equal, non-empty label lists")
    n = len(model_labels)
    labels = sorted(set(model_labels) | set(human_labels))
    agree = sum(1 for a, b in zip(model_labels, human_labels) if a == b) / n
    expected = sum((model_labels.count(l) / n) * (human_labels.count(l) / n) for l in labels)
    return 1.0 if expected == 1.0 else (agree - expected) / (1 - expected)


def render(results: list[AnswerEvalResult]) -> str:
    head = "| backend | correctness | abstained | ROUGE-L | citation P | citation R | n | calls | USD | s |"
    rule = "|---|---|---|---|---|---|---|---|---|---|"
    rows = [head, rule]
    for r in [x for res in results for x in (res, *res.strata())]:
        c = r.cost
        rows.append(
            f"| {r.backend} | {r.ci['correctness']} | {r.ci['abstained'].mean:.2f} | {r.ci['rouge_l'].mean:.3f} | "
            f"{r.ci['citation_p']} | {r.ci['citation_r']} | {len(r.records)} | {c.get('calls', 0)} | {c.get('usd', 0)} | {c.get('seconds', 0)} |"
        )
    return "\n".join(rows) + "\n"
