"""AXIS 1 extension — ground-truth relevance judgments for retrieval
evaluation (memory/evaluate.py, architecture.md section 12). Only real
corpora that actually ship question/answer pairs (QMSum) implement this;
`stub`/`ami` don't, since neither has such ground truth. A `DataSource`
that also implements this protocol can be both segmented into episodes
(`load()`) and evaluated for retrieval quality (`load_evaluation_queries()`)
from the exact same underlying data.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from pydantic import BaseModel


class EvaluationQuery(BaseModel):
    """One query -> ground-truth-relevant-text pair. `query` is what gets
    searched for; `relevant_text` is what a returned Claim's text is
    compared against to judge relevance (lexical token-overlap F1 in
    evaluate.py — see that module's docstring for why not embedding
    similarity).

    `meeting_id`/`relevant_spans` are the turn-index provenance
    alternative ground truth (QMSum's `relevant_text_span`, possibly
    several disjoint `(start, end)` ranges): used by
    `evaluate.provenance_overlap_f1` instead of `relevant_text`. Both
    `None`/`[]` by default -- only `QMSumDataSource` populates them
    today, and any judge that doesn't use them simply ignores them.
    """

    query: str
    relevant_text: str
    meeting_id: Optional[str] = None
    relevant_spans: list[tuple[int, int]] = []
    # The stratum a result is reported in: QMSum's `specific` (a fact
    # with a turn span) or `general` (summarise the discussion; no span,
    # so citation metrics do not apply). The mix decides which
    # representation wins, so the two are never pooled silently.
    kind: str = "specific"


@runtime_checkable
class EvaluationDataSource(Protocol):
    def load_evaluation_queries(self) -> list[EvaluationQuery]: ...
