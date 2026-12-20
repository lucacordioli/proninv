"""The query as the deployed recall path actually builds it
(docs/experiments/memory/evaluation-review.md, A1/A2; evaluation-plan
phase 5 done faithfully).

At runtime the input to memory is not a question. `window_buffer`
joins the last 180 s of speech turns with spaces, drops speaker labels,
and keeps the **last 280 characters** (`TurnWindow.recent_transcript`).
The assistant's `QueryBuilder` then makes **one T1 call** that turns
that tail into a one-sentence "statement of the subject being
discussed"; if the call fails it searches with the raw tail.

This module reproduces both steps inside the evaluation, without
importing the assistant package (the memory service must not depend on
it): the prompt below is `assistant/recall/query_builder.py`'s
`SYSTEM_PROMPT`, copied verbatim and pinned by a test on the assistant
side, so a drift between the two is caught.

    situation(query, chars=280)   the 280-char tail before the relevant span
    distil(text)                  one T1 call -> one sentence; None on failure
    shape(queries, distil=True)   both, with the raw tail as fallback, and
                                  `EvaluationQuery.query` replaced

`MEMORY_EVAL_T1_MODEL` picks the distillation model (falls back to
`MEMORY_LLM_MODEL`) -- the same tier the assistant uses (`ASSISTANT_T1_MODEL`).
"""

from __future__ import annotations

import os
import os
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel

from memory.datasource.evaluation import EvaluationQuery

from .llm import LLMCall, cache_dir_for

# window_buffer.TurnWindow.recent_transcript's default. Deliberately the
# same env var, not an import: window-buffer is capture-side and this
# package is server-side, and the two never import each other. Set
# WINDOW_BUFFER_TRANSCRIPT_CHARS and the deployed tail and the evaluated
# tail move together; leave it unset and both are 280.
RECALL_WINDOW_CHARS = int(os.environ.get("WINDOW_BUFFER_TRANSCRIPT_CHARS", "") or 280)

# Verbatim copy of assistant/recall/query_builder.py::SYSTEM_PROMPT.
QUERY_BUILDER_PROMPT = """You turn a snippet of an ongoing conversation into a search query \
against a memory of past meetings and lectures, which holds short plain-language notes \
of what was decided, promised, discussed or taught, one note per topic.

Write the query as one complete plain sentence that names the topic the speakers are \
trying to recall and the specific thing they want from it -- the way the note about it \
would be titled and what it would list. Name the topic with the field's own term when \
the speakers use it (the method, the system, the principle, the lecture subject), and \
keep that term even if they also describe it loosely. Never copy a fragment of the \
snippet as the query; a fragment such as "the fetching helpers" or "four of them" \
retrieves nothing. Not a question, no preamble such as "memory:" or "notes about". Keep \
proper nouns, project names, dates and numbers exactly as they appear; they are the \
strongest retrieval signal. Do not invent detail that is not in the snippet.

Examples: two students unsure which of the four Nuxt data-fetching helpers caches \
across components -> "the Nuxt composition API data-fetching helpers and which one \
caches data across components"; a meeting about keeping the LCD given the budget -> \
"the LCD display on the remote control and its cost against the budget".

Also set `horizon`: "recent" when the speakers reach for something from the last hour \
of their own doing -- what they were just playing, reading or looking at on their \
screen, what someone in this conversation just said; "past" when they recall an \
earlier lecture or meeting; "any" otherwise."""


class QueryDraft(BaseModel):
    query: str = ""


@dataclass
class ShapedQuery:
    original: EvaluationQuery
    tail: str
    distilled: Optional[str]     # None when the call failed -> the raw tail is searched

    @property
    def text(self) -> str:
        return self.distilled or self.tail

    @property
    def used(self) -> str:
        return "distilled" if self.distilled else "raw-tail"

    def as_query(self) -> EvaluationQuery:
        return self.original.model_copy(update={"query": self.text})


def tail(text: str, chars: int = RECALL_WINDOW_CHARS) -> str:
    """What `TurnWindow.recent_transcript` returns: space-joined speech,
    last `chars` characters, then stripped like `QueryBuilder` does."""
    joined = " ".join(text.split())
    return (joined if len(joined) <= chars else joined[-chars:]).strip()


class Distiller:
    def __init__(self, llm: Optional[LLMCall] = None) -> None:
        model = os.environ.get("MEMORY_EVAL_T1_MODEL") or os.environ.get("MEMORY_LLM_MODEL", "openai/gpt-4o-mini")
        self.llm = llm or LLMCall(model, cache_dir_for("t1"))

    def __call__(self, snippet: str) -> Optional[str]:
        draft = self.llm(QUERY_BUILDER_PROMPT, snippet, QueryDraft)
        text = (draft.query if draft else "").strip()
        return text or None


def shape(queries: list[EvaluationQuery], distiller: Optional[Distiller] = None,
          chars: int = RECALL_WINDOW_CHARS) -> list[ShapedQuery]:
    """`queries` carry the transcript window in `.query` (from
    `QMSumDataSource.load_situation_queries(labels=False)`); this cuts
    it to the runtime window and, when a distiller is given, distils it."""
    out: list[ShapedQuery] = []
    for q in queries:
        snippet = tail(q.query, chars)
        distilled = distiller(snippet) if distiller is not None else None
        out.append(ShapedQuery(original=q, tail=snippet, distilled=distilled))
    return out
