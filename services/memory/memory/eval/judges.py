"""Relevance judges: does this hit answer this query?

Three, each with a stated weakness, because no single one is honest on
its own (docs/experiments/memory/evaluation-audit.md, E2/E3):

- `lexical` -- token-overlap F1 between hit text and QMSum's abstractive
  answer. Rewards generic words ("decided", "system"); shown to produce
  false wins for keyword retrieval.
- `lexical-idf` -- the same overlap with each token weighted by
  log(N / df), df = number of meetings whose transcript contains it.
  "DARPA" counts, "decided" barely does. Needs the corpus to build.
- `provenance` -- containment: the share of the hit's own turns inside
  the query's `relevant_text_span`, **max over the hit's sources**
  (`provenance_containment`; pre-registration amendment 3). Immune to
  word choice. The earlier turn-range F1 is `provenance-f1`
  (`provenance`), kept for reference: it punished a two-turn claim for
  not covering a forty-turn span.

All three take a `SearchHit` (or a `Claim`, converted) and return a score
in [0, 1]; the harness applies a floor.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Iterable, Optional

from memory.datasource.evaluation import EvaluationQuery

from .hits import SearchHit, as_hit

_TOKEN_RE = re.compile(r"[a-z0-9]+")

Judge = Callable[[SearchHit, EvaluationQuery], float]


def tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def set_f1(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap == 0:
        return 0.0
    p, r = overlap / len(a), overlap / len(b)
    return 2 * p * r / (p + r)


def weighted_f1(a: set[str], b: set[str], weight: dict[str, float]) -> float:
    """Set F1 where each token counts `weight[token]` (default 1.0)."""
    if not a or not b:
        return 0.0
    w = lambda s: sum(weight.get(t, 1.0) for t in s)  # noqa: E731
    shared = w(a & b)
    if shared == 0:
        return 0.0
    p, r = shared / w(a), shared / w(b)
    return 2 * p * r / (p + r)


def lexical(unit, query: EvaluationQuery) -> float:
    return set_f1(tokens(as_hit(unit).text), tokens(query.relevant_text))


def provenance(unit, query: EvaluationQuery) -> float:
    """Best turn-range overlap over the hit's sources."""
    hit = as_hit(unit)
    if query.meeting_id is None or not query.relevant_spans:
        return 0.0
    query_turns: set[int] = set()
    for start, end in query.relevant_spans:
        query_turns |= set(range(start, end + 1))
    best = 0.0
    for source in hit.sources:
        if not source.complete or source.meeting_id != query.meeting_id:
            continue
        best = max(best, set_f1(source.turns(), query_turns))
    return best


class IdfWeights:
    """log(N / df) per token over a corpus of documents (one per meeting).
    Tokens unseen in the corpus get the maximum weight -- they are, by
    construction, the most specific."""

    def __init__(self, documents: Iterable[str]) -> None:
        docs = [tokens(d) for d in documents]
        self.n = max(len(docs), 1)
        df: Counter[str] = Counter()
        for d in docs:
            df.update(d)
        self.weight = {t: math.log(self.n / c) for t, c in df.items()}
        self.unseen = math.log(self.n) if self.n > 1 else 1.0

    def __getitem__(self, token: str) -> float:
        return self.weight.get(token, self.unseen)

    def get(self, token: str, default: float = 1.0) -> float:
        return self.weight.get(token, self.unseen)


def lexical_idf(weights: IdfWeights) -> Judge:
    def judge(unit, query: EvaluationQuery) -> float:
        return weighted_f1(tokens(as_hit(unit).text), tokens(query.relevant_text), weights)  # type: ignore[arg-type]

    judge.__name__ = "lexical_idf"
    return judge


def idf_from_rows(rows) -> IdfWeights:
    """One document per meeting, from records (any datasource)."""
    by_meeting: dict[str, list[str]] = {}
    for row in rows:
        by_meeting.setdefault(row.context.meeting_id or "_", []).append(row.text)
    return IdfWeights(" ".join(parts) for parts in by_meeting.values())


# -- speaker attribution (pre-registration amendment 1, section 4) ----------

# A name: one or more Capitalised tokens ("C", "Vaughan Gething", "PM",
# "Sian Gwenllian"); the run stops at the first lower-case word (the verb).
_NAME = r"(?P<who>[A-Z][\w-]*(?:\s+[A-Z][\w-]*)*)"
_QUERY_SPEAKER_RES = (
    # "What did C think about ...", "Why did the PM say ...", "What did Vaughan Gething think ..."
    re.compile(r"\b(?:[Ww]hat|[Ww]hy|[Hh]ow|[Ww]hen|[Ww]here)\s+did\s+(?:the\s+)?" + _NAME + r"\b"),
    # "What was A's opinion ...", "Summarize Tracey Breheny's view ..."
    re.compile(_NAME + r"'s\b"),
)
_NOT_A_SPEAKER = frozenset({"the", "they", "it", "that", "this", "group", "team", "meeting", "discussion", "summarize"})


def query_speaker(query: str) -> Optional[str]:
    """The person a query asks about, if it names one -- QMSum's "What
    did C think about ..." or "What did Vaughan Gething think ..." --
    else None. Mechanical on purpose: a regex, not a model, so the
    metric is a property of the query set."""
    for pattern in _QUERY_SPEAKER_RES:
        m = pattern.search(query)
        if not m:
            continue
        tokens = m.group("who").split()
        # A sentence-initial imperative ("Summarize Tracey Breheny's view")
        # is capitalised too; it is not part of the name.
        while tokens and tokens[0].lower() in _NOT_A_SPEAKER:
            tokens.pop(0)
        if tokens:
            return " ".join(tokens)
    return None


def speaker_matches(query_who: str, hit_speaker: Optional[str]) -> bool:
    """A query names a speaker by letter ("C") where the transcript says
    "Professor C", or by name ("Vaughan Gething") where the transcript
    says "Vaughan Gething AM". A match: every token of the query's name
    occurs in the label, or the query's single token is the label's last
    token. Case-insensitive. Stated in the pre-registration."""
    if not hit_speaker:
        return False
    who = query_who.lower().split()
    label = hit_speaker.lower().split()
    if not who or not label:
        return False
    if all(token in label for token in who):
        return True
    return len(who) == 1 and who[0] == label[-1]


def provenance_containment(unit, query: EvaluationQuery) -> float:
    """Share of the hit's own turns that fall inside the query's relevant
    spans, best over the hit's sources. For turn-level claims this is
    the honest question -- "is this claim drawn from the relevant part
    of the meeting?" -- where F1 punished a two-turn claim for not
    covering a forty-turn gold span. A page cited at episode width gets
    the share of the episode inside the span, the same as before."""
    hit = as_hit(unit)
    if query.meeting_id is None or not query.relevant_spans:
        return 0.0
    query_turns: set[int] = set()
    for start, end in query.relevant_spans:
        query_turns |= set(range(start, end + 1))
    best = 0.0
    for source in hit.sources:
        if not source.complete or source.meeting_id != query.meeting_id:
            continue
        turns = source.turns()
        if turns:
            best = max(best, len(turns & query_turns) / len(turns))
    return best
