"""The **Query builder** box -- "T1: what to retrieve?".

Turns the current situation into query text plus filters. architecture.md
section 6: it composes the query, it does not search, and it never sees a
vector.

One T1 call, and a deterministic fallback when that call is unavailable
or times out. The fallback matters more than it looks: a recall path that
cannot run without a reachable LLM is a recall path that cannot be
demonstrated offline, and the raw transcript tail is a genuinely usable
query against a keyword store -- weaker than a distilled one, not
useless.

The transcript is trimmed to the last `window_chars` because 08-27 asked
for "the last X seconds of conversation" as context. Characters rather
than seconds: the situation carries a transcript tail, not a timestamped
turn list, so seconds are not recoverable from it. Where that difference
matters is when speech is sparse -- a long silence means the same tail
spans far more wall-clock time than intended.
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel

from ..models import Intent, MemoryQuery
from ..pipeline.llm_tiers import LLMTiers
from .keywords import Horizon, horizon_of, keywords_for

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You turn a snippet of an ongoing conversation into a search query \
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
    query: str
    horizon: Horizon = "any"


class QueryBuilder:
    def __init__(self, llm: Optional[LLMTiers] = None, window_chars: int = 1200, k: int = 5) -> None:
        self.llm = llm
        self.window_chars = window_chars
        self.k = k

    def __call__(self, intent: Intent) -> MemoryQuery:
        # Strip AFTER slicing too: a character window cuts mid-word, so the
        # tail routinely starts with a fragment or a space, and that fragment
        # goes straight into the query text a keyword store matches on.
        full = intent.situation.recent_transcript.strip()
        tail = full[-self.window_chars :].strip()
        # A character window cuts a turn in half; when the transcript is
        # speaker-labelled (one turn per line) start at the next full turn
        # -- a leading fragment ("nything o") went straight into the query.
        # Only when the window did cut: a short transcript's first line is
        # the question itself (2026-09-22: "what did she just say" was lost).
        cut = tail.find("\n")
        if len(full) > self.window_chars and 0 < cut < 200:
            tail = tail[cut + 1:].strip()

        # Considered and rejected (2026-09-27): skipping this call when the
        # transcript is one short question. It would save a T1 round trip,
        # but the draft also carries the model's horizon ("past" for "the
        # numbers she gave in the first lecture") and rewrites "are we
        # shipping friday or monday" into "the friday deploy window" -- the
        # query the keyword store can match. Both are lost without it.
        draft = self._draft(tail)
        text = (draft.query.strip() if draft else "") or tail
        # An explicit cue in the conversation beats the model's guess, and
        # the model only decides what the cues leave open.
        #
        # 2026-09-22: the press model is a nano tier and it read "the MITA
        # slides from the first lecture ... the numbers she gave" as
        # "recent". That weights the raw screen store over the wiki, so a
        # question about a lecture in February was answered from an OCR
        # frame of the user's own editor -- while the wiki had returned
        # exactly the right pages (bandwidth, input modalities, speech
        # recognition) and they were ranked below desktop chrome.
        # `horizon_of` fires only on narrow, high-precision phrases ("the
        # first lecture", "what did she just say"), and checks the recent
        # ones first, so "recent" still wins when a turn carries both.
        # The keywords are for the raw store, which is searched one word
        # at a time (recall/keywords.py).
        #
        # "recent" needs evidence, never a guess. The two mistakes are not
        # symmetric: reading a lecture question as "recent" weights the
        # raw screen store above the wiki and answers from whatever
        # happened to be on screen, while reading a screen question as
        # "any" merely stops boosting rows the raw store still returns.
        # Measured 2026-09-22 on the course tour: the model called three
        # plain lecture questions (css units, composition API, error
        # types) "recent" with nothing in the conversation to support it.
        # So the model may reach "past", and only a cue may reach
        # "recent".
        cue = horizon_of(tail)
        if cue != "any":
            horizon = cue
        elif draft is not None and draft.horizon != "recent":
            horizon = draft.horizon
        else:
            horizon = "any"
        return MemoryQuery(
            text=text,
            filters=self._filters(intent),
            k=self.k,
            horizon=horizon,
            keywords=keywords_for(text, tail),
            not_after=intent.situation.as_of,
            exclude_own_since=intent.situation.since,
            exclude_own_words=str(intent.payload.get("request") or "").strip() or None,
        )

    def _distill(self, tail: str) -> Optional[str]:
        draft = self._draft(tail)
        return draft.query.strip() if draft is not None else None

    def _draft(self, tail: str) -> Optional[QueryDraft]:
        if self.llm is None:
            return None
        draft = self.llm.structured(self.llm.t1, SYSTEM_PROMPT, tail, QueryDraft)
        if draft is None or not draft.query.strip():
            logger.info("QueryBuilder: T1 gave no query, falling back to the raw transcript tail")
            return None
        return draft

    def _filters(self, intent: Intent) -> dict:
        """Section 8: "narrowed by person when identity is known". Speaker
        identity today is screenpipe's integer diarization ids, which are
        not stable people (see docs/architecture/services/window-buffer.md),
        so no person filter is applied yet -- section 8's own instruction
        is to relax the filter rather than the query when identity is
        unavailable, which is exactly this case.
        """
        return {}
