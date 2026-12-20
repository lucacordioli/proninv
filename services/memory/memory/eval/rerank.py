"""The missing cell of the 2×2 (evaluation-review.md §2, item 1).

The wiki spends one model call at query time -- it reads the index and
names the pages to open. The claim stores spend none. A wiki win could
therefore be the call, not the representation. This wrapper gives any
store the same query-time call, so the comparison becomes

                       no query-time model    query-time model
    claims             keyword / vector / hybrid    + `--rerank`
    pages              wiki `--keywords-only`       wiki (index-first)

and a difference between the two columns is the call, between the two
rows the representation.

Mechanics, kept parallel to the wiki's `_select`: the base store's
ranking supplies a pool (`pool`, default 20) of hits; the model is shown
them as a numbered list with subject and text -- the analogue of an
index line -- and names at most k, most relevant first. Chosen hits are
scored 1.0 (the model judged them relevant, as the wiki's pages are),
so the same floor rule applies. If the call fails, the base ranking's
top-k is returned and `last_selected_by` says "ranking".

Cached like every other evaluation call (`MEMORY_EVAL_RERANK_MODEL`,
default the synthesis model; `MEMORY_LLM_CACHE_DIR`).
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel

from memory.models import Claim

from .hits import SearchHit, search_hits
from .llm import LLMCall, cache_dir_for, model_for

DEFAULT_POOL = 20

RERANK_PROMPT = """You answer questions from a memory of meeting transcripts. \
You are shown candidate memory entries -- each with an id, a subject and its text -- and a question.

Name the entries worth reading to answer it, most relevant first, at most {k}. \
Use the ids exactly as written. If no entry is relevant, return an empty list."""


class Picked(BaseModel):
    ids: list[str] = []


class RerankedStore:
    """Any store, plus one query-time model call. Everything except
    `search_hits` / `search_scored` / `search` is the base store's."""

    def __init__(self, base, llm: Optional[LLMCall] = None, pool: int = DEFAULT_POOL) -> None:
        self.base = base
        self.llm = llm or LLMCall(model_for("rerank"), cache_dir_for("rerank"))
        self.pool = pool
        self.last_selected_by = "ranking"

    def __getattr__(self, name: str) -> Any:          # write(), log_path, answer(), ...
        return getattr(self.base, name)

    def search_hits(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[SearchHit]:
        filters = dict(filters or {})
        k = int(filters.get("k", 5))
        candidates = search_hits(self.base, query, {**filters, "k": self.pool})[: self.pool]
        if not candidates:
            self.last_selected_by = "ranking"
            return []
        listing = "\n\n".join(
            f"C{i}" + (f" — {h.subject}" if h.subject else "") + f"\n{h.text}" for i, h in enumerate(candidates, start=1)
        )
        reply = self.llm(RERANK_PROMPT.format(k=k), f"Candidates:\n\n{listing}\n\nQuestion: {query}", Picked)
        if reply is None:
            self.last_selected_by = "ranking"
            return candidates[:k]
        self.last_selected_by = "rerank"
        by_id = {f"C{i}": h for i, h in enumerate(candidates, start=1)}
        chosen: list[SearchHit] = []
        for cid in reply.ids:
            hit = by_id.get(cid.strip().upper())
            if hit is not None and hit not in chosen:
                chosen.append(hit)
        return [SearchHit(id=h.id, text=h.text, subject=h.subject, sources=h.sources, status=h.status, score=1.0)
                for h in chosen[:k]]

    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None):
        """Claim shape for the unit harness's judges (a claim store
        underneath; the wiki has its own `search_hits`)."""
        hits = self.search_hits(query, filters)
        claims = {c.id: c for c in self.base.search(query, {**(filters or {}), "k": self.pool})}
        return [(claims[h.id], h.score) for h in hits if h.id in claims]

    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]:
        return [c for c, _ in self.search_scored(query, filters)]


def maybe_rerank(store, enabled: bool):
    return RerankedStore(store) if enabled else store
