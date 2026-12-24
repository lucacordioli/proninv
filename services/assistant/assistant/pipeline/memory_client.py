"""The **Memory API** box, from the assistant's side.

architecture.md section 6 is explicit about the division of labour, and
this module is the whole of the assistant's half of it:

    "Recall and Actions prepare queries, not searches. Each composes the
     query text it needs... together with its filters. Neither embeds
     anything and neither sees a vector. The Memory API executes them...
     Because the floor lives here, Recall and Actions cannot drift apart
     on what counts as relevant."

So this client sends text and filters and gets claims back. It never
imports the memory package and never touches the store.

`GET /search` now takes `q`, `k`, `floor` and `include_superseded` and
returns every claim with the store's own `score` (keyword-overlap ratio,
cosine similarity, or page score), cut at `k` and at the floor. The
floor therefore lives server-side, as section 6 says; this client only
forwards the number. Before 2026-09-06 the endpoint ignored `k`,
returned the whole corpus unscored, and `CandidateRanking` ranked by
list position -- see docs/experiments/memory/evaluation-review.md, A3/A4.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from datetime import datetime

import httpx

from ..models import MemoryQuery

logger = logging.getLogger(__name__)


class MemoryClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 10.0,
        client: Optional[httpx.Client] = None,
        similarity_floor: Optional[float] = None,
    ) -> None:
        self.base_url = base_url or os.environ.get(
            "ASSISTANT_MEMORY_API_BASE_URL", "http://localhost:8000"
        )
        # Sent to the server as `floor`; 0 means "the server's default".
        # The same number NoveltyGate used to apply client-side to a
        # positional proxy -- now applied server-side to a real score.
        self.similarity_floor = (
            similarity_floor if similarity_floor is not None
            else float(os.environ.get("ASSISTANT_SIMILARITY_FLOOR", "0") or 0)
        )
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "MemoryClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def overview(self, max_age_seconds: float = 120.0) -> str:
        """The memory's overview page as context for the answer step
        (`GET /overview`); cached for a while, it changes only on ingest."""
        import time

        now = time.monotonic()
        cached = getattr(self, "_overview", None)
        if cached is not None and now - cached[0] < max_age_seconds:
            return cached[1]
        text = ""
        try:
            response = self._client.get("/overview")
            response.raise_for_status()
            text = str(response.json().get("text") or "")
        except (httpx.HTTPError, ValueError) as exc:
            logger.info("MemoryClient: /overview unavailable against %s: %s", self.base_url, exc)
        self._overview = (now, text)
        return text

    def episodes(self, since: datetime, until: datetime, limit: int = 300) -> list[dict[str, Any]]:
        """Every episode that overlaps [since, until] as memory-api's digest
        (`GET /episodes`): time, apps, window titles, what was said. The
        span summary reads a day this way (2026-09-28). Raises on failure:
        the caller says "could not read" rather than "nothing happened"."""
        response = self._client.get("/episodes", params={"since": since.isoformat(), "until": until.isoformat(), "limit": limit})
        response.raise_for_status()
        return list(response.json().get("episodes", []))

    def search(self, query: MemoryQuery) -> list[dict[str, Any]]:
        """Returns raw claim dicts in the store's rank order, each with
        the store's `score`, already cut at `k` and at the server-side
        similarity floor (`/search?q&k&floor` -- architecture.md section
        6 puts the floor in the Memory API). Other filters are sent as
        query params; `/search` honours `include_superseded` and ignores
        the rest today. An empty result is a normal answer, not an error
        -- section 8's "silence is the correct output most of the time"
        starts here.
        """
        params: dict[str, Any] = {"q": query.text, "k": query.k}
        if self.similarity_floor > 0:
            params["floor"] = self.similarity_floor
        params.update(query.filters)

        try:
            response = self._client.get("/search", params=params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            # A memory server that is down must not raise through the
            # recall path -- it surfaces nothing, and the trace says why.
            logger.warning("MemoryClient: /search failed against %s: %s", self.base_url, exc)
            return []

        return response.json().get("results", [])

    def versions(self, ids: list[str]) -> dict[str, str]:
        """The version memory holds of each claim (`GET /versions?ids=`), for
        the lifecycle ledger (lifecycle.py): a claim that changed has another
        version. A claim memory does not hold is left out. Raises on a
        failure, and on a reply about other ids than were asked: "could not
        ask" must never read as "unchanged"."""
        if not ids:
            return {}
        response = self._client.get("/versions", params={"ids": ",".join(ids)})
        response.raise_for_status()
        body = response.json()
        held, missing = dict(body.get("versions") or {}), list(body.get("missing") or [])
        if set(held) | set(missing) != set(ids):
            raise ValueError(f"/versions answered for {sorted(set(held) | set(missing))}, asked for {sorted(ids)}")
        return {str(claim): str(version) for claim, version in held.items()}
