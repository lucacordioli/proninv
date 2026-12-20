"""The **Transcript** box -- "who said what, when · separate architecture".

Both diagrams draw the transcript arriving from the capture layer, not
from the memory server: the Transcript box feeds the Recall trigger and
the Query builder, while the Memory API box feeds Candidate ranking.
Two inputs, two different jobs.

Concretely that transcript is architecture.md section 7's **Situation
update** -- section 8: "Read the situation from the situation updates:
who is present, what is on screen, what is being said." That stream
already runs the full length of the chain (window-buffer detects
meaningful change, ingest-forwarder delivers it, memory-api logs it) and
today has no consumer. This is its consumer.

Two implementations behind one protocol, for the same reason
`services/memory` makes its dataset a swappable axis: capture needs
screenpipe running natively on macOS, and nothing about recall should be
blocked on that. `ReplayTranscriptSource` feeds a fixed situation through
the identical interface, so a corpus transcript and a live meeting are
the same input as far as every stage downstream is concerned.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional, Protocol

import httpx

from ..models import Situation

logger = logging.getLogger(__name__)


class TranscriptSource(Protocol):
    def current(self) -> Optional[Situation]: ...


class ReplayTranscriptSource:
    """A fixed situation, for development and for reproducible demos.

    This is what makes the recall path testable and demoable while
    screenpipe is not running, and what will let the participant study
    replay a seeded earlier session deterministically.
    """

    def __init__(self, transcript: str, app_name: Optional[str] = None,
                 window_name: Optional[str] = None, speaker_ids: Optional[list[int]] = None) -> None:
        self._situation = Situation(
            as_of=datetime.now(timezone.utc),
            app_name=app_name,
            window_name=window_name,
            active_speaker_ids=speaker_ids or [],
            recent_transcript=transcript,
        )

    def current(self) -> Optional[Situation]:
        return self._situation


class LiveTranscriptSource:
    """The real one: the latest situation update, read from memory-api.

    Asks the Memory API rather than reading memory-api's state files
    directly -- the repo's rule is that a service owns its own state, and
    the capture chain's own boundary discipline (no cross-service imports,
    HTTP only) applies just as much here.

    Requires `GET /situation/latest` on memory-api. Returns `None` when
    nothing has been captured yet, which the trigger treats as "no
    moment", not as a failure.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: float = 5.0,
                 client: Optional[httpx.Client] = None) -> None:
        self.base_url = base_url or os.environ.get(
            "ASSISTANT_MEMORY_API_BASE_URL", "http://localhost:8000"
        )
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def current(self) -> Optional[Situation]:
        try:
            response = self._client.get("/situation/latest")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("LiveTranscriptSource: %s: %s", self.base_url, exc)
            return None

        try:
            payload = response.json()
        except ValueError:
            # An empty or non-JSON 200 -- a proxy, a gateway, a partial
            # response. Still "no situation", never an exception through
            # the recall path.
            logger.warning("LiveTranscriptSource: %s returned a non-JSON body", self.base_url)
            return None

        if not payload:
            return None
        return Situation(
            as_of=payload.get("as_of") or datetime.now(timezone.utc),
            app_name=payload.get("app_name"),
            window_name=payload.get("window_name"),
            active_speaker_ids=payload.get("active_speaker_ids", []),
            recent_transcript=payload.get("recent_transcript", ""),
        )
