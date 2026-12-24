"""Thin HTTP client for services/memory-api's Ingest / Situation-update
endpoints (architecture.md section 7).

Failures are reported as `False`, not raised — the forwarder's retry
behavior comes from the cursor simply not advancing past a failed line,
not from exception handling here.
"""

from __future__ import annotations

import os

import httpx
from window_buffer.events import IngestEvent, SituationUpdate

DEFAULT_TIMEOUT_SECONDS = float(os.environ.get("INGEST_FORWARDER_TIMEOUT_SECONDS", "") or 10.0)


class ForwarderClient:
    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ForwarderClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def post_ingest(self, event: IngestEvent) -> bool:
        return self._post("/ingest", event)

    def post_situation(self, event: SituationUpdate) -> bool:
        return self._post("/situation", event)

    def _post(self, path: str, event: IngestEvent | SituationUpdate) -> bool:
        try:
            resp = self._client.post(
                path,
                content=event.model_dump_json(),
                headers={"Content-Type": "application/json"},
            )
            return 200 <= resp.status_code < 300
        except httpx.HTTPError:
            return False
