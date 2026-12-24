"""Entrypoint for running ingest-forwarder as a long-lived process:

    python -m forwarder

Reads its config from the environment (see .env.example at the repo
root). CAPTURE_STATE_DIR must point at the same directory window-buffer
writes its outbox to — this drains that outbox, it doesn't produce it.
"""

from __future__ import annotations

import os
from pathlib import Path

from .turn_stream import run_forever

if __name__ == "__main__":
    run_forever(
        state_dir=Path(os.environ.get("CAPTURE_STATE_DIR", "./state")),
        base_url=os.environ.get("MEMORY_SERVER_BASE_URL", "http://localhost:8000"),
        poll_interval_seconds=float(os.environ.get("INGEST_FORWARDER_POLL_INTERVAL_SECONDS", "5")),
    )
