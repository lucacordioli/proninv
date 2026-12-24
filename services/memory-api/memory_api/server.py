"""Entrypoint for running memory-api as a long-lived process:

    python -m memory_api

Reads config from the environment (memory.config.MemoryConfig + this
service's own MEMORY_API_* vars — see .env.example at the repo root)
and runs it under uvicorn. The stale-episode flush loop runs as a
background asyncio task, started via create_app's lifespan handler.
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from memory.config import MemoryConfig

from .app import create_app


def build_app():
    return create_app(
        config=MemoryConfig.from_env(),
        state_dir=Path(os.environ.get("MEMORY_API_STATE_DIR", "./state")),
        stale_after_seconds=float(os.environ.get("MEMORY_API_STALE_AFTER_SECONDS", "60")),
        background_flush_interval_seconds=float(
            os.environ.get("MEMORY_API_FLUSH_INTERVAL_SECONDS", "10")
        ),
    )


if __name__ == "__main__":
    uvicorn.run(
        build_app(),
        host=os.environ.get("MEMORY_API_HOST", "0.0.0.0"),
        port=int(os.environ.get("MEMORY_API_PORT", "8000")),
    )
