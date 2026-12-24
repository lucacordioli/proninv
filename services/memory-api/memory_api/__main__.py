"""`python -m memory_api` entrypoint — see server.py for the actual setup."""

from __future__ import annotations

import logging
import os

import uvicorn

from .server import build_app

if __name__ == "__main__":
    # uvicorn configures only its own loggers; without a root handler the
    # app's INFO lines (search timing, ingest) never reach the console.
    logging.basicConfig(level=os.environ.get("MEMORY_API_LOG_LEVEL", "INFO"), format="%(levelname)s:%(name)s:%(message)s")
    uvicorn.run(
        build_app(),
        host=os.environ.get("MEMORY_API_HOST", "0.0.0.0"),
        port=int(os.environ.get("MEMORY_API_PORT", "8000")),
    )
