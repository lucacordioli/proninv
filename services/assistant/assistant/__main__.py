"""Entrypoint for running the assistant as a long-lived process:

    python -m assistant

Reads config from the environment (see .env.example at the repo root);
every value has a default, so this runs with no configuration against a
memory-api on localhost.
"""

from __future__ import annotations

import logging
import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("ASSISTANT_LOG_LEVEL", "INFO"))
    uvicorn.run(
        create_app(),
        host=os.environ.get("ASSISTANT_HOST", "0.0.0.0"),
        port=int(os.environ.get("ASSISTANT_PORT", "8100")),
    )
