"""Runs the web instance's assistant (docs/architecture/services/web-assistant.md;
not a box of the model: the process that holds its responsibilities).
`python -m web_assistant`, port `WEB_ASSISTANT_PORT` (default 8090)."""

import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("WEB_ASSISTANT_PORT", "8090")))
