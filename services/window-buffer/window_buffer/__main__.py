"""Entrypoint for running window-buffer as a long-lived process:

    python -m window_buffer

Reads its config from the environment (see .env.example at the repo
root); every value has a default so this runs with zero configuration
against a locally-running screenpipe.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .daemon import run_forever

if __name__ == "__main__":
    # Without this only WARNING and above reach stderr (Python's last-resort
    # handler), so "screenpipe reachable again" would never be seen.
    logging.basicConfig(level=os.environ.get("WINDOW_BUFFER_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_forever(
        screenpipe_base_url=os.environ.get("SCREENPIPE_BASE_URL", "http://localhost:3030"),
        state_dir=Path(os.environ.get("CAPTURE_STATE_DIR", "./state")),
        window_seconds=float(os.environ.get("WINDOW_SECONDS", "180")),
        poll_interval_seconds=float(os.environ.get("WINDOW_BUFFER_POLL_INTERVAL_SECONDS", "5")),
        # The paced catch-up (nudge.py). Defaults chosen so one span of
        # microphone audio is bought back every span's worth of wall
        # clock -- about 1x realtime for one stream, at most, and only
        # while nothing is arriving on its own.
        nudge_silence_seconds=float(os.environ.get("RAW_NUDGE_SILENCE_SECONDS", "90")),
        nudge_min_interval_seconds=float(os.environ.get("RAW_NUDGE_MIN_INTERVAL_SECONDS", "180")),
        nudge_span_seconds=float(os.environ.get("RAW_NUDGE_SPAN_SECONDS", "180")),
        nudge_lag_seconds=float(os.environ.get("RAW_NUDGE_LAG_SECONDS", "15")),
    )
