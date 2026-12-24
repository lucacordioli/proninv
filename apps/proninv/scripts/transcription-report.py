"""Render one line of screenpipe transcription health (see the .sh wrapper)."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys


def process_stats() -> tuple[str, str]:
    try:
        pids = subprocess.run(
            ["pgrep", "-f", "MacOS/screenpipe"], capture_output=True, text=True
        ).stdout.split()
        if not pids:
            return "?", "?"
        out = subprocess.run(
            ["ps", "-o", "%cpu=,rss=", "-p", pids[0]], capture_output=True, text=True
        ).stdout.split()
        return out[0], "{:.0f}MB".format(int(out[1]) / 1024)
    except Exception:
        return "?", "?"


def main() -> int:
    try:
        health = json.load(sys.stdin)
    except Exception:
        print("screenpipe is not answering")
        return 1
    audio = health.get("audio_pipeline") or {}
    oldest = audio.get("oldest_pending_transcription_at")
    age = ""
    if oldest:
        seen = datetime.datetime.fromisoformat(oldest)
        hours = (datetime.datetime.now(seen.tzinfo) - seen).total_seconds() / 3600
        age = " ({:.1f} h)".format(hours)
    cpu, rss = process_stats()
    print(
        json.dumps(
            {
                "at": datetime.datetime.now().strftime("%H:%M:%S"),
                "mode": audio.get("transcription_mode"),
                "status": health.get("status"),
                "pending": audio.get("pending_transcription_segments"),
                "oldest": (oldest or "-") + age,
                "received": audio.get("chunks_received"),
                "completed": audio.get("transcriptions_completed"),
                "cpu": cpu,
                "rss": rss,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
