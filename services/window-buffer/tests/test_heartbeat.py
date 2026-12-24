"""The daemons' heartbeat (2026-09-28): the app shows "memory writing" only
while a cycle really did its job, so `last_ok_at` moves on a good cycle
only, and a failed one keeps the last good time with the error beside it."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from window_buffer import daemon
from window_buffer.heartbeat import beat, heartbeat_path

T0 = datetime(2026, 9, 28, 17, 1, 0, tzinfo=timezone.utc)


def read(tmp_path, name="window-buffer"):
    return json.loads(heartbeat_path(tmp_path, name).read_text())


def test_a_good_cycle_moves_last_ok_and_a_failed_one_keeps_it(tmp_path) -> None:
    beat(tmp_path, "window-buffer", ok=True, now=T0)
    assert read(tmp_path) == {"last_ok_at": T0.isoformat(), "last_ok_ms": int(T0.timestamp() * 1000), "last_attempt_at": T0.isoformat(), "last_error": None, "backlog": None}
    later = T0 + timedelta(seconds=4)
    beat(tmp_path, "window-buffer", ok=False, error="screenpipe: ConnectError", now=later)
    got = read(tmp_path)
    assert got["last_ok_at"] == T0.isoformat() and got["last_ok_ms"] == int(T0.timestamp() * 1000)
    assert got["last_attempt_at"] == later.isoformat()
    assert got["last_error"] == "screenpipe: ConnectError"


def test_a_first_cycle_that_fails_has_no_good_time(tmp_path) -> None:
    beat(tmp_path, "ingest-forwarder", ok=False, error="memory-api did not take every event", backlog=3, now=T0)
    got = read(tmp_path, "ingest-forwarder")
    assert got["last_ok_at"] is None and got["backlog"] == 3


def test_an_unwritable_heartbeat_never_fails_the_cycle(tmp_path) -> None:
    blocker = tmp_path / "heartbeat"
    blocker.write_text("a file where the directory should be")
    beat(tmp_path, "window-buffer", ok=True, now=T0)  # no raise


def test_the_poll_loop_beats_on_failure_and_on_success(tmp_path, monkeypatch) -> None:
    class Stop(Exception):
        pass

    calls = {"n": 0}

    def flaky(base_url, cursor, client=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("Connection refused")
        return [], cursor

    seen: list[dict] = []

    def fake_sleep(seconds):
        seen.append(read(tmp_path))
        if len(seen) == 2:
            raise Stop

    monkeypatch.setattr(daemon, "run_once", flaky)
    monkeypatch.setattr(daemon.time, "sleep", fake_sleep)
    with pytest.raises(Stop):
        daemon.run_forever("http://127.0.0.1:1", tmp_path, poll_interval_seconds=2)
    assert seen[0]["last_ok_at"] is None and seen[0]["last_error"] == "screenpipe: ConnectError"
    assert seen[1]["last_ok_at"] is not None and seen[1]["last_error"] is None
