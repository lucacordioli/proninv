"""A poll that cannot reach screenpipe is a wait, not a death (2026-09-25).

Twenty tracebacks in a day, every one `Connection refused` or a 403 from a
fake screenpipe on the port; each one ended the process and the supervisor
restarted it. Now: one WARNING, a doubling wait, one INFO on recovery.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from window_buffer import daemon
from window_buffer.daemon import Backoff


def test_backoff_doubles_to_the_cap_logs_once_and_announces_recovery(caplog) -> None:
    b = Backoff(5, cap_seconds=60)
    with caplog.at_level(logging.DEBUG, logger="window_buffer.daemon"):
        waits = [b.failed(httpx.ConnectError("Connection refused")) for _ in range(6)]
        b.succeeded()
    assert waits == [5, 10, 20, 40, 60, 60]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "unreachable" in warnings[0].message, "the first failure, once"
    assert any("reachable again after 6" in r.message for r in caplog.records)
    assert b.failures == 0


def test_a_clean_poll_logs_nothing(caplog) -> None:
    b = Backoff(5)
    with caplog.at_level(logging.DEBUG, logger="window_buffer.daemon"):
        b.succeeded()
    assert not caplog.records


def test_run_forever_backs_off_instead_of_dying_when_screenpipe_is_down(tmp_path, monkeypatch, caplog) -> None:
    class Stop(Exception):
        pass

    sleeps: list[float] = []

    def broken(base_url, cursor, client=None):
        raise httpx.ConnectError("Connection refused")

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise Stop

    monkeypatch.setattr(daemon, "run_once", broken)
    monkeypatch.setattr(daemon.time, "sleep", fake_sleep)
    with caplog.at_level(logging.WARNING, logger="window_buffer.daemon"), pytest.raises(Stop):
        daemon.run_forever("http://127.0.0.1:1", tmp_path, poll_interval_seconds=2)

    assert sleeps == [2, 4, 8], "still polling, further apart"
    assert sum(1 for r in caplog.records if r.levelno == logging.WARNING) == 1


def test_a_forbidden_search_is_the_same_wait_not_a_traceback(tmp_path, monkeypatch) -> None:
    """The 403s came from a fake screenpipe run on the app's port for a test."""
    class Stop(Exception):
        pass

    def forbidden(base_url, cursor, client=None):
        req = httpx.Request("GET", "http://127.0.0.1:3030/search")
        raise httpx.HTTPStatusError("403", request=req, response=httpx.Response(403, request=req))

    monkeypatch.setattr(daemon, "run_once", forbidden)
    monkeypatch.setattr(daemon.time, "sleep", lambda s: (_ for _ in ()).throw(Stop))
    with pytest.raises(Stop):
        daemon.run_forever("http://127.0.0.1:1", tmp_path, poll_interval_seconds=1)
