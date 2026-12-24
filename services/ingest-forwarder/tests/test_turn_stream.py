from __future__ import annotations

from datetime import datetime, timezone

import httpx
import respx

from forwarder.client import ForwarderClient
from forwarder.turn_stream import step
from turn_assembler.models import ScreenTurn
from window_buffer.events import IngestEvent, SituationUpdate

BASE_URL = "http://memory-server.test"
T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _ingest_line() -> str:
    turn = ScreenTurn(
        device_name="MacBook Pro",
        start_time=T0,
        end_time=T0,
        text="hello",
        app_name="Terminal",
        window_name="zsh",
        text_source="accessibility",
    )
    return IngestEvent(turn=turn).model_dump_json()


def _situation_line() -> str:
    return SituationUpdate(as_of=T0, app_name="Terminal", window_name="zsh").model_dump_json()


@respx.mock
def test_step_forwards_all_lines_on_success() -> None:
    respx.post(f"{BASE_URL}/ingest").mock(return_value=httpx.Response(200))
    respx.post(f"{BASE_URL}/situation").mock(return_value=httpx.Response(200))

    ingest_lines = [_ingest_line(), _ingest_line()]
    situation_lines = [_situation_line()]

    with ForwarderClient(BASE_URL) as client:
        ingest_advanced, situation_advanced = step(ingest_lines, situation_lines, client)

    assert ingest_advanced == 2
    assert situation_advanced == 1
    assert respx.calls.call_count == 3


@respx.mock
def test_step_stops_at_first_failure_and_reports_partial_advance() -> None:
    respx.post(f"{BASE_URL}/ingest").mock(
        side_effect=[httpx.Response(200), httpx.Response(500), httpx.Response(200)]
    )
    respx.post(f"{BASE_URL}/situation").mock(return_value=httpx.Response(200))

    ingest_lines = [_ingest_line(), _ingest_line(), _ingest_line()]
    situation_lines = [_situation_line()]

    with ForwarderClient(BASE_URL) as client:
        ingest_advanced, situation_advanced = step(ingest_lines, situation_lines, client)

    # Only the first line acked before the 500 — cursor must not skip past
    # the failed one, so a retry next call resends it.
    assert ingest_advanced == 1
    assert situation_advanced == 1


@respx.mock
def test_step_a_dropped_connection_is_retried_untouched_by_dedup() -> None:
    """The forwarder itself never dedups — it resends whatever the cursor
    says is unacknowledged. Idempotency (not writing the same chunk twice)
    is the server's responsibility, keyed on event_id; this test documents
    that the client-side contract is "always resend", not "skip if seen".
    """
    route = respx.post(f"{BASE_URL}/ingest").mock(return_value=httpx.Response(200))
    line = _ingest_line()

    with ForwarderClient(BASE_URL) as client:
        step([line], [], client)
        step([line], [], client)  # simulates a retry of the same unacknowledged line

    assert route.call_count == 2
    first_body = route.calls[0].request.content
    second_body = route.calls[1].request.content
    assert first_body == second_body  # same event_id both times


@respx.mock
def test_the_drain_loop_beats_ok_only_when_nothing_is_owed(tmp_path, monkeypatch) -> None:
    """2026-09-28: memory writing is shown only while it happens. A push
    memory-api refuses leaves a backlog and no new last_ok_at."""
    import json

    import pytest

    from forwarder import turn_stream
    from window_buffer.heartbeat import heartbeat_path

    (tmp_path / "ingest_events.jsonl").write_text(_ingest_line() + "\n")
    route = respx.post(f"{BASE_URL}/ingest").mock(side_effect=[httpx.Response(503), httpx.Response(200, json={"accepted": True})])

    class Stop(Exception):
        pass

    seen: list[dict] = []

    def fake_sleep(seconds):
        seen.append(json.loads(heartbeat_path(tmp_path, "ingest-forwarder").read_text()))
        if len(seen) == 2:
            raise Stop

    monkeypatch.setattr(turn_stream.time, "sleep", fake_sleep)
    with pytest.raises(Stop):
        turn_stream.run_forever(tmp_path, BASE_URL, poll_interval_seconds=2)
    assert route.call_count == 2
    assert seen[0]["last_ok_at"] is None and seen[0]["backlog"] == 1
    assert seen[1]["last_ok_at"] is not None and seen[1]["backlog"] == 0
