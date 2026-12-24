from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from memory_api.outbox import append_ingest_log, append_situation_log
from memory_api.requests import IngestRequest, ScreenTurnRequest, SituationRequest

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_append_ingest_log_writes_one_json_line_per_call(tmp_path) -> None:
    path = tmp_path / "ingest_log.jsonl"
    request = IngestRequest(
        event_id=uuid4(),
        turn=ScreenTurnRequest(
            device_name="MacBook Pro", start_time=T0, end_time=T0, text="hi", app_name="Terminal", window_name="zsh"
        ),
    )

    append_ingest_log(request, path)
    append_ingest_log(request, path)

    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["turn"]["app_name"] == "Terminal"


def test_append_situation_log_writes_one_json_line_per_call(tmp_path) -> None:
    path = tmp_path / "situation_log.jsonl"
    request = SituationRequest(event_id=uuid4(), as_of=T0, app_name="Terminal")

    append_situation_log(request, path)

    lines = path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["app_name"] == "Terminal"
