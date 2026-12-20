from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from memory_api.dedup import load_seen_event_ids
from memory_api.outbox import append_ingest_log, append_situation_log
from memory_api.requests import IngestRequest, ScreenTurnRequest, SituationRequest

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def test_load_seen_event_ids_returns_empty_set_for_missing_files(tmp_path) -> None:
    assert load_seen_event_ids(tmp_path / "nope.jsonl") == set()


def test_load_seen_event_ids_collects_ids_from_multiple_logs(tmp_path) -> None:
    ingest_path = tmp_path / "ingest_log.jsonl"
    situation_path = tmp_path / "situation_log.jsonl"

    ingest_request = IngestRequest(
        event_id=uuid4(),
        turn=ScreenTurnRequest(
            device_name="MacBook Pro", start_time=T0, end_time=T0, text="hi", app_name="Terminal", window_name="zsh"
        ),
    )
    situation_request = SituationRequest(event_id=uuid4(), as_of=T0)
    append_ingest_log(ingest_request, ingest_path)
    append_situation_log(situation_request, situation_path)

    seen = load_seen_event_ids(ingest_path, situation_path)

    assert seen == {ingest_request.event_id, situation_request.event_id}
