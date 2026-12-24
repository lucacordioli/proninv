from __future__ import annotations

import time
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from memory.config import MemoryConfig
from memory.distill import StubClaimExtractor
from memory.episode_store import InMemoryEpisodeStore
from memory.store import InMemoryStore
from memory_api.app import create_app as _create_app


def create_app(**kwargs):
    """Every app in this suite uses the stub extractor.

    memory-api's own default is the real LLMClaimExtractor -- the live
    path makes one call per closed episode. Tests must not, so the stub
    is injected here once rather than in fourteen call sites, and
    conftest.py makes a real call impossible regardless.
    """
    kwargs.setdefault("claim_extractor", StubClaimExtractor())
    return _create_app(**kwargs)

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _speech_ingest_body(offset_seconds: float, transcript: str) -> dict:
    ts = (T0 + timedelta(seconds=offset_seconds)).isoformat()
    return {
        "event_id": str(uuid4()),
        "turn": {
            "modality": "speech",
            "device_name": "MacBook Pro",
            "start_time": ts,
            "end_time": ts,
            "speaker_id": 7,
            "speaker_label": "SPEAKER_00",
            "transcript": transcript,
        },
    }


def test_health_check() -> None:
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), episode_store=InMemoryEpisodeStore()))
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ingest_accepts_a_turn_and_logs_it_durably(tmp_path) -> None:
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))

    response = client.post("/ingest", json=_speech_ingest_body(0, "short message"))

    assert response.status_code == 200
    log_lines = (tmp_path / "ingest_log.jsonl").read_text().splitlines()
    assert len(log_lines) == 1
    assert json.loads(log_lines[0])["turn"]["transcript"] == "short message"


def test_situation_accepts_and_logs_without_writing_any_claim(tmp_path) -> None:
    store = InMemoryStore()
    client = TestClient(create_app(state_dir=tmp_path, store=store, episode_store=InMemoryEpisodeStore()))

    response = client.post(
        "/situation",
        json={"event_id": str(uuid4()), "as_of": T0.isoformat(), "app_name": "Terminal"},
    )

    assert response.status_code == 200
    log_lines = (tmp_path / "situation_log.jsonl").read_text().splitlines()
    assert len(log_lines) == 1
    assert store.search("") == []  # never touches the claim store


def test_ingest_two_turns_with_a_topic_shift_closes_the_first_episode_and_makes_it_searchable(
    tmp_path,
) -> None:
    store = InMemoryStore()
    client = TestClient(create_app(state_dir=tmp_path, store=store, episode_store=InMemoryEpisodeStore()))

    client.post(
        "/ingest",
        json=_speech_ingest_body(
            0, "we need to finalize the deploy pipeline configuration before the release window opens"
        ),
    )
    client.post(
        "/ingest",
        json=_speech_ingest_body(3, "anyway have you decided where the team should go for lunch this afternoon"),
    )
    # the closed episode waits in the queue for the writer's window
    assert client.get("/search", params={"q": "deploy"}).json()["results"] == []
    assert client.app.state.drain(force=True) == 1

    response = client.get("/search", params={"q": "deploy"})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert "deploy" in results[0]["text"]


def test_duplicate_ingest_with_same_event_id_is_a_no_op(tmp_path) -> None:
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    body = _speech_ingest_body(0, "short message")

    first = client.post("/ingest", json=body)
    second = client.post("/ingest", json=body)  # same event_id, simulated retry

    assert first.json() == {"status": "ok"}
    assert second.json() == {"status": "duplicate"}
    assert len((tmp_path / "ingest_log.jsonl").read_text().splitlines()) == 1


def test_duplicate_situation_with_same_event_id_is_a_no_op(tmp_path) -> None:
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    body = {"event_id": str(uuid4()), "as_of": T0.isoformat(), "app_name": "Terminal"}

    first = client.post("/situation", json=body)
    second = client.post("/situation", json=body)

    assert first.json() == {"status": "ok"}
    assert second.json() == {"status": "duplicate"}
    assert len((tmp_path / "situation_log.jsonl").read_text().splitlines()) == 1


def test_restart_rebuilds_dedup_set_and_still_rejects_the_duplicate(tmp_path) -> None:
    body = _speech_ingest_body(0, "short message")

    first_process = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    first_process.post("/ingest", json=body)

    # A fresh create_app() call against the same state_dir simulates a
    # restart — the dedup set must be rebuilt from the existing log, not
    # reset to empty.
    second_process = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    response = second_process.post("/ingest", json=body)

    assert response.json() == {"status": "duplicate"}
    assert len((tmp_path / "ingest_log.jsonl").read_text().splitlines()) == 1


# --- GET /situation/latest ------------------------------------------------
# Situation updates ran the full length of the capture chain and dead-ended
# here until the recall path needed them (architecture.md section 8: "Read
# the situation from the situation updates").


def _situation_payload(transcript: str = "so are we shipping friday") -> dict:
    from uuid import uuid4

    return {
        "kind": "situation_update",
        "event_id": str(uuid4()),
        "as_of": "2026-09-01T10:00:00+00:00",
        "app_name": "Zoom",
        "window_name": "Weekly sync",
        "active_speaker_ids": [1, 2],
        "recent_transcript": transcript,
    }


def test_latest_situation_is_null_before_anything_arrives(tmp_path) -> None:
    """Capture may not be running. Null is a normal answer, and the recall
    path treats it as "no moment" rather than as a failure.
    """
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))

    assert client.get("/situation/latest").json() is None


def test_posting_a_situation_makes_it_the_latest(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))

    client.post("/situation", json=_situation_payload("we said friday"))

    body = client.get("/situation/latest").json()
    assert body["recent_transcript"] == "we said friday"
    assert body["app_name"] == "Zoom"


def test_the_latest_situation_is_the_most_recent_one(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))

    client.post("/situation", json=_situation_payload("first"))
    client.post("/situation", json=_situation_payload("second"))

    assert client.get("/situation/latest").json()["recent_transcript"] == "second"


def test_the_latest_situation_survives_a_restart(tmp_path) -> None:
    """Rebuilt from the durable log at startup, same as the dedup set --
    a restart must not make the current situation vanish.
    """
    first = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    first.post("/situation", json=_situation_payload("before the restart"))

    restarted = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))

    assert restarted.get("/situation/latest").json()["recent_transcript"] == "before the restart"


def test_a_duplicate_situation_does_not_disturb_the_latest(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    payload = _situation_payload("only once")

    client.post("/situation", json=payload)
    client.post("/situation", json=_situation_payload("newer"))
    assert client.post("/situation", json=payload).json() == {"status": "duplicate"}

    assert client.get("/situation/latest").json()["recent_transcript"] == "newer"


# --- /search contract: scores, k, floor; /answer ------------------------------

class _ScoredStore(InMemoryStore):
    """A store whose scores are not all 1.0, to see the floor and k act."""

    def search_scored(self, query, filters=None):
        scored = [(c, 1.0 - 0.3 * i) for i, c in enumerate(self._claims) if query.lower() in c.text.lower()]
        return scored


def _claim(text):
    from datetime import datetime, timezone
    from uuid import uuid4
    from memory.models import Claim
    return Claim(episode_id=uuid4(), text=text, timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))


def test_search_returns_scores_and_honours_k_and_floor(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MEMORY_API_SIMILARITY_FLOOR", raising=False)
    store = _ScoredStore()
    for text in ("deploy one", "deploy two", "deploy three", "lunch"):
        store.write(_claim(text))
    client = TestClient(create_app(state_dir=tmp_path, store=store, episode_store=InMemoryEpisodeStore()))

    everything = client.get("/search", params={"q": "deploy"}).json()["results"]
    assert [r["score"] for r in everything] == [1.0, 0.7, 0.4]

    assert len(client.get("/search", params={"q": "deploy", "k": 2}).json()["results"]) == 2
    floored = client.get("/search", params={"q": "deploy", "floor": 0.5}).json()["results"]
    assert [r["text"] for r in floored] == ["deploy one", "deploy two"]

    monkeypatch.setenv("MEMORY_API_SIMILARITY_FLOOR", "0.9")
    assert len(client.get("/search", params={"q": "deploy"}).json()["results"]) == 1
    assert client.get("/search", params={"q": "deploy", "floor": 0.1}).json()["results"] == everything


# --- GET /turns: what follows the press (09-10) ----------------------------


def test_turns_since_returns_the_speech_after_a_moment_oldest_first(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    client.post("/ingest", json=_speech_ingest_body(0, "before the press"))
    client.post("/ingest", json=_speech_ingest_body(12, "third, delivered early"))
    client.post("/ingest", json=_speech_ingest_body(6, "second"))

    body = client.get("/turns", params={"since": (T0 + timedelta(seconds=3)).isoformat()}).json()

    assert [t["text"] for t in body["turns"]] == ["second", "third, delivered early"]
    assert body["turns"][0]["speaker_label"] == "SPEAKER_00"
    assert body["turns"][0]["start_time"].startswith("2026-08-22T10:00:06")


def test_turns_since_is_empty_while_nobody_has_spoken(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    assert client.get("/turns", params={"since": T0.isoformat()}).json()["turns"] == []


def test_turns_needs_a_since(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    assert client.get("/turns").status_code == 422


def test_turns_leave_screen_text_out(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    ts = (T0 + timedelta(seconds=5)).isoformat()
    client.post("/ingest", json={"event_id": str(uuid4()), "turn": {
        "modality": "screen", "device_name": "MacBook Pro", "start_time": ts, "end_time": ts,
        "text": "slide 4", "app_name": "Keynote", "window_name": "deck"}})
    client.post("/ingest", json=_speech_ingest_body(6, "as the slide says"))

    assert [t["text"] for t in client.get("/turns", params={"since": T0.isoformat()}).json()["turns"]] == ["as the slide says"]


def test_a_restart_still_knows_the_recent_turns(tmp_path) -> None:
    first_process = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))
    first_process.post("/ingest", json=_speech_ingest_body(4, "said before the restart"))

    second_process = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore()))

    body = second_process.get("/turns", params={"since": T0.isoformat()}).json()
    assert [t["text"] for t in body["turns"]] == ["said before the restart"]


def test_the_ring_is_bounded(tmp_path) -> None:
    client = TestClient(create_app(state_dir=tmp_path, store=InMemoryStore(), recent_turns_max=2))
    for i in range(3):
        client.post("/ingest", json=_speech_ingest_body(i + 1, f"turn {i}"))

    assert [t["text"] for t in client.get("/turns", params={"since": T0.isoformat()}).json()["turns"]] == ["turn 1", "turn 2"]


def test_the_writing_switch_gates_the_writer_not_the_remembering(tmp_path, monkeypatch) -> None:
    """2026-09-23: with writing off the segmenter was skipped, so nothing
    ever reached the queue and the "Write now" button could only ever
    write nothing. Segmenting is local and free; the switch is about
    whether the writer SPENDS, so the day is still segmented and queued
    and the user writes it when they ask."""
    monkeypatch.setenv("MEMORY_API_WRITING", "off")
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    assert client.get("/writing").json() == {"writing": "off"}

    response = client.post("/ingest", json=_speech_ingest_body(0, "kept for the press"))

    assert response.json() == {"status": "ok"}
    assert "kept for the press" in (tmp_path / "ingest_log.jsonl").read_text()
    # Segmented even with the switch off -- this is what gives Write now
    # something to write.
    assert client.app.state.live_segmenter.pending_row_count == 1

    assert client.post("/writing", json={"writing": "on"}).json() == {"writing": "on"}
    client.post("/ingest", json=_speech_ingest_body(1, "now written"))
    assert client.app.state.live_segmenter.pending_row_count == 2
    assert client.post("/writing", json={"writing": "maybe"}).status_code == 422


def test_activity_reports_capture_receipt_and_writes_per_kind(tmp_path) -> None:
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    empty = client.get("/activity").json()
    assert empty["all"]["captured"] is None and empty["all"]["pending"]["count"] == 0

    client.post("/ingest", json=_speech_ingest_body(0, "said into the mic"))
    a = client.get("/activity").json()
    speech = a["kinds"]["speech"]
    assert speech["captured"] is not None and speech["received"] is not None
    assert speech["written"] is None
    assert a["all"]["pending"]["count"] == 1 and a["all"]["pending"]["oldest"] is not None

    client.app.state.live_segmenter.force_flush_all()
    a = client.get("/activity").json()
    assert a["all"]["episodes_written"] == 0 and a["writer"]["queued"] == 1   # queued, not written
    assert client.post("/drain", json={"force": True}).json() == {"written": 1, "queued": 0}
    a = client.get("/activity").json()
    speech = a["kinds"]["speech"]
    assert speech["written"] is not None and speech["written_upto"] == speech["captured"]
    assert a["all"]["pending"]["count"] == 0 and a["all"]["episodes_written"] == 1
    assert (tmp_path / "activity.json").exists()

    # a restart keeps the times
    again = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    assert again.get("/activity").json()["all"]["written"] == a["all"]["written"]


def test_a_pause_queues_closed_episodes_and_the_resume_waits_for_the_window(tmp_path) -> None:
    """A press pauses the writer; nothing is dropped, only deferred. The
    resume no longer writes on the spot (2026-09-22): the policy decides,
    and `POST /drain {"force": true}` is how to write now."""
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    assert client.post("/pause", json={"paused": True}).json() == {"paused": True, "queued": 0}
    client.post("/ingest", json=_speech_ingest_body(0, "said during the press"))
    client.app.state.live_segmenter.force_flush_all()
    assert client.get("/pause").json() == {"paused": True, "queued": 1}
    assert client.get("/activity").json()["all"]["episodes_written"] == 0
    assert client.get("/activity").json()["writer"]["state"] == "paused"
    # a press blocks even a forced write: the GPU is the answer's
    assert client.post("/drain", json={"force": True}).json() == {"written": 0, "queued": 1}

    assert client.post("/pause", json={"paused": False}).json() == {"paused": False, "queued": 1}
    assert client.get("/activity").json()["all"]["episodes_written"] == 0
    assert client.get("/activity").json()["writer"]["state"] == "waiting"

    assert client.post("/drain", json={"force": True}).json() == {"written": 1, "queued": 0}
    assert client.get("/activity").json()["all"]["episodes_written"] == 1
    assert client.get("/pause").json() == {"paused": False, "queued": 0}
    assert client.post("/pause", json={"paused": "yes"}).status_code == 422


# --- the writer: queue + policy (2026-09-22) --------------------------------


class _Clock:
    def __init__(self, at=T0):
        self.at = at

    def __call__(self):
        return self.at


def _writer_app(tmp_path, clock, **kwargs):
    kwargs.setdefault("writer_tz", timezone.utc)
    return TestClient(create_app(
        config=MemoryConfig(store="in_memory"), state_dir=tmp_path,
        episode_store=InMemoryEpisodeStore(), clock=clock, **kwargs,
    ))


def _queue_one(client, offset=0, text="one slide") -> None:
    client.post("/ingest", json=_speech_ingest_body(offset, text))
    client.app.state.live_segmenter.force_flush_all()


def _written(client) -> int:
    return client.get("/activity").json()["all"]["episodes_written"]


def _wait_written(client, n: int) -> int:
    for _ in range(100):
        if _written(client) >= n:
            break
        time.sleep(0.02)
    return _written(client)


def test_live_mode_writes_once_the_user_has_been_quiet(tmp_path) -> None:
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="live", idle_seconds=120)
    _queue_one(client)

    assert client.app.state.drain() == 0                    # just captured: not idle
    clock.at = T0 + timedelta(seconds=119)
    assert client.app.state.drain() == 0
    clock.at = T0 + timedelta(seconds=120)
    assert client.app.state.drain() == 1
    assert _written(client) == 1 and client.get("/writer").json()["queued"] == 0


def test_a_press_delays_the_live_write(tmp_path) -> None:
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="live", idle_seconds=120)
    _queue_one(client)
    clock.at = T0 + timedelta(seconds=100)
    client.post("/pause", json={"paused": True})
    clock.at = T0 + timedelta(seconds=110)
    client.post("/pause", json={"paused": False})

    clock.at = T0 + timedelta(seconds=200)                  # 120 s after the capture, 90 s after the press
    assert client.app.state.drain() == 0
    clock.at = T0 + timedelta(seconds=230)
    assert client.app.state.drain() == 1


def test_nightly_mode_writes_at_the_wall_clock_or_when_forced(tmp_path) -> None:
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly", nightly_at="03:00")
    _queue_one(client)

    assert client.app.state.drain() == 0
    clock.at = T0 + timedelta(hours=12)                      # 22:00, still today
    assert client.app.state.drain() == 0
    assert client.get("/writer").json()["next_write_at"] == "2026-08-23T03:00:00+00:00"
    clock.at = datetime(2026, 8, 23, 2, 59, tzinfo=timezone.utc)
    assert client.app.state.drain() == 0
    clock.at = datetime(2026, 8, 23, 3, 0, tzinfo=timezone.utc)
    assert client.app.state.drain() == 1
    assert _written(client) == 1

    _queue_one(client, offset=60, text="the morning after")
    assert client.app.state.drain() == 0                     # next window: tomorrow 03:00
    assert client.post("/drain", json={"force": True}).json() == {"written": 1, "queued": 0}
    assert client.post("/drain").json() == {"written": 0, "queued": 0}


def test_the_queue_survives_a_restart(tmp_path) -> None:
    clock = _Clock()
    first = _writer_app(tmp_path, clock, writer_mode="nightly")
    _queue_one(first, text="before the restart")
    assert first.get("/pause").json()["queued"] == 1
    assert len(list((tmp_path / "queue").glob("*.json"))) == 1

    second = _writer_app(tmp_path, clock, writer_mode="nightly")

    assert second.get("/pause").json()["queued"] == 1
    assert second.post("/drain", json={"force": True}).json() == {"written": 1, "queued": 0}
    assert list((tmp_path / "queue").glob("*.json")) == []


def test_activity_shows_the_writer(tmp_path) -> None:
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly", nightly_at="03:00")
    writer = client.get("/activity").json()["writer"]
    assert writer == {
        "mode": "nightly", "state": "idle", "idle_seconds": None, "queued": 0, "queued_ids": [],
        "next_write_at": "2026-08-23T03:00:00+00:00", "next_special_at": None,
        # only `idle` mode reads the machine; every other mode reports None
        "machine_idle_seconds": None,
    }

    _queue_one(client)
    clock.at = T0 + timedelta(seconds=30)
    writer = client.get("/activity").json()["writer"]
    assert writer["state"] == "waiting" and writer["queued"] == 1 and writer["idle_seconds"] == 30.0
    assert writer["queued_ids"] == client.app.state.write_queue.ids()
    body = client.get("/activity").json()
    assert body["paused"] is False and body["queued_episodes"] == 1

    assert client.get("/writer").json() == {
        "mode": "nightly", "state": "waiting", "idle_seconds": 30.0, "idle_after_seconds": 120.0,
        "queued": 1, "next_write_at": "2026-08-23T03:00:00+00:00",
        "machine_idle_seconds": None,
    }


def test_switching_the_writer_to_live_drains_when_due(tmp_path) -> None:
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly", idle_seconds=120)
    _queue_one(client)
    clock.at = T0 + timedelta(seconds=300)

    assert client.post("/writer", json={"mode": "weekly"}).status_code == 422
    out = client.post("/writer", json={"mode": "live"}).json()

    assert out["mode"] == "live" and out["next_write_at"] is None
    assert _wait_written(client, 1) == 1
    assert client.get("/writer").json()["queued"] == 0


def test_switching_writing_off_queues_the_open_slide_but_writes_nothing(tmp_path) -> None:
    """2026-09-23: turning the switch off used to write everything at
    once. "Off" means spend nothing on writing, so writing the lot the
    moment the user says stop is the opposite of what they asked. The
    open slide is still closed, so it is queued rather than lost, and
    Write now is how it reaches the wiki."""
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly")
    client.post("/ingest", json=_speech_ingest_body(0, "the last slide"))
    assert client.app.state.live_segmenter.pending_row_count == 1

    assert client.post("/writing", json={"writing": "off"}).json() == {"writing": "off"}

    assert client.app.state.live_segmenter.pending_row_count == 0, "the open slide was closed"
    assert client.get("/writer").json()["queued"] == 1, "and queued, not written"
    assert _written(client) == 0

    # Write now writes it, switch off and all.
    assert client.post("/drain", json={"force": True}).json()["written"] == 1
    assert client.get("/writer").json()["queued"] == 0


def test_the_writer_mode_comes_from_the_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_API_WRITER_MODE", "hourly")
    monkeypatch.setenv("MEMORY_API_IDLE_SECONDS", "30")
    monkeypatch.setenv("MEMORY_API_QUEUE_MAX", "7")
    monkeypatch.setenv("MEMORY_API_NIGHTLY_AT", "04:30")
    client = _writer_app(tmp_path, _Clock())

    writer = client.get("/writer").json()
    assert writer["mode"] == "hourly" and writer["idle_after_seconds"] == 30.0
    assert client.app.state.write_queue.max_size == 7
    assert client.app.state.writer_policy.nightly_at == (4, 30)

    monkeypatch.setenv("MEMORY_API_WRITER_MODE", "sometimes")
    assert _writer_app(tmp_path / "b", _Clock()).get("/writer").json()["mode"] == "nightly"


# --- `idle` mode end to end (2026-09-23) --------------------------------------


def test_idle_mode_writes_a_batch_and_leaves_the_rest_queued(tmp_path) -> None:
    """The batch is the whole point: an unbounded drain would hold the GPU
    for the rest of the queue, and `due()` is only re-checked between
    episodes -- so a user coming back would wait for all of it."""
    clock = _Clock()
    untouched = [6000.0]
    client = _writer_app(
        tmp_path, clock, writer_mode="idle", idle_seconds=120,
        idle_batch=3, idle_cooldown_seconds=120, system_idle=lambda: untouched[0],
    )
    for i in range(7):
        _queue_one(client, offset=i, text=f"slide {i}")
    clock.at = T0 + timedelta(seconds=120)

    assert client.app.state.drain() == 3, "one visit writes the batch and no more"
    assert client.get("/writer").json()["queued"] == 4

    # ...and does not come straight back for the rest
    assert client.app.state.drain() == 0
    clock.at = T0 + timedelta(seconds=240)
    assert client.app.state.drain() == 3
    assert client.get("/writer").json()["queued"] == 1


def test_write_now_ignores_the_batch_because_the_user_asked_for_all_of_it(tmp_path) -> None:
    clock = _Clock()
    client = _writer_app(
        tmp_path, clock, writer_mode="idle", idle_seconds=120,
        idle_batch=2, system_idle=lambda: 0.0,          # the Mac is in use
    )
    for i in range(5):
        _queue_one(client, offset=i, text=f"slide {i}")

    assert client.app.state.drain() == 0, "the Mac is in use: the scheduled writer stays away"
    assert client.app.state.drain(force=True) == 5, "Write now writes everything regardless"


def test_idle_mode_does_not_write_while_the_mac_is_in_use(tmp_path) -> None:
    clock = _Clock()
    untouched = [5.0]
    client = _writer_app(
        tmp_path, clock, writer_mode="idle", idle_seconds=120,
        system_idle=lambda: untouched[0],
    )
    _queue_one(client)
    clock.at = T0 + timedelta(seconds=300)

    assert client.app.state.drain() == 0
    untouched[0] = 300.0
    assert client.app.state.drain() == 1


def test_the_writer_reports_how_long_the_mac_has_been_untouched(tmp_path) -> None:
    """The only way the app can tell "waiting for you to step away" from
    "waiting for a clock"."""
    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="idle", system_idle=lambda: 42.4)
    assert client.get("/writer").json()["machine_idle_seconds"] == 42.4

    other = _writer_app(tmp_path, clock, writer_mode="nightly")
    assert other.get("/writer").json()["machine_idle_seconds"] is None


def test_one_failing_episode_does_not_end_the_whole_drain(tmp_path, monkeypatch) -> None:
    """Measured 2026-09-23: six write failures on the real machine, every
    one of them "(1/3)", none ever dropped -- each episode wrote fine on a
    later attempt. They were transient ollama 500s. Ending a sixty-episode
    run over one of those is what "Write now writes a few then stops" was."""
    import memory_api.app as appmod

    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly")
    for i in range(5):
        _queue_one(client, offset=i, text=f"slide {i}")

    doomed = client.app.state.write_queue.ids()[2]
    real = appmod.distill_episode
    tried: list[str] = []

    def flaky(episode, *a, **kw):
        tried.append(str(episode.id))
        if str(episode.id) == doomed:
            raise RuntimeError("HTTP Error 500: Internal Server Error")
        return real(episode, *a, **kw)

    monkeypatch.setattr(appmod, "distill_episode", flaky)

    assert client.app.state.drain(force=True) == 4, "the other four must still be written"
    assert doomed in tried
    assert client.app.state.write_queue.ids() == [doomed], "the failure stays queued for next time"
    assert tried.count(doomed) == 1, "tried once this pass, not spun on"


def test_a_pass_that_skips_everything_ends_instead_of_spinning(tmp_path, monkeypatch) -> None:
    import memory_api.app as appmod

    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly")
    for i in range(3):
        _queue_one(client, offset=i, text=f"slide {i}")

    def always_fails(episode, *a, **kw):
        raise RuntimeError("500")

    monkeypatch.setattr(appmod, "distill_episode", always_fails)

    assert client.app.state.drain(force=True) == 0
    assert len(client.app.state.write_queue.ids()) == 3


def test_an_episode_that_gives_up_is_quarantined_not_deleted(tmp_path, monkeypatch) -> None:
    """2026-09-23: a broken diagnostic made every model call raise, so 58
    episodes burned their three strikes and were ERASED in 18 minutes. A
    write the model cannot do is not a reason to destroy the capture."""
    import memory_api.app as appmod

    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly")
    _queue_one(client)
    queue = client.app.state.write_queue
    episode_id = queue.ids()[0]

    monkeypatch.setattr(appmod, "distill_episode", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("500")))

    for _ in range(3):   # MAX_WRITE_FAILURES, local to create_app
        client.app.state.drain(force=True)

    assert queue.ids() == [], "it leaves the queue"
    kept = list((queue.directory / "failed").glob("*.json"))
    assert [p.stem for p in kept] == [episode_id], "but the file survives"
    assert not (queue.directory / f"{episode_id}.json").exists()


def test_a_quarantined_episode_does_not_come_back_on_reload(tmp_path, monkeypatch) -> None:
    import memory_api.app as appmod

    clock = _Clock()
    client = _writer_app(tmp_path, clock, writer_mode="nightly")
    _queue_one(client)
    queue = client.app.state.write_queue
    monkeypatch.setattr(appmod, "distill_episode", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("500")))
    for _ in range(3):   # MAX_WRITE_FAILURES, local to create_app
        client.app.state.drain(force=True)

    assert queue.load() == 0, "load() globs the queue directory only, not failed/"


def test_the_three_strikes_count_survives_a_restart(tmp_path, monkeypatch) -> None:
    """Seen 2026-09-24: one episode logged "(1/3)" twice across restarts.
    The counter was a dict local to create_app; it is the queue's own
    `failures.json` now, so three strikes are three real attempts."""
    import memory_api.app as appmod

    monkeypatch.setattr(appmod, "distill_episode", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("500")))
    clock = _Clock()
    first = _writer_app(tmp_path, clock, writer_mode="nightly")
    _queue_one(first)
    episode_id = first.app.state.write_queue.ids()[0]
    first.app.state.drain(force=True)
    first.app.state.drain(force=True)
    assert first.app.state.write_queue.failures(episode_id) == 2

    second = _writer_app(tmp_path, clock, writer_mode="nightly")   # a restart on the same state dir
    queue = second.app.state.write_queue
    assert episode_id in queue.ids() and queue.failures(episode_id) == 2

    second.app.state.drain(force=True)
    assert episode_id not in queue.ids(), "the third strike, not the first over again"
    assert [p.stem for p in (queue.directory / "failed").glob("*.json")] == [episode_id]


def test_search_survives_a_failing_query_model_with_the_keyword_fallback(tmp_path, monkeypatch) -> None:
    """2026-09-27: with a local query model the wiki's index-first selection
    raised (the index was past the model's window) and `/search` answered
    HTTP 500 -- every press dead while the model was -- although the store
    has a keyword fallback for exactly this. The route must answer 200 with
    the keyword hits whatever the model does."""
    from memory.store.karpathy_llm_wiki import KarpathyLLMWikiStore
    from memory.wiki.fold import Folder
    from memory.wiki.page import WikiPage

    folder = Folder(model="ollama_chat/gemma3:4b")
    store = KarpathyLLMWikiStore(str(tmp_path / "wiki"), folder=folder)
    page = WikiPage.new("release notes")
    page.apply("Sarah owns the release notes, after the deploy.", [], None)
    (store.pages_dir / f"{page.slug}.md").write_text(page.to_markdown())

    def boom(self, prompt, user, schema, model=None, temperature=None):
        raise RuntimeError("prompt of ~28246 tokens exceeds ollama's effective window")

    monkeypatch.setattr(Folder, "_call", boom)
    client = TestClient(create_app(state_dir=tmp_path, store=store, episode_store=InMemoryEpisodeStore()))
    r = client.get("/search", params={"q": "who owns the release notes", "k": 5, "floor": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    hits = body.get("results") or body.get("hits") or body.get("claims") or body
    assert "release notes" in json.dumps(hits).lower(), body
    assert store.last_selected_by == "keywords"


# --- GET /episodes: a span of time, digested (2026-09-28) --------------------

def _episode(start: datetime, minutes: float, app: str, window: str, said: str = ""):
    from memory.models import Episode, Record, RecordContext
    recs = [Record(modality="screen", text="Hide sidebar\nBack\nForward", start_time=start, end_time=start + timedelta(minutes=minutes),
                   context=RecordContext(app_name=app, window_name=window))]
    if said:
        recs.append(Record(modality="speech", text=said, start_time=start, end_time=start + timedelta(seconds=20)))
    return Episode.from_records(recs)


def test_episodes_returns_the_span_digested_from_the_store_and_the_queue(tmp_path) -> None:
    day = datetime(2026, 9, 27, 9, 0, tzinfo=timezone.utc)
    store = InMemoryEpisodeStore()
    store.put(_episode(day, 30, "Code", "press_window.py — thesis", said="let's make the press wait for the words"))
    store.put(_episode(day + timedelta(hours=3), 20, "Brave Browser", "POLIMI — Affective computing"))
    store.put(_episode(day + timedelta(days=1), 10, "Mail", "Inbox"))           # the next day: outside
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=store))
    queued = _episode(day + timedelta(hours=8), 15, "Claude", "thesis session")
    client.app.state.write_queue.push(queued)                                    # not written yet

    body = client.get("/episodes", params={"since": day.isoformat(), "until": (day + timedelta(hours=23)).isoformat()}).json()

    assert body["count"] == 3
    got = body["episodes"]
    assert [e["apps"] for e in got] == [["Code"], ["Brave Browser"], ["Claude"]], "oldest first, the queue included"
    assert got[0]["windows"] == ["press_window.py — thesis"]
    assert got[0]["said"] == "let's make the press wait for the words"
    assert "Hide sidebar" not in json.dumps(got), "screen OCR is not the digest"


def test_episodes_needs_a_start(tmp_path) -> None:
    client = TestClient(create_app(config=MemoryConfig(store="in_memory"), state_dir=tmp_path, episode_store=InMemoryEpisodeStore()))
    assert client.get("/episodes").status_code == 422


def test_the_digest_keeps_the_persons_speech_apart_from_what_was_heard_and_drops_overlays() -> None:
    from memory.models import Episode, Record, RecordContext, RecordSource, SpeechDetail
    from memory_api.episode_digest import digest
    t = datetime(2026, 9, 27, 17, 0, tzinfo=timezone.utc)
    recs = [
        Record(modality="screen", text="x", start_time=t, end_time=t, context=RecordContext(app_name="Notification Center")),
        Record(modality="screen", text="x", start_time=t, end_time=t, context=RecordContext(app_name="Brave Browser", window_name="YouTube")),
        Record(modality="speech", text="let's fix the banner", start_time=t, end_time=t,
               source=RecordSource(device_type="input"), detail=SpeechDetail(is_input_device=True)),
        Record(modality="speech", text="breathe in, breathe out", start_time=t, end_time=t,
               source=RecordSource(device_type="output"), detail=SpeechDetail(is_input_device=False)),
    ]
    d = digest(Episode.from_records(recs))
    assert d["apps"] == ["Brave Browser"], "an overlay is not an app the person used"
    assert d["you_said"] == "let's fix the banner"
    assert d["heard"] == "breathe in, breathe out"
