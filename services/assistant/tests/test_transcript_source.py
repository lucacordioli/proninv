"""The Transcript box: replay and live, one interface."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import respx

from assistant.pipeline.transcript_source import LiveTranscriptSource, ReplayTranscriptSource

BASE = "http://memory-api:8000"


def test_replay_returns_the_text_it_was_given() -> None:
    situation = ReplayTranscriptSource("we said friday", app_name="Zoom").current()

    assert situation is not None
    assert situation.recent_transcript == "we said friday"
    assert situation.app_name == "Zoom"


@respx.mock
def test_live_reads_the_latest_situation_update() -> None:
    respx.get(f"{BASE}/situation/latest").mock(
        return_value=httpx.Response(
            200,
            json={
                "as_of": datetime.now(timezone.utc).isoformat(),
                "app_name": "Zoom",
                "window_name": "Weekly sync",
                "active_speaker_ids": [1],
                "recent_transcript": "so when are we shipping",
            },
        )
    )

    situation = LiveTranscriptSource(base_url=BASE).current()

    assert situation is not None
    assert situation.recent_transcript == "so when are we shipping"
    assert situation.active_speaker_ids == [1]


@respx.mock
def test_no_situation_yet_is_not_an_error() -> None:
    """Capture may simply not be running. That is "no moment", not a
    failure -- the trigger handles it. memory-api returns JSON null.
    """
    respx.get(f"{BASE}/situation/latest").mock(
        return_value=httpx.Response(200, content="null", headers={"content-type": "application/json"})
    )

    assert LiveTranscriptSource(base_url=BASE).current() is None


@respx.mock
def test_an_empty_body_is_not_an_error_either() -> None:
    """A proxy or gateway returning an empty 200 must not raise through
    the recall path.
    """
    respx.get(f"{BASE}/situation/latest").mock(return_value=httpx.Response(200, content=""))

    assert LiveTranscriptSource(base_url=BASE).current() is None


@respx.mock
def test_an_unreachable_memory_api_is_not_an_error() -> None:
    respx.get(f"{BASE}/situation/latest").mock(side_effect=httpx.ConnectError("refused"))

    assert LiveTranscriptSource(base_url=BASE).current() is None
