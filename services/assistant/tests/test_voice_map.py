"""The study's remote participant (pipeline/voice_map.py, 2026-10-14): the
participant is on Zoom, so their voice is system audio; the laptop microphone
is the experimenter. And the proactive block's cards are made during the call
but shown only after it."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import respx
from fastapi.testclient import TestClient

from assistant.action.execution import DryRunExecutor
from assistant.app import create_app
from assistant.models import Intent, Situation
from assistant.pipeline.pause_gate import PauseGate
from assistant.pipeline.retranscribe_nudge import RetranscribeNudge
from assistant.pipeline.study_log import StudyLog
from assistant.pipeline.voice_map import VoiceMap, in_held_span, role
from conftest import FakeLLM, FakeMemory, registry
from test_press_routing import RoutingWindow

T = datetime(2026, 10, 14, 10, 0, tzinfo=timezone.utc)
CALL = [(T, T + timedelta(minutes=6))]


def at(minutes: float) -> datetime:
    return T + timedelta(minutes=minutes)


def test_the_microphone_is_dropped_the_call_is_heard_and_after_it_the_participant_speaks() -> None:
    assert role("input", at(1), CALL) is None, "the experimenter's microphone"
    assert role("output", at(3), CALL) == "output", "during the call: the call"
    assert role("output", at(7), CALL) == "input", "after the call: the participant on Zoom"
    assert role("output", at(-1), CALL) == "input", "before the call: the participant too"
    assert role("output", at(3), [(T, None)]) == "output", "a hold still running counts as the call"
    assert role("", at(3), CALL) == "", "unknown device: left as it was"
    assert in_held_span(T, CALL) and in_held_span(at(6), CALL) and not in_held_span(at(6.1), CALL)


def test_turns_and_claims_are_mapped_where_speech_enters() -> None:
    vm = VoiceMap(lambda: CALL)
    turns = [{"start_time": at(1).isoformat(), "device_type": "input", "text": "experimenter"},
             {"start_time": at(2).isoformat(), "device_type": "output", "text": "Giulia in the call", "speaker_label": "Giulia"},
             {"start_time": at(8).isoformat(), "device_type": "output", "text": "how many beta users", "speaker_label": "speaker 2"}]
    out = vm.turns(turns)
    assert [t["text"] for t in out] == ["Giulia in the call", "how many beta users"]
    assert out[0]["device_type"] == "output" and out[0]["speaker_label"] == "Giulia"
    assert out[1]["device_type"] == "input" and out[1]["speaker_label"] is None, "rendered as you:"
    claims = [{"kind": "speech", "device_type": "input", "timestamp": at(1).isoformat(), "speaker": "you"},
              {"kind": "speech", "device_type": "output", "timestamp": at(2).isoformat(), "speaker": "someone"},
              {"kind": "speech", "device_type": "output", "timestamp": at(8).isoformat(), "speaker": "someone"},
              {"kind": "screen", "device_type": None, "timestamp": at(8).isoformat()}]
    mapped = vm.claims(claims)
    assert [(c["kind"], c.get("device_type"), c.get("speaker")) for c in mapped] == [
        ("speech", "output", "someone"), ("speech", "input", "you"), ("screen", None, None)]


@respx.mock
def test_the_capture_client_maps_the_transcript_and_covers_only_system_audio_in_the_press_languages() -> None:
    rows = {"data": [
        {"content": {"timestamp": at(8).isoformat(), "start_time": 0.0, "end_time": 3.0, "transcription": "the participant asks", "device_type": "Output"}},
        {"content": {"timestamp": at(8).isoformat(), "start_time": 0.0, "end_time": 3.0, "transcription": "the experimenter talks", "device_type": "Input"}}]}
    respx.get("http://sp/search").mock(return_value=httpx.Response(200, json=rows))
    cover = respx.post("http://sp/audio/retranscribe").mock(return_value=httpx.Response(200, json={"chunks_processed": 2}))
    stop = respx.post("http://sp/audio/device/stop").mock(return_value=httpx.Response(200, json={"success": True}))
    client = RetranscribeNudge(base_url="http://sp", api_key="k")
    client.voice = VoiceMap(lambda: CALL)
    turns = client.transcript(at(7), at(9))
    assert [(t["text"], t["device_type"]) for t in turns] == [("the participant asks", "input")]
    assert client.cover_press(at(7), at(9)) == 2 and cover.call_count == 1
    body = json.loads(cover.calls[0].request.content)
    assert body["device_is_input"] is False and body["languages"] == client.press_languages, "system audio, in the press languages, and no microphone call"
    assert client.stop_device("System Audio (output)") is True
    assert json.loads(stop.calls[0].request.content) == {"device_name": "System Audio (output)"}


def test_a_held_gate_keeps_unasked_cards_and_lets_a_press_through() -> None:
    gate = PauseGate()
    situation = Situation(as_of=T)
    unasked = Intent(kind="action", situation=situation, user_initiated=False)
    asked = Intent(kind="action", situation=situation, user_initiated=True)
    assert gate.is_open(unasked)
    gate.held = True
    assert not gate.is_open(unasked) and gate.is_open(asked)
    gate.held = False
    assert gate.is_open(unasked)


class FakeCapture:
    def __init__(self) -> None:
        self.stopped: list[str] = []
        self.done = threading.Event()

    def flush(self):
        return True

    def cover_press(self, start, end, timeout_seconds=None):
        return 3

    def stop_device(self, name):
        self.stopped.append(name)
        self.done.set()
        return True


def test_the_hold_records_the_call_and_a_proactive_block_stops_capture_after_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ASSISTANT_STUDY_VOICE", "remote")
    monkeypatch.setenv("ASSISTANT_STUDY_MIC_GUARD", "off")   # no capture in the test: no guard thread
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="proactive")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log, proactive=True)
    capture = FakeCapture()
    app.state.nudge_client = capture
    client = TestClient(app)
    assert app.state.study_voice == "remote" and client.get("/study").json()["voice"] == "remote"
    client.post("/study/hold", json={"hold": True, "source": "call"})
    assert app.state.pause_gate.held is True and app.state.study_held_spans[-1][1] is None
    client.post("/study/hold", json={"hold": False, "source": "call"})
    assert app.state.pause_gate.held is False and app.state.study_held_spans[-1][1] is not None
    assert capture.done.wait(2), "the proactive block stops capture once the call is covered"
    assert capture.stopped == ["System Audio (output)"] and app.state.proactive_loop.finished is True
    assert app.state.proactive_loop.tick() == "after the call: nothing is read"
    events = lambda: [json.loads(line)["event"] for line in Path(log.path).read_text().splitlines()]
    for _ in range(40):   # the event is written just after the stop returns, on the cover's thread
        if "capture_stopped" in events():
            break
        threading.Event().wait(0.05)
    assert "capture_stopped" in events()


def test_outside_remote_mode_nothing_changes(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ASSISTANT_STUDY_VOICE", raising=False)
    log = StudyLog(str(tmp_path / "log.jsonl"), participant="p01", condition="press")
    app = create_app(memory=FakeMemory([]), llm=FakeLLM({}), registry=registry(), executor=DryRunExecutor(),
                     press_window=RoutingWindow("you: x"), study_log=log)
    capture = FakeCapture()
    app.state.nudge_client = capture
    client = TestClient(app)
    client.post("/study/hold", json={"hold": True, "source": "call"})
    client.post("/study/hold", json={"hold": False, "source": "call"})
    assert not capture.done.wait(0.3) and capture.stopped == [] and app.state.study_voice == ""


@respx.mock
def test_the_running_microphones_are_found_for_the_guard_to_stop() -> None:
    """Screenpipe starts the Mac's default input by itself (the AirPods,
    2026-10-14); the remote mode stops whatever microphone is running."""
    respx.get("http://sp/audio/device/status").mock(return_value=httpx.Response(200, json=[
        {"name": "Fatih's AirPods Pro (input)", "is_running": True, "is_user_disabled": False},
        {"name": "MacBook Pro Microphone (input)", "is_running": False, "is_user_disabled": True},
        {"name": "System Audio (output)", "is_running": True, "is_user_disabled": False}]))
    client = RetranscribeNudge(base_url="http://sp", api_key="k")
    assert client.running_inputs() == ["Fatih's AirPods Pro (input)"], "microphones only, and only running ones"
    respx.get("http://sp/audio/device/status").mock(return_value=httpx.Response(500))
    assert client.running_inputs() == []
