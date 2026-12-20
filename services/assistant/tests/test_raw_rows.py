"""Rows of screenpipe's database become claims: the shape the pipeline
reads, the audio time arithmetic, grouping and deduplication."""

from __future__ import annotations

from assistant.pipeline.raw_rows import (
    audio_row_to_claim, dedupe_ocr, group_audio, ocr_row_to_claim, row_to_claim, trim_around, turn_to_claim,
)

T = "2026-09-21T13:32:00+00:00"


def ocr(frame_id=1, text="Asphalt 8 Gauntlet beat your rival's ghost", app="Asphalt 8", window="Asphalt8", ts=T):
    return {"frame_id": frame_id, "text": text, "timestamp": ts, "app_name": app, "window_name": window, "browser_url": None}


def audio(chunk_id=7, text="the deadline is next friday at noon", start=12.5, end=15.0, speaker=None, label=None, device="Output", ts=T):
    return {"chunk_id": chunk_id, "transcription": text, "timestamp": ts, "start_time": start, "end_time": end,
            "speaker": speaker, "speaker_label": label, "device_type": device}


def test_an_ocr_row_becomes_a_screen_claim_with_where_and_when() -> None:
    c = ocr_row_to_claim(ocr(), keywords=["gauntlet"])
    assert c["id"] == "sp:ocr:1" and c["kind"] == "screen" and c["source"] == "raw"
    assert c["subject"] == "Asphalt8" and c["app_name"] == "Asphalt 8" and c["timestamp"] == T
    assert c["type"] == "context" and c["keyword_hits"] == 1


def test_short_texts_and_proninvs_own_window_are_dropped() -> None:
    assert ocr_row_to_claim(ocr(text="ok")) is None
    assert ocr_row_to_claim(ocr(text="12 34 56 78 90 11 12")) is None
    assert ocr_row_to_claim(ocr(app="proninv", window="proninv")) is None
    assert ocr_row_to_claim(ocr(ts=None)) is None


def test_long_ocr_text_is_trimmed_around_the_first_keyword() -> None:
    text = "x " * 400 + "the great wall challenge target 00:53" + " y" * 400
    out = trim_around(text, ["challenge"], chars=200)
    assert len(out) <= 202 and "challenge" in out and out.startswith("…") and out.endswith("…")
    assert trim_around("short", ["a"], 10) == "short"
    assert trim_around("a" * 50, ["zzz"], 10).endswith("…")


def test_an_audio_row_is_placed_at_chunk_time_plus_offset() -> None:
    c = audio_row_to_claim(audio(), keywords=["deadline"])
    assert c["id"] == "sp:audio:7:12.5" and c["kind"] == "speech"
    assert c["timestamp"] == "2026-09-21T13:32:12.500000+00:00" and c["end_timestamp"] == "2026-09-21T13:32:15+00:00"
    assert c["keyword_hits"] == 1


def test_the_speaker_is_the_name_then_the_label_then_you_or_a_number() -> None:
    assert audio_row_to_claim(audio(speaker={"id": 3, "name": "Mirna"}))["speaker"] == "Mirna"
    assert audio_row_to_claim(audio(label="SPEAKER_02"))["speaker"] == "SPEAKER_02"
    assert audio_row_to_claim(audio(device="Input"))["speaker"] == "you"
    assert audio_row_to_claim(audio(speaker={"id": 3}))["speaker"] == "speaker 3"
    assert audio_row_to_claim(audio(text="uh yes")) is None


def test_group_audio_joins_one_speakers_consecutive_segments() -> None:
    a = audio_row_to_claim(audio(start=0.0, end=2.0, label="A", text="the deadline is"))
    b = audio_row_to_claim(audio(start=3.0, end=6.0, label="A", text="next friday at noon"))
    c = audio_row_to_claim(audio(start=7.0, end=9.0, label="B", text="are you sure about that"))
    d = audio_row_to_claim(audio(start=40.0, end=42.0, label="A", text="yes I am quite sure"))
    out = group_audio([d, c, b, a])
    assert [x["speaker"] for x in out] == ["A", "B", "A"]
    assert out[0]["text"] == "the deadline is next friday at noon" and out[0]["id"] == a["id"]
    assert out[0]["end_timestamp"] == b["end_timestamp"]


def test_dedupe_ocr_keeps_the_newest_of_identical_text_and_collapses_a_window_burst() -> None:
    older = ocr_row_to_claim(ocr(frame_id=1, ts="2026-09-21T13:31:00+00:00"))
    newer = ocr_row_to_claim(ocr(frame_id=2, ts="2026-09-21T13:31:30+00:00"))
    longer = ocr_row_to_claim(ocr(frame_id=3, text="Asphalt 8 Gauntlet beat your rival's ghost and the Great Wall challenge", ts="2026-09-21T13:31:40+00:00"))
    other = ocr_row_to_claim(ocr(frame_id=4, app="Safari", window="Docs", text="Reading about Nuxt data fetching helpers", ts="2026-09-21T13:20:00+00:00"))
    out = dedupe_ocr([older, newer, longer, other])
    assert [c["id"] for c in out] == ["sp:ocr:3", "sp:ocr:4"]
    assert "Great Wall" in out[0]["text"]


def test_a_turn_from_memory_api_maps_the_same_way_and_unknown_types_are_skipped() -> None:
    t = turn_to_claim({"event_id": "e1", "start_time": T, "end_time": "2026-09-21T13:32:04+00:00", "speaker_id": 2, "speaker_label": None, "text": "we ship on friday"})
    assert t["id"] == "mem:turn:e1" and t["speaker"] == "speaker 2" and t["kind"] == "speech"
    assert row_to_claim({"type": "UI", "content": {}}) is None
    assert row_to_claim({"type": "OCR", "content": ocr()})["kind"] == "screen"
    assert row_to_claim({"type": "Audio", "content": audio()})["kind"] == "speech"
