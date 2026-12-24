"""A lecture is cut at slide changes, not at every sentence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from memory.models import Record, RecordContext, RecordSource, ScreenDetail, SpeakerRef, SpeechDetail
from memory.segmenter.slide_boundary import SlideBoundarySegmenter

T0 = datetime(2026, 2, 26, 9, 16, 0, tzinfo=timezone.utc)


def said(offset: float, text: str) -> Record:
    return Record(
        modality="speech", text=text,
        start_time=T0 + timedelta(seconds=offset), end_time=T0 + timedelta(seconds=offset + 5),
        source=RecordSource(system="screenpipe"),
        detail=SpeechDetail(speaker=SpeakerRef(name="Mirna Sartori")),
    )


def slide(offset: float, text: str) -> Record:
    return Record(
        modality="screen", text=text,
        start_time=T0 + timedelta(seconds=offset), end_time=T0 + timedelta(seconds=offset + 10),
        source=RecordSource(system="screenpipe", engine="ocr"),
        context=RecordContext(app_name="Replay", window_name="lecture"),
        detail=ScreenDetail(text_source="ocr"),
    )


def test_a_lecture_is_one_episode_per_slide() -> None:
    rows = [
        slide(0, "Human-to-Human Communication\nSpeech 39 bps\nWriting 24 bps"),
        said(5, "communication bandwidth is information in bits per second"),
        said(12, "writing is about 24 bits per second"),
        said(40, "your brain is the limiting factor"),
        slide(150, "Input\nDirect controls\nPointing and selection"),
        said(155, "the input can be a set of actions"),
        said(200, "annotating a picture is pointing and text entry"),
        slide(260, "Output\nDisplays\nAudio\nPhysical output"),
        said(265, "outputs can be tactile too"),
    ]
    episodes = SlideBoundarySegmenter(max_seconds=300, min_seconds=20).segment(rows)

    assert [len(e.records) for e in episodes] == [4, 3, 2]
    assert episodes[0].text.startswith("[0] Replay › lecture: Human-to-Human")
    assert "[1] Mirna Sartori: communication bandwidth" in episodes[0].text
    assert episodes[1].records[0].modality == "screen"


def test_the_same_slide_seen_again_does_not_cut() -> None:
    rows = [
        slide(0, "Input\nDirect controls\nPointing and selection\nText entry"),
        said(5, "first point"),
        slide(60, "Input\nDirect controls\nPointing and selection\nText entry\nDragging"),   # same slide, one more bullet revealed
        said(65, "second point"),
    ]
    assert len(SlideBoundarySegmenter().segment(rows)) == 1


def test_a_slide_flipped_through_quickly_joins_the_next() -> None:
    rows = [
        slide(0, "Agenda\nOne\nTwo\nThree"),
        said(3, "let us skip this"),
        slide(8, "Deep dive\nThe real content starts here"),
        said(12, "so here is the first idea"),
        said(100, "and the second"),
    ]
    episodes = SlideBoundarySegmenter(min_seconds=20).segment(rows)
    assert len(episodes) == 1


def test_a_long_slide_is_cut_at_the_maximum_length() -> None:
    rows = [slide(0, "Demo\nlive coding")] + [said(30 * i, f"sentence {i}") for i in range(1, 25)]   # 12 minutes
    episodes = SlideBoundarySegmenter(max_seconds=300).segment(rows)
    assert len(episodes) == 3
    assert all(len(e.records) > 1 for e in episodes)


def test_speech_only_degrades_to_fixed_windows() -> None:
    rows = [said(20 * i, f"sentence {i}") for i in range(40)]   # 13 minutes, no slides
    episodes = SlideBoundarySegmenter(max_seconds=300).segment(rows)
    assert len(episodes) == 3


def test_row_counts_add_up_for_the_live_segmenter() -> None:
    rows = [slide(0, "A\nfirst"), said(5, "x"), slide(100, "B\nsecond"), said(105, "y")]
    with_counts = SlideBoundarySegmenter().segment_with_row_counts(rows)
    assert [n for _, n in with_counts] == [2, 2]
