from __future__ import annotations

from pathlib import Path

import pytest

from memory.datasource.ami import AmiDataSource
from memory.segmenter.event_boundary import EventBoundarySegmenter

_AMI_ROOT = Path("/data/raw/ami")

pytestmark = pytest.mark.skipif(
    not _AMI_ROOT.exists(),
    reason="data/raw/ami not present — run data/download.sh first",
)


def test_loads_a_real_meeting_as_a_chronological_multi_speaker_transcript() -> None:
    rows = AmiDataSource(meeting_id="EN2001a", root=_AMI_ROOT).load()

    assert len(rows) > 0
    # chronological across all speakers, not grouped per-speaker
    timestamps = [row.start_time for row in rows]
    assert timestamps == sorted(timestamps)
    # more than one speaker actually got picked up
    assert len({row.speaker.label for row in rows}) > 1
    # real text, not empty/whitespace-only rows
    assert all(row.text.strip() for row in rows)


def test_real_transcript_can_be_segmented_without_error() -> None:
    rows = AmiDataSource(meeting_id="EN2001a", root=_AMI_ROOT).load()
    episodes = EventBoundarySegmenter(pause_threshold_seconds=5).segment(rows)

    assert len(episodes) > 0
    assert len(episodes) < len(rows)  # some rows actually got merged
