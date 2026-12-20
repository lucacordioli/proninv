from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory.datasource.meetingbank import MeetingBankDataSource
from memory.segmenter.event_boundary import EventBoundarySegmenter

_REAL_MEETINGBANK_ROOT = Path("/data/raw/meetingbank")


def _write_split(root: Path, split: str, records: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record) for record in records]
    (root / f"{split}.json").write_text("\n".join(lines) + "\n")


def test_load_returns_one_row_per_meeting_in_chronological_order(tmp_path: Path) -> None:
    _write_split(
        tmp_path,
        "test",
        [
            {"uid": "DenverCityCouncil_04102017_17-0161", "id": 1, "transcript": "second meeting text"},
            {"uid": "DenverCityCouncil_02272017_17-0161", "id": 0, "transcript": "first meeting text"},
        ],
    )

    rows = MeetingBankDataSource(split="test", root=tmp_path).load()

    assert [row.text for row in rows] == ["first meeting text", "second meeting text"]
    assert rows[0].start_time < rows[1].start_time
    assert all(row.speaker is None for row in rows)


def test_same_date_meetings_get_distinct_monotonic_timestamps(tmp_path: Path) -> None:
    _write_split(
        tmp_path,
        "test",
        [
            {"uid": "SeattleCityCouncil_06282022_CF 314495", "id": 0, "transcript": "meeting a"},
            {"uid": "DenverCityCouncil_06282022_20-0071", "id": 1, "transcript": "meeting b"},
        ],
    )

    rows = MeetingBankDataSource(split="test", root=tmp_path).load()

    assert len(rows) == 2
    assert rows[0].start_time != rows[1].start_time


def test_malformed_uid_falls_back_gracefully_instead_of_crashing(tmp_path: Path) -> None:
    _write_split(
        tmp_path,
        "test",
        [
            {"uid": "AlamedaCC_AlamedaCC_04072015_2020-7929", "id": 0, "transcript": "malformed uid row"},
            {"uid": "DenverCityCouncil_04102017_17-0161", "id": 1, "transcript": "normal row"},
        ],
    )

    rows = MeetingBankDataSource(split="test", root=tmp_path).load()

    assert {row.text for row in rows} == {"malformed uid row", "normal row"}


def test_blank_transcripts_are_skipped(tmp_path: Path) -> None:
    _write_split(
        tmp_path,
        "test",
        [
            {"uid": "DenverCityCouncil_04102017_17-0161", "id": 0, "transcript": "   "},
            {"uid": "DenverCityCouncil_02272017_17-0161", "id": 1, "transcript": "real content"},
        ],
    )

    rows = MeetingBankDataSource(split="test", root=tmp_path).load()

    assert [row.text for row in rows] == ["real content"]


def test_a_missing_split_file_loads_empty(tmp_path: Path) -> None:
    assert MeetingBankDataSource(split="test", root=tmp_path).load() == []


def test_split_and_root_default_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MEMORY_MEETINGBANK_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_MEETINGBANK_SPLIT", "validation")
    _write_split(tmp_path, "validation", [{"uid": "DenverCityCouncil_04102017_17-0161", "id": 0, "transcript": "x"}])

    datasource = MeetingBankDataSource()

    assert datasource.split == "validation"
    assert len(datasource.load()) == 1


pytestmark_real = pytest.mark.skipif(
    not _REAL_MEETINGBANK_ROOT.exists(),
    reason="data/raw/meetingbank not present -- run data/download.sh first",
)


@pytestmark_real
def test_real_corpus_loads_and_segments_without_error() -> None:
    rows = MeetingBankDataSource(split="test", root=_REAL_MEETINGBANK_ROOT).load()

    assert len(rows) > 0
    timestamps = [row.start_time for row in rows]
    assert timestamps == sorted(timestamps)

    # every row is already its own meeting -- the pause-based segmenter
    # should never merge two of them together.
    episodes = EventBoundarySegmenter().segment(rows)
    assert len(episodes) == len(rows)
