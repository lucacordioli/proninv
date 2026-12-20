from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory.datasource.qmsum import QMSumDataSource
from memory.segmenter.event_boundary import EventBoundarySegmenter

_REAL_QMSUM_ROOT = Path("/data/raw/qmsum/data")

_FIXTURE_MEETING = {
    "topic_list": [{"topic": "intro", "relevant_text_span": [["0", "1"]]}],
    "general_query_list": [{"query": "Summarize the whole meeting.", "answer": "A short overall summary."}],
    "specific_query_list": [
        {
            "query": "What did Alice propose?",
            "answer": "Alice proposed moving the deploy to friday.",
            "relevant_text_span": [["0", "0"]],
        },
        {
            "query": "  ",  # blank query -- must be skipped
            "answer": "should be skipped",
            "relevant_text_span": [["0", "0"]],
        },
    ],
    "meeting_transcripts": [
        {"speaker": "Alice", "content": "I think we should move the deploy to friday."},
        {"speaker": "Bob", "content": "Agreed, I will review the pull request tomorrow."},
    ],
}


def _write_meeting(root: Path, domain: str, split: str, name: str, meeting: dict) -> None:
    split_dir = root / domain / split
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / f"{name}.json").write_text(json.dumps(meeting))


def test_load_returns_chronological_rows_with_synthetic_timestamps(tmp_path: Path) -> None:
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", _FIXTURE_MEETING)

    rows = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load()

    assert [row.speaker.label for row in rows] == ["Alice", "Bob"]
    assert [row.text for row in rows] == [
        "I think we should move the deploy to friday.",
        "Agreed, I will review the pull request tomorrow.",
    ]
    assert rows[0].start_time < rows[1].start_time < rows[1].end_time


def test_load_inserts_a_large_gap_between_separate_meetings(tmp_path: Path) -> None:
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", _FIXTURE_MEETING)
    _write_meeting(tmp_path, "ALL", "test", "meeting_b", _FIXTURE_MEETING)

    rows = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load()

    assert len(rows) == 4
    gap = (rows[2].start_time - rows[1].end_time).total_seconds()
    within_meeting_gap = (rows[1].start_time - rows[0].end_time).total_seconds()
    assert gap > within_meeting_gap  # inter-meeting gap dwarfs the intra-meeting step


def test_load_evaluation_queries_uses_specific_query_list_only(tmp_path: Path) -> None:
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", _FIXTURE_MEETING)

    queries = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load_evaluation_queries()

    # blank query skipped, general_query_list excluded entirely
    assert len(queries) == 1
    assert queries[0].query == "What did Alice propose?"
    assert queries[0].relevant_text == "Alice proposed moving the deploy to friday."


def test_load_sets_meeting_id_and_turn_index_on_each_row(tmp_path: Path) -> None:
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", _FIXTURE_MEETING)
    _write_meeting(tmp_path, "ALL", "test", "meeting_b", _FIXTURE_MEETING)

    rows = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load()

    assert [row.context.meeting_id for row in rows] == ["meeting_a", "meeting_a", "meeting_b", "meeting_b"]
    assert [row.context.turn_index for row in rows] == [0, 1, 0, 1]


def test_load_turn_index_survives_blank_turn_skips(tmp_path: Path) -> None:
    meeting = {
        **_FIXTURE_MEETING,
        "meeting_transcripts": [
            {"speaker": "Alice", "content": "I think we should move the deploy to friday."},
            {"speaker": "Bob", "content": "   "},  # blank -- dropped, but must not shift later indices
            {"speaker": "Bob", "content": "Agreed, I will review the pull request tomorrow."},
        ],
    }
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", meeting)

    rows = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load()

    # the blank turn (raw index 1) is skipped entirely, but the surviving
    # rows keep their original raw indices (0 and 2), not a re-packed 0/1
    assert [row.context.turn_index for row in rows] == [0, 2]


def test_load_evaluation_queries_parses_relevant_text_span(tmp_path: Path) -> None:
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", _FIXTURE_MEETING)

    queries = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load_evaluation_queries()

    assert queries[0].meeting_id == "meeting_a"
    assert queries[0].relevant_spans == [(0, 0)]


def test_load_evaluation_queries_handles_multiple_disjoint_spans(tmp_path: Path) -> None:
    meeting = {
        **_FIXTURE_MEETING,
        "specific_query_list": [
            {
                "query": "What did the group decide overall?",
                "answer": "They agreed on friday and the review.",
                "relevant_text_span": [["0", "0"], ["5", "8"]],
            }
        ],
    }
    _write_meeting(tmp_path, "ALL", "test", "meeting_a", meeting)

    queries = QMSumDataSource(domain="ALL", split="test", root=tmp_path).load_evaluation_queries()

    assert queries[0].relevant_spans == [(0, 0), (5, 8)]


def test_domain_and_split_default_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MEMORY_QMSUM_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_QMSUM_DOMAIN", "Committee")
    monkeypatch.setenv("MEMORY_QMSUM_SPLIT", "val")
    _write_meeting(tmp_path, "Committee", "val", "meeting_a", _FIXTURE_MEETING)

    datasource = QMSumDataSource()

    assert datasource.domain == "Committee"
    assert datasource.split == "val"
    assert len(datasource.load()) == 2


def test_a_transcript_with_no_meetings_in_the_split_loads_empty(tmp_path: Path) -> None:
    (tmp_path / "ALL" / "test").mkdir(parents=True)
    assert QMSumDataSource(domain="ALL", split="test", root=tmp_path).load() == []


pytestmark_real = pytest.mark.skipif(
    not _REAL_QMSUM_ROOT.exists(),
    reason="data/raw/qmsum not present -- run data/download.sh first",
)


@pytestmark_real
def test_real_corpus_loads_and_segments_without_error() -> None:
    rows = QMSumDataSource(domain="Academic", split="test", root=_REAL_QMSUM_ROOT).load()

    assert len(rows) > 0
    timestamps = [row.start_time for row in rows]
    assert timestamps == sorted(timestamps)

    episodes = EventBoundarySegmenter(pause_threshold_seconds=30).segment(rows)
    assert len(episodes) > 0
    assert len(episodes) < len(rows)


@pytestmark_real
def test_real_corpus_evaluation_queries_are_nonempty() -> None:
    queries = QMSumDataSource(domain="Academic", split="test", root=_REAL_QMSUM_ROOT).load_evaluation_queries()

    assert len(queries) > 0
    assert all(q.query.strip() and q.relevant_text.strip() for q in queries)
