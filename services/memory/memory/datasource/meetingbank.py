"""Real DataSource #3: MeetingBank (data/raw/meetingbank), architecture.md
section 13's longitudinal-state/supersession benchmark. Unlike AMI/QMSum,
this JSONL export has no per-speaker turn structure at all -- just one
flattened transcript string per meeting (`{summary, uid, id, transcript}`)
-- so one Record per meeting is the honest granularity here;
inventing sub-meeting turn boundaries where the data provides none would
be false precision.

`uid` (e.g. "DenverCityCouncil_05012017_17-0161") encodes the real
meeting date and a recurring matter/agenda-item identifier -- verified
directly against the corpus: the same matter id genuinely reappears
across several dated meetings within one council (the exact "recurring
agenda items ... grouped into timelines" architecture.md describes).
Parsed via regex (not a fixed-position split on "_") because at least
one uid in the wild is malformed (a duplicated council prefix,
"AlamedaCC_AlamedaCC_04072015_2020-7929") in a way that breaks
positional splitting but not date extraction.

Deliberately narrow scope for now: this loads a DataSource (one row per
meeting, real chronological order). It does NOT implement
EvaluationDataSource (MeetingBank has a `summary` per meeting, not a
query/answer pair like QMSum, so it isn't retrieval ground truth in the
same shape) and does NOT thread `uid`'s matter-id through
Record/Episode/Claim for cross-meeting timeline grouping --
that's real follow-on work for the longitudinal/supersession evaluation
this dataset is meant to support later, not needed for the first
retrieval-quality result.

Requires data/download.sh to have been run -- data/raw is gitignored and
not part of this repo.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from memory.models import DocumentDetail, Record, RecordSource, record_identity

_DATE_RE = re.compile(r"_(\d{8})_")

# Every row here is already an entire meeting (no natural sub-meeting
# turn boundaries exist in this data), so a large, strictly-increasing
# synthetic offset is layered on top of each meeting's real parsed date:
# real same-date collisions do happen (several councils, sometimes
# several meetings a day), and without this a segmenter could merge two
# genuinely distinct meetings that happen to share a calendar date.
# Larger than any sane pause_threshold_seconds, so every row reliably
# becomes its own episode if ever run through event_boundary/fixed_window.
_ROW_OFFSET_SECONDS = 3600.0


def _parse_date(uid: str) -> datetime:
    match = _DATE_RE.search(uid)
    if not match:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    return datetime.strptime(match.group(1), "%m%d%Y").replace(tzinfo=timezone.utc)


class MeetingBankDataSource:
    def __init__(self, split: Optional[str] = None, root: Optional[Path] = None) -> None:
        # MeetingBank's own split names -- "train"/"validation"/"test" --
        # deliberately not normalized to QMSum's "val", since that's what
        # the actual downloaded filenames are.
        self.split = split or os.environ.get("MEMORY_MEETINGBANK_SPLIT", "test")
        self.root = root or Path(os.environ.get("MEMORY_MEETINGBANK_DIR", "/data/raw/meetingbank"))

    def load(self) -> list[Record]:
        path = self.root / f"{self.split}.json"
        if not path.exists():
            return []

        parsed: list[tuple[datetime, str, str]] = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = (record.get("transcript") or "").strip()
            if not text:
                continue
            uid = record.get("uid", "")
            parsed.append((_parse_date(uid), uid, text))

        parsed.sort(key=lambda item: item[0])

        # One whole-meeting transcript per row, no speakers: a document,
        # not speech -- the record says so instead of pretending.
        rows: list[Record] = []
        for index, (date, uid, text) in enumerate(parsed):
            start = date + timedelta(seconds=index * _ROW_OFFSET_SECONDS)
            external = uid or f"{self.split}:{index}"
            rows.append(
                Record(
                    record_id=record_identity("meetingbank", external),
                    modality="document",
                    text=text,
                    start_time=start,
                    end_time=start,
                    source=RecordSource(system="meetingbank", external_id=external),
                    detail=DocumentDetail(title=uid or None),
                )
            )
        return rows
