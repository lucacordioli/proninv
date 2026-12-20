"""Real DataSource #2: QMSum (data/raw/qmsum), architecture.md section
12's retrieval-evaluation benchmark. Unlike AMI, QMSum ships no
timestamps at all -- only an ordered list of per-speaker turns per
meeting -- so timestamps here are entirely synthetic: a small fixed
increment within a meeting (segmenters need *some* time delta between
consecutive rows) and a large artificial gap between meetings (far
larger than any sane pause_threshold_seconds), so segmenting a
multi-meeting split never merges the last episode of one meeting into
the first of the next.

Also implements EvaluationDataSource: `specific_query_list` entries
(query + abstractive answer) become ground-truth EvaluationQuery pairs.
`general_query_list` ("summarize the whole meeting") is deliberately
excluded -- it isn't a retrieval-style query a claim-level search is
expected to answer.

`relevant_text_span` (turn-index provenance) IS now threaded through,
alongside the abstractive `answer` field: each raw meeting turn's
position in `meeting_transcripts` is preserved on its Record
(`meeting_id`=the meeting's filename stem, `turn_index`=its position in
the *raw*, unfiltered array -- `enumerate()` runs before the blank-text
`continue`, so indices survive skips exactly as `relevant_text_span`
expects), and each query's `relevant_text_span` entries are parsed into
`(start, end)` int tuples on `EvaluationQuery.relevant_spans`, alongside
`meeting_id` so a claim's provenance can only match ground truth from
its own meeting. This is what `memory.evaluate.provenance_overlap_f1`
uses -- see that module's docstring for why this is the more rigorous
relevance judge architecture.md section 12/13 actually prescribes
("used directly as relevance judgements"), and why the abstractive
`answer`-based `lexical_overlap_f1` judge (Option A) stays the default
regardless (backward-compatible, still meaningful on its own).

`MEMORY_QMSUM_MEETING` (comma-separated meeting stems) restricts a run to
those meetings -- the evaluation plan's phase 0 runs the wiki on one
meeting and reads the pages before spending on the split.

`load_situation_queries()` is phase 5: the same ground truth, but the
query text is the transcript *preceding* the relevant span -- what the
recall path's `LiveTranscriptSource` would actually hand over -- instead
of QMSum's explicit question. The gap between the two numbers is the
recall path's own cost.

Requires data/download.sh to have been run -- data/raw is gitignored and
not part of this repo.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from memory.models import Record, RecordContext, RecordSource, SpeakerRef, SpeechDetail, record_identity

from .evaluation import EvaluationQuery

_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
_TURN_STEP_SECONDS = 5.0
# Far larger than any pause_threshold_seconds a segmenter would plausibly
# use, so meetings never bleed into each other during segmentation.
_MEETING_GAP_SECONDS = 3600.0


class QMSumDataSource:
    def __init__(
        self,
        domain: Optional[str] = None,
        split: Optional[str] = None,
        root: Optional[Path] = None,
    ) -> None:
        self.domain = domain or os.environ.get("MEMORY_QMSUM_DOMAIN", "ALL")
        self.split = split or os.environ.get("MEMORY_QMSUM_SPLIT", "test")
        self.root = root or Path(os.environ.get("MEMORY_QMSUM_DIR", "/data/raw/qmsum/data"))
        only = os.environ.get("MEMORY_QMSUM_MEETING", "")
        self.meetings: Optional[set[str]] = {m.strip() for m in only.split(",") if m.strip()} or None

    def _meeting_files(self) -> list[Path]:
        split_dir = self.root / self.domain / self.split
        files = sorted(split_dir.glob("*.json"))
        if self.meetings is not None:
            files = [f for f in files if f.stem in self.meetings]
        return files

    def load(self) -> list[Record]:
        rows: list[Record] = []
        clock = _EPOCH
        for meeting_file in self._meeting_files():
            meeting_id = meeting_file.stem
            meeting = json.loads(meeting_file.read_text())
            # enumerate() over the raw (unfiltered) array so turn_index
            # survives blank-turn skips exactly as relevant_text_span's
            # indices expect -- a `continue` still advances enumerate's
            # counter, it just skips appending a row for that index.
            for turn_index, turn in enumerate(meeting.get("meeting_transcripts", [])):
                text = (turn.get("content") or "").strip()
                if not text:
                    continue
                start = clock
                end = clock + timedelta(seconds=_TURN_STEP_SECONDS)
                external = f"{meeting_id}:{turn_index}"
                rows.append(
                    Record(
                        record_id=record_identity("qmsum", external),
                        modality="speech",
                        text=text,
                        start_time=start,
                        end_time=end,
                        source=RecordSource(system="qmsum", external_id=external),
                        context=RecordContext(meeting_id=meeting_id, turn_index=turn_index),
                        detail=SpeechDetail(
                            speaker=SpeakerRef(label=turn.get("speaker") or None, source="dataset"),
                        ),
                    )
                )
                clock = end
            clock = clock + timedelta(seconds=_MEETING_GAP_SECONDS)
        return rows

    def load_situation_queries(self, window_turns: int = 20, labels: bool = False) -> list[EvaluationQuery]:
        """Ground truth as in `load_evaluation_queries()`, but the query is
        the transcript before the first relevant span -- `window_turns`
        turns, space-joined without speaker labels (what
        `window_buffer.TurnWindow.recent_transcript` produces; the
        evaluation then cuts it to the runtime's 280 characters in
        `memory.eval.query_shape`). `labels=True` renders "speaker: text"
        per line instead, for reading. Queries whose span starts at the
        very beginning (nothing precedes it) are skipped.

        Caveat, stated rather than hidden: the window and the span are
        in the *same* meeting, so this is a same-conversation query, not
        architecture.md section 12's "later moment recalling an earlier
        unit". It is a lower bound on the deployed path; the AMI series
        (memory/eval/supersession.py) supply the later-moment case."""
        out: list[EvaluationQuery] = []
        for meeting_file in self._meeting_files():
            meeting_id = meeting_file.stem
            meeting = json.loads(meeting_file.read_text())
            turns = meeting.get("meeting_transcripts", [])
            for item in meeting.get("specific_query_list", []):
                answer = (item.get("answer") or "").strip()
                spans = [(int(start), int(end)) for start, end in item.get("relevant_text_span", [])]
                if not answer or not spans:
                    continue
                first = min(start for start, _ in spans)
                window = [t for t in turns[max(0, first - window_turns):first] if (t.get("content") or "").strip()]
                if not window:
                    continue
                if labels:
                    text = "\n".join(f"{t.get('speaker') or 'unknown'}: {t['content'].strip()}" for t in window)
                else:
                    text = " ".join(t["content"].strip() for t in window)
                out.append(EvaluationQuery(query=text, relevant_text=answer, meeting_id=meeting_id, relevant_spans=spans))
        return out

    def load_evaluation_queries(self) -> list[EvaluationQuery]:
        """`specific_query_list` by default. `MEMORY_QMSUM_QUERIES=all`
        adds `general_query_list` ("summarize the whole meeting") as its
        own stratum, `kind="general"`: those have no turn span, and they
        are the queries a page-per-subject representation is built to
        answer, so leaving them out favours the claim stores as much as
        pooling them would favour the wiki. The harness reports the two
        kinds as separate rows."""
        which = os.environ.get("MEMORY_QMSUM_QUERIES", "specific")
        kinds = {"specific": ["specific"], "general": ["general"], "all": ["specific", "general"]}[which]
        queries: list[EvaluationQuery] = []
        for meeting_file in self._meeting_files():
            meeting_id = meeting_file.stem
            meeting = json.loads(meeting_file.read_text())
            for kind in kinds:
                for item in meeting.get(f"{kind}_query_list", []):
                    query = (item.get("query") or "").strip()
                    answer = (item.get("answer") or "").strip()
                    if query and answer:
                        spans = [(int(start), int(end)) for start, end in item.get("relevant_text_span", [])]
                        queries.append(EvaluationQuery(query=query, relevant_text=answer, meeting_id=meeting_id,
                                                       relevant_spans=spans, kind=kind))
        return queries
