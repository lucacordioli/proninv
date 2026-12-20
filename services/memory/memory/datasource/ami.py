"""Real DataSource #1: the AMI Meeting Corpus (data/raw/ami), architecture.md
section 13's primary retrieval/decision benchmark. Joins per-speaker
`segments/*.xml` (transcriber-assigned turn boundaries) with
`words/*.xml` (per-word text + timing) to reconstruct a chronological,
multi-speaker transcript for one meeting.

Requires data/download.sh to have been run — data/raw is gitignored and
not part of this repo.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from memory.models import Record, RecordContext, RecordSource, SpeakerRef, SpeechDetail, record_identity

_NITE_ID = "{http://nite.sourceforge.net/}id"
_HREF_RANGE = re.compile(r"words(\d+)\)\.\.id\([^)]*words(\d+)\)")
_HREF_SINGLE = re.compile(r"words(\d+)\)")

# Word timings in these corpora are relative to meeting start, not wall
# clock time — anchored to an arbitrary fixed epoch so the segmenter's
# gap-based logic (which only cares about relative differences) works
# unchanged on real data.
_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _parse_word_range(href: str) -> tuple[int, int]:
    match = _HREF_RANGE.search(href)
    if match:
        return int(match.group(1)), int(match.group(2))
    single = _HREF_SINGLE.search(href)
    if single:
        idx = int(single.group(1))
        return idx, idx
    raise ValueError(f"unrecognized NITE word-range href: {href!r}")


def _load_words(path: Path) -> dict[int, tuple[str, bool]]:
    """id -> (text, is_punctuation). Skips non-<w> elements (vocalsound,
    disfmarker, pause, ...) and any <w> missing timing, since those carry
    no usable text/timing pair for our purposes.
    """
    words: dict[int, tuple[str, bool]] = {}
    for element in ET.parse(path).getroot():
        if element.tag != "w":
            continue
        if "starttime" not in element.attrib or "endtime" not in element.attrib:
            continue
        word_id = element.attrib.get(_NITE_ID, "")
        match = re.search(r"words(\d+)$", word_id)
        if not match:
            continue
        words[int(match.group(1))] = (element.text or "", element.attrib.get("punc") == "true")
    return words


def _load_segments(path: Path, words: dict[int, tuple[str, bool]]) -> list[tuple[float, float, str]]:
    rows: list[tuple[float, float, str]] = []
    for segment in ET.parse(path).getroot():
        if segment.tag != "segment":
            continue
        start = segment.attrib.get("transcriber_start")
        end = segment.attrib.get("transcriber_end")
        if start is None or end is None:
            continue

        tokens: list[str] = []
        for child in segment:
            href = child.attrib.get("href", "")
            if not href:
                continue
            lo, hi = _parse_word_range(href)
            for idx in range(lo, hi + 1):
                word = words.get(idx)
                if word is None or not word[0]:
                    continue
                text, is_punc = word
                if is_punc and tokens:
                    tokens[-1] = tokens[-1] + text
                else:
                    tokens.append(text)

        text = " ".join(tokens).strip()
        if text:
            rows.append((float(start), float(end), text))
    return rows


class AmiDataSource:
    def __init__(self, meeting_id: str = "EN2001a", root: Optional[Path] = None) -> None:
        self.meeting_id = meeting_id
        self.root = root or Path(os.environ.get("MEMORY_AMI_DIR", "/data/raw/ami"))

    def load(self) -> list[Record]:
        segments_dir = self.root / "segments"
        words_dir = self.root / "words"

        rows: list[tuple[datetime, datetime, str, str]] = []
        for segments_file in sorted(segments_dir.glob(f"{self.meeting_id}.*.segments.xml")):
            speaker = segments_file.name.split(".")[1]
            words_file = words_dir / f"{self.meeting_id}.{speaker}.words.xml"
            if not words_file.exists():
                continue

            words = _load_words(words_file)
            for start, end, text in _load_segments(segments_file, words):
                rows.append((_EPOCH + timedelta(seconds=start), _EPOCH + timedelta(seconds=end), speaker, text))

        rows.sort(key=lambda row: row[0])
        # Provenance, so an AMI episode knows its meeting and turn range --
        # what the supersession evaluation (memory/eval/supersession.py)
        # needs to say which meeting an answer came from. The speaker is
        # AMI's channel letter (A/B/C/D), which is also the `nxt_agent`
        # key the role binder maps to PM/ME/UI/ID.
        out: list[Record] = []
        for index, (start, end, speaker, text) in enumerate(rows):
            external = f"{self.meeting_id}:{index}"
            out.append(
                Record(
                    record_id=record_identity("ami", external),
                    modality="speech",
                    text=text,
                    start_time=start,
                    end_time=end,
                    source=RecordSource(system="ami", external_id=external),
                    context=RecordContext(meeting_id=self.meeting_id, turn_index=index),
                    detail=SpeechDetail(speaker=SpeakerRef(id=speaker, label=speaker, source="dataset")),
                )
            )
        return out
