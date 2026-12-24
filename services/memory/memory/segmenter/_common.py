"""Shared by every Segmenter implementation: turns a run of consecutive
records into one Episode.

The episode keeps the records; its `text` is rendered from them with the
speaker (or app) in front of every line. An earlier version space-joined
`row.text` here, which is where every speaker label in every dataset and
every live capture was lost -- see `models.py`.
"""

from __future__ import annotations

from typing import Sequence

from memory.models import Episode, Record


def build_episode(rows: Sequence[Record]) -> Episode:
    return Episode.from_records(rows)
