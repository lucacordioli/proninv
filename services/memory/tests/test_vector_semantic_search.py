"""Proves real BGE semantic search actually works, not just "doesn't
crash" — a paraphrase sharing no keywords with the stored claim should
still rank it above an unrelated claim. keyword_files is excluded here
on purpose: it's pure keyword search, so this exact scenario (no shared
words) is expected to fail there — that's not a regression, it's the
whole point of comparing the three backends.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from memory.models import Claim
from memory.store import HybridStore, VectorOnlyStore

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _make_vector_only(tmp_path):
    return VectorOnlyStore(db_path=str(tmp_path / "vector.db"))


def _make_hybrid(tmp_path):
    return HybridStore(directory=str(tmp_path / "karpathy"), db_path=str(tmp_path / "vector.db"))


@pytest.fixture(params=[_make_vector_only, _make_hybrid], ids=["vector_only", "hybrid"])
def store(request, tmp_path):
    return request.param(tmp_path)


def _claim(text: str) -> Claim:
    return Claim(episode_id=uuid4(), text=text, timestamp=T0)


@pytest.mark.parametrize("make", [_make_vector_only, _make_hybrid], ids=["vector_only", "hybrid"])
def test_opens_db_in_a_directory_that_does_not_exist_yet(make, tmp_path) -> None:
    # MemoryConfig.fresh() wipes data/memory/runs/<store>/ before every
    # evaluation ingest; the store must recreate it rather than die on
    # sqlite3's "unable to open database file" (the first real smoke run).
    store = make(tmp_path / "runs" / "vector_only")
    store.write(_claim("the store recreated its own run directory"))
    assert store.search("run directory")


def test_paraphrase_with_no_shared_keywords_still_ranks_first(store) -> None:
    relevant = _claim("the quarterly budget review got pushed back to next friday")
    unrelated = _claim("the office plants need watering twice a week")
    store.write(relevant)
    store.write(unrelated)

    # No word in the query appears verbatim in `relevant`'s text.
    results = store.search("when is the finance meeting rescheduled for")

    assert results[0].id == relevant.id
