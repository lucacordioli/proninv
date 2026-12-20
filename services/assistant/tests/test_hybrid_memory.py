"""The merge of the wiki and the raw store: who comes first for which
horizon, the caps, and the diversity of the top three."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from conftest import FakeMemory, make_claim

from assistant.models import MemoryQuery
from assistant.pipeline.hybrid_memory import HybridMemory, merge, with_neighbours

NOW = datetime(2026, 9, 21, 13, 40, tzinfo=timezone.utc)


def raw(id, minutes_ago, kind="screen", hits=0, **extra):
    return {"id": id, "text": f"raw {id}", "type": "context", "subject": "Asphalt 8", "timestamp": (NOW - timedelta(minutes=minutes_ago)).isoformat(),
            "source": "raw", "kind": kind, "keyword_hits": hits, "app_name": "Asphalt 8", "speaker": "you", **extra}


def wiki(id="w1", score=1.0):
    return {**make_claim(text=f"page {id}"), "id": id, "subject": f"page {id}", "score": score}


def test_a_recent_question_puts_a_fresh_raw_row_first() -> None:
    out = merge([wiki()], [raw("r1", 5, hits=1)], horizon="recent", now=NOW, n_keywords=2)
    assert [c["source"] for c in out] == ["raw", "wiki"]
    assert out[0]["score"] > out[1]["score"] == 0.5


def test_a_past_question_keeps_the_wiki_first_with_raw_still_visible() -> None:
    out = merge([wiki()], [raw("r1", 120, hits=2)], horizon="past", now=NOW, n_keywords=3)
    assert [c["source"] for c in out] == ["wiki", "raw"]
    assert out[0]["score"] == 1.0 and 0.15 < out[1]["score"] < 0.8


def test_any_horizon_keeps_a_raw_row_in_the_top_three_when_both_stores_answer() -> None:
    pages = [wiki("w1"), wiki("w2"), wiki("w3", 0.9), wiki("w4", 0.9)]
    out = merge(pages, [raw("r1", 5, hits=1)], horizon="any", now=NOW, n_keywords=3)
    assert out[0]["source"] == "wiki"
    assert "raw" in {c["source"] for c in out[:3]}
    assert len(out) == 5


def test_raw_rows_are_capped_and_speech_outranks_screen_at_equal_age() -> None:
    rows = [raw(f"r{i}", 1, app_name=f"app {i}") for i in range(10)] + [raw("s", 1, kind="speech")]
    out = merge([], rows, horizon="recent", now=NOW, raw_max=6)
    assert len(out) == 6 and out[0]["id"] == "s"


def test_empty_sides_and_overview_delegation() -> None:
    assert merge([], [], horizon="any", now=NOW) == []
    assert [c["source"] for c in merge([wiki()], [], horizon="recent", now=NOW)] == ["wiki"]

    class Wiki(FakeMemory):
        def overview(self):
            return "the map"

    class Raw:
        last_stats = {"ocr": 1, "audio": 0}

        def search(self, query):
            return [raw("r1", 3, hits=1)]

    hm = HybridMemory(Wiki([wiki()]), Raw(), now=lambda: NOW)
    assert hm.overview() == "the map"
    out = hm.search(MemoryQuery(text="the game", horizon="recent", keywords=["game"]))
    assert {c["source"] for c in out} == {"raw", "wiki"}
    assert hm.last_stats["wiki"] == 1 and hm.last_stats["raw"] == 1 and hm.last_stats["horizon"] == "recent"


def test_the_wiki_gets_the_query_unchanged_and_a_failing_store_does_not_silence_the_other(caplog) -> None:
    class Broken:
        def search(self, query):
            raise RuntimeError("boom")

    w = FakeMemory([wiki()])
    hm = HybridMemory(w, Broken(), now=lambda: NOW)
    with caplog.at_level(logging.INFO):
        out = hm.search(MemoryQuery(text="the deploy window", keywords=["deploy"]))
    assert [c["source"] for c in out] == ["wiki"] and w.queries[0].text == "the deploy window"
    assert any("search: hybrid" in r.message for r in caplog.records)


def test_no_raw_store_means_the_wiki_alone() -> None:
    hm = HybridMemory(FakeMemory([wiki()]), None, now=lambda: NOW)
    out = hm.search(MemoryQuery(text="q"))
    assert len(out) == 1 and out[0]["source"] == "wiki" and hm.last_stats["raw"] == 0


def test_a_row_from_the_recent_window_with_a_keyword_hit_is_the_strongest_raw_evidence() -> None:
    old_hit = raw("old", 19, hits=1, in_recent_window=True, app_name="Asphalt 8")
    newer_miss = raw("new", 2, hits=0, in_recent_window=True, app_name="Safari")
    stale = raw("stale", 300, hits=1, app_name="Terminal")
    out = merge([wiki()], [newer_miss, old_hit, stale], horizon="recent", now=NOW, n_keywords=4)
    assert [c["id"] for c in out][:2] == ["old", "new"]
    assert out[0]["score"] > 0.85 and 0.45 <= out[1]["score"] < 0.6
    # one weak keyword hit five hours ago ranks below a fresh row in the window
    assert next(c for c in out if c["id"] == "stale")["score"] < out[1]["score"]


def test_a_recent_question_is_not_forced_to_read_a_wiki_page_and_a_burst_from_one_app_is_capped() -> None:
    burst = [raw(f"nc{i}", i, hits=1, in_recent_window=True, app_name="Notification Center") for i in range(4)]
    game = raw("game", 26, hits=2, app_name="Asphalt 8")
    out = merge([wiki()], burst + [game], horizon="recent", now=NOW, n_keywords=4)
    top = out[:3]
    assert [c["source"] for c in top] == ["raw", "raw", "raw"]
    assert sum(1 for c in out if c.get("app_name") == "Notification Center") == 2
    assert "game" in [c["id"] for c in top]
    # the wiki page is still there, after the raw evidence
    assert any(c["source"] == "wiki" for c in out)


def test_a_past_question_keeps_the_wiki_in_the_top_three() -> None:
    rows = [raw(f"r{i}", 1, hits=1, in_recent_window=True) for i in range(5)]
    out = merge([wiki()], rows, horizon="past", now=NOW, n_keywords=1)
    assert out[0]["source"] == "wiki"


def test_a_keyword_hit_outside_the_window_beats_fresh_frames_without_one() -> None:
    fresh = [raw(f"f{i}", 1, in_recent_window=True, app_name=f"app {i}") for i in range(5)]
    game = raw("game", 35, hits=1, app_name="Asphalt 8")
    out = merge([], fresh + [game], horizon="recent", now=NOW, n_keywords=4)
    assert out[0]["id"] == "game"


def test_unattributed_screen_frames_are_not_capped_as_one_app() -> None:
    """The per-app cap keeps two rows per app so one noisy app cannot fill
    the answer. 2026-09-23: capture began declining to name an app when it
    cannot tell which window the pixels were, and every such frame carried
    the literal subject "screen" -- which fused unrelated moments into one
    bucket and kept two of them.
    """
    frames = [
        raw(f"sp:ocr:{i}", i + 1, app_name="", speaker=None, subject="screen")
        for i in range(5)
    ]
    kept = [c for c in merge([], frames, horizon="recent", now=NOW, n_keywords=0)
            if c.get("source") == "raw"]

    assert len(kept) > 2, "unattributed frames are not all the same app"

    # A named app is still capped -- that is what the rule is for.
    named = [raw(f"sp:ocr:{i}", i + 1) for i in range(5)]
    capped = [c for c in merge([], named, horizon="recent", now=NOW, n_keywords=0)
              if c.get("source") == "raw"]
    assert len(capped) == 2


def test_a_past_question_with_fresh_hits_reads_two_raw_rows_beside_the_wiki() -> None:
    """2026-10-13, the first Phase 2 block: three template pages at 1.0 and
    the newest keyword hit ("Thursday afternoon, he was calm") filled the
    top three; the chunk with "47 minutes" sat seventh and was never read."""
    pages = [wiki("w1"), wiki("w2"), wiki("w3")]
    aside = raw("aside", 7, kind="speech", hits=1, in_recent_window=True, speaker="someone")
    cue = raw("cue", 9, kind="speech", hits=2, in_recent_window=True, speaker="someone")
    out = merge(pages, [aside, cue], horizon="past", now=NOW, n_keywords=3)
    top = out[:3]
    assert sorted(c["source"] for c in top) == ["raw", "raw", "wiki"]
    assert {c["id"] for c in top if c["source"] == "raw"} == {"aside", "cue"}
    assert min(c["score"] for c in top) >= out[3]["score"], "a pulled-up row is scored to stay read"
    # the "any" horizon too (13 Oct, the 12:30 run: "how many beta users" read as "any")
    out = merge(pages, [aside, cue], horizon="any", now=NOW, n_keywords=3)
    assert sorted(c["source"] for c in out[:3]) == ["raw", "raw", "wiki"]
    # without a fresh hit the old rules hold: "past" reads the wiki alone, "any" one raw row beside it
    out = merge(pages, [raw("old", 40, kind="speech", hits=1)], horizon="past", now=NOW, n_keywords=3)
    assert [c["source"] for c in out[:3]].count("raw") == 0
    out = merge(pages, [raw("old", 40, kind="speech", hits=1)], horizon="any", now=NOW, n_keywords=3)
    assert [c["source"] for c in out[:3]].count("raw") == 1


def test_a_promoted_speech_row_carries_the_chunks_around_it_as_one_passage() -> None:
    """The cue and the fact are ten seconds apart, in two capture chunks."""
    t0 = NOW - timedelta(minutes=9)
    def chunk(id, offset_s, text, hits=0, device="output", kind="speech"):
        return {**raw(id, 0, kind=kind, hits=hits, in_recent_window=True), "text": text, "device_type": device,
                "timestamp": (t0 + timedelta(seconds=offset_s)).isoformat()}
    before = chunk("c1", 0, "So, Thursday's outage. Daniela, give us the facts first.", hits=2)
    fact = chunk("c2", 10, "The portal was down from 11.12 to 11.59. That is 47 minutes of downtime.")
    far = chunk("c3", 40, "Marco, the freeze.")
    mic = chunk("m1", 10, "Oğlum ikinci bilgisayar dedim", device="input")
    out = merge([wiki("w1")], [before, fact, far, mic], horizon="past", now=NOW, n_keywords=2)
    promoted = next(c for c in out[:3] if c["id"] == "c1")
    assert "47 minutes" in promoted["text"] and promoted["passage_of"] == ["c1", "c2"]
    assert "freeze" not in promoted["text"] and "Oğlum" not in promoted["text"], "another stream or 40 s away is not the passage"
    # a screen frame is never folded
    frame = {**raw("f1", 1, kind="screen", hits=1, in_recent_window=True), "text": "frame"}
    assert with_neighbours(frame, [frame, chunk("c9", 0, "speech")])["text"] == "frame"


def test_screen_frames_take_at_most_two_raw_slots_in_all() -> None:
    """13 Oct 2026, the screen stream on: frames of two windows holding the
    question's words crowded the call's decision line out of the raw six."""
    frames = [raw(f"f{i}", 1, kind="screen", hits=3, in_recent_window=True, app_name=f"App{i % 2}") for i in range(4)]
    speech = [raw(f"s{i}", 3 + i, kind="speech", hits=1, in_recent_window=True) for i in range(6)]
    out = merge([wiki("w1")], frames + speech, horizon="any", now=NOW, n_keywords=3)
    kinds = [c.get("kind") for c in out if c["source"] == "raw"]
    assert kinds.count("screen") == 2 and kinds.count("speech") == 4
