"""screenpipe's memory storage as a MemoryStore: their sanitiser, their
FTS5 semantics (every token required, no stemming), their two orders,
their empty-query listing -- plus the contract every claim store meets
(`tests/test_store_contract.py` runs it too)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from memory.models import Claim
from memory.store.screenpipe import ScreenpipeStore, fts_expression, sanitize_fts5_query

T0 = datetime(2026, 8, 22, 10, 0, 0, tzinfo=timezone.utc)


def _store(tmp_path) -> ScreenpipeStore:
    return ScreenpipeStore(db_path=str(tmp_path / "screenpipe.db"))


def _claim(text: str, minutes: int = 0, **kw) -> Claim:
    return Claim(episode_id=uuid4(), text=text, timestamp=T0 + timedelta(minutes=minutes), **kw)


# -- their sanitiser, their own test cases ----------------------------------

def test_sanitize_matches_screenpipes_own_cases() -> None:
    assert sanitize_fts5_query("hello") == '"hello"'
    assert sanitize_fts5_query("hello world") == '"hello" "world"'
    assert sanitize_fts5_query("100.100.0.42") == '"100.100.0.42"'
    assert sanitize_fts5_query("foo(bar)") == '"foo(bar)"'
    assert sanitize_fts5_query("C++") == '"C++"'
    assert sanitize_fts5_query('he said "hello"') == '"he" "said" "hello"'
    assert sanitize_fts5_query("test\\query") == '"testquery"'
    assert sanitize_fts5_query("\\") == ""
    assert sanitize_fts5_query("hello\\ world") == '"hello" "world"'
    assert sanitize_fts5_query("") == "" and sanitize_fts5_query("   ") == ""
    assert fts_expression("hello world") == '"hello" OR "world"'
    assert fts_expression("hello world", "all") == '"hello" "world"'
    assert fts_expression("   ") == ""


# -- their search semantics ---------------------------------------------------

def test_any_token_matches_and_more_tokens_rank_higher(tmp_path) -> None:
    store = _store(tmp_path)
    a = _claim("the deploy moves to friday")
    b = _claim("the deploy needs a form")
    store.write(a); store.write(b)

    assert {c.id for c in store.search("deploy")} == {a.id, b.id}
    assert [c.id for c in store.search("deploy friday")] == [a.id, b.id]   # a has both tokens, b one
    assert [c.id for c in store.search("deploy saturday")] == [a.id, b.id]  # "saturday" matches nothing, "deploy" does
    assert store.search("What did nobody think") == []


def test_a_whole_question_still_finds_the_memory(tmp_path) -> None:
    """The first run: 12 of 12 QMSum questions matched nothing under
    their literal AND. The question words that are not in any memory
    must not veto the ones that are."""
    store = _store(tmp_path)
    c = _claim("Vaughan Gething said the recovery plan focuses on crisis care")
    store.write(c)
    assert [x.id for x in store.search("What did Vaughan Gething think of the mental health recovery plan?")] == [c.id]


def test_match_all_is_their_literal_and(tmp_path) -> None:
    store = _store(tmp_path)
    a = _claim("the deploy moves to friday")
    b = _claim("the deploy needs a form")
    store.write(a); store.write(b)
    assert [c.id for c in store.search("deploy friday", {"match": "all"})] == [a.id]
    assert store.search("deploy saturday", {"match": "all"}) == []


def test_no_stemming_no_prefix(tmp_path) -> None:
    store = _store(tmp_path)
    store.write(_claim("they deployed on friday"))
    assert store.search("deploy") == []          # unicode61 is not a stemmer; "deploy" != "deployed"
    assert store.search("deployed") != []


def test_special_characters_are_literal_not_operators(tmp_path) -> None:
    store = _store(tmp_path)
    c = _claim("the server is at 100.100.0.42 (staging)")
    store.write(c)
    assert [x.id for x in store.search("100.100.0.42")] == [c.id]
    assert [x.id for x in store.search("(staging)")] == [c.id]
    assert store.search('"unbalanced') == []       # quotes stripped, no FTS syntax error


def test_rank_order_puts_the_better_bm25_match_first_and_scores_relative_to_it(tmp_path) -> None:
    store = _store(tmp_path)
    weak = _claim("the deploy on friday is one of many things we discussed at length today with everyone")
    strong = _claim("deploy friday")
    store.write(weak); store.write(strong)

    scored = store.search_scored("deploy friday")
    assert [c.id for c, _ in scored] == [strong.id, weak.id]
    assert scored[0][1] == 1.0 and 0.0 < scored[1][1] < 1.0


def test_recency_order_is_their_listing_order(tmp_path) -> None:
    store = _store(tmp_path)
    older = _claim("deploy friday", minutes=0)
    newer = _claim("deploy is one of many things", minutes=5)
    store.write(older); store.write(newer)

    assert [c.id for c in store.search("deploy", {"order": "recency"})] == [newer.id, older.id]
    assert all(s == 1.0 for _, s in store.search_scored("deploy", {"order": "recency"}))


def test_empty_query_lists_everything_newest_first(tmp_path) -> None:
    store = _store(tmp_path)
    first = _claim("alpha", minutes=0)
    second = _claim("beta", minutes=1)
    store.write(first); store.write(second)
    assert [c.id for c in store.search("")] == [second.id, first.id]


def test_speaker_and_meeting_live_in_tags_and_columns(tmp_path) -> None:
    store = _store(tmp_path)
    c = _claim("the deploy moves to friday", speaker="Professor C", meeting_id="Bed002", type="decision")
    store.write(c)
    row = store._conn.execute("SELECT tags, source, speaker_label, meeting_id FROM memories").fetchone()
    assert row == ('["decision", "Professor C", "Bed002"]', "claim-extractor", "Professor C", "Bed002")
    assert [x.id for x in store.search("deploy", {"speaker": "Professor C"})] == [c.id]
    assert store.search("deploy", {"speaker": "Grad A"}) == []


def test_fts_index_follows_the_row_through_supersession(tmp_path) -> None:
    store = _store(tmp_path)
    old = _claim("the deploy is monday", subject="the deploy window", minutes=0)
    new = _claim("the deploy is friday", subject="the deploy window", minutes=5)
    store.write(old)
    result = store.write(new)

    assert result.superseded == old.id
    assert [c.id for c in store.search("deploy")] == [new.id]
    both = store.search("deploy", {"include_superseded": True})
    assert {c.id for c in both} == {old.id, new.id}
    assert next(c for c in both if c.id == old.id).status == "superseded"
