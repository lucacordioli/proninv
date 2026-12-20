"""screenpipe's own memory storage, as a MemoryStore.

https://github.com/screenpipe/screenpipe -- `crates/screenpipe-db`:
`migrations/20260310000000_create_memories.sql` (the table, its FTS5
shadow and the three sync triggers), `db/memories.rs` (insert with no
dedup, search = `memories_fts MATCH ?` on a sanitised query, list order
`created_at DESC, id DESC`), `db/search.rs` (candidates `ORDER BY rank
LIMIT 5000`), `text_normalizer.rs` (`sanitize_fts5_query`: every
whitespace token double-quoted, quotes and backslashes stripped).

What is theirs, kept verbatim:

  - the `memories` columns (`content`, `source`, `source_context`, `tags`
    JSON, `importance`, `frame_id`, `created_at`, `updated_at`);
  - `memories_fts` as an FTS5 external-content table over `content` and
    `tags`, `unicode61` tokenizer, with their insert/delete/update
    triggers;
  - the query path: `sanitize_fts5_query`, then `MATCH`. Their sanitiser
    quotes every token, and FTS5 reads space-separated terms as an
    implicit AND: every token must occur -- built for someone typing two
    keywords. Handed a whole question ("What did Vaughan Gething think of
    the mental health recovery plan?") that matched nothing in 12 of 12
    queries on the first run, because no memory contains "What", "did"
    and "think". So the tokens are combined with OR here and bm25 ranks
    by how many of them a memory contains; `filters={"match": "all"}`
    is their literal AND. The tokenizer and the per-token quoting are
    unchanged: still no stemming, no prefix (pre-registration amendment 2);
  - the two orders they offer: `rank` (FTS5's bm25, best first -- how
    their candidate set is chosen) and `recency` (`created_at DESC, id
    DESC` -- how their memory list is shown). `rank` is the default here
    because the harness needs a score; `filters={"order": "recency"}`
    gives their listing order;
  - an empty query is not an FTS query: the full table, newest first.

What is ours, beside theirs, so the store meets the same contract as
`vector_only` and `hybrid`: the claim itself (`payload`), `subject` and
`status` for supersession through the shared conflict resolver, and the
indexed `speaker_label` / `meeting_id` that `filters` use. screenpipe has
no supersession -- a memory is edited in place by id -- so the status
column is the one thing this store does that theirs does not; the
`--ignore-status` ablation shows their behaviour.

Replaces `keyword_files` as the compared "no vectors, no LLM at query
time" baseline (pre-registration amendment 2). `KeywordFilesStore`
itself stays: it is `hybrid`'s file layer.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Optional

from memory.models import Claim

from . import conflict_resolver, subject_matcher
from .base import WriteResult

DEFAULT_SUBJECT_SIMILARITY_THRESHOLD = 0.6
DEFAULT_IMPORTANCE = 0.5      # their column default
# A cap on our own FTS query, mirroring the limit screenpipe uses in
# theirs. It is a recall ceiling, not a schema fact: a corpus with more
# than this many matches for a query is silently truncated.
CANDIDATE_LIMIT = int(os.environ.get("MEMORY_SCREENPIPE_CANDIDATE_LIMIT", "") or 5000)
SOURCE = "claim-extractor"    # their `source` column: who wrote the memory

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'user',
    source_context TEXT,
    tags TEXT DEFAULT '[]',
    importance REAL DEFAULT 0.5,
    frame_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    -- ours: the claim and what the store contract needs
    claim_id TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL,
    subject TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    speaker_label TEXT,
    meeting_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at);
CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance DESC);
CREATE INDEX IF NOT EXISTS idx_memories_source ON memories(source);
CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status);
CREATE INDEX IF NOT EXISTS idx_memories_speaker ON memories(speaker_label);
CREATE INDEX IF NOT EXISTS idx_memories_meeting ON memories(meeting_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    tags,
    content='memories',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories
WHEN NEW.content IS NOT NULL AND NEW.content != ''
BEGIN
    INSERT INTO memories_fts(rowid, content, tags)
    VALUES (NEW.id, NEW.content, COALESCE(NEW.tags, ''));
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories
WHEN OLD.content IS NOT NULL AND OLD.content != ''
BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags)
    VALUES ('delete', OLD.id, OLD.content, COALESCE(OLD.tags, ''));
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories
WHEN OLD.content IS NOT NULL AND OLD.content != ''
BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags)
    VALUES ('delete', OLD.id, OLD.content, COALESCE(OLD.tags, ''));
    INSERT INTO memories_fts(rowid, content, tags)
    VALUES (NEW.id, COALESCE(NEW.content, ''), COALESCE(NEW.tags, ''));
END;
"""


def fts_expression(query: str, match: str = "any") -> str:
    """The MATCH expression for a query: their sanitised tokens, joined
    with OR (`any`, the default) or, as their code does, with a space,
    i.e. AND (`all`)."""
    tokens = sanitize_fts5_query(query).split()
    if not tokens:
        return ""
    return " OR ".join(tokens) if match == "any" else " ".join(tokens)


def sanitize_fts5_query(query: str) -> str:
    """`text_normalizer::sanitize_fts5_query`, ported: each whitespace
    token wrapped in double quotes so dots, parentheses, colons and the
    like are literal text, not FTS5 operators; quotes and backslashes
    inside a token removed; empty tokens dropped."""
    out = []
    for token in query.split():
        cleaned = token.replace("\\", "").replace('"', "")
        if cleaned:
            out.append(f'"{cleaned}"')
    return " ".join(out)


class ScreenpipeStore:
    def __init__(
        self,
        db_path: str,
        subject_similarity_threshold: float = DEFAULT_SUBJECT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.subject_similarity_threshold = subject_similarity_threshold
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # -- write ---------------------------------------------------------

    def write(self, claim: Claim) -> WriteResult:
        superseded_id = None
        if claim.subject:
            candidate = subject_matcher.best_matching_active_claim(
                self._active_claims(), claim.subject, self.subject_similarity_threshold
            )
            resolution = conflict_resolver.resolve(claim, candidate)
            if resolution.superseded is not None:
                superseded = resolution.superseded
                superseded.status = "superseded"
                self._conn.execute(
                    "UPDATE memories SET status = 'superseded', payload = ?, "
                    "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE claim_id = ?",
                    (superseded.model_dump_json(), str(superseded.id)),
                )
                superseded_id = superseded.id

        tags = [t for t in (claim.type, claim.speaker, claim.meeting_id) if t]
        source_context = json.dumps({"episode_id": str(claim.episode_id), "record_ids": [str(r) for r in claim.record_ids]})
        self._conn.execute(
            "INSERT OR REPLACE INTO memories "
            "(content, source, source_context, tags, importance, frame_id, created_at, "
            " claim_id, payload, subject, status, speaker_label, meeting_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                claim.text, SOURCE, source_context, json.dumps(tags), DEFAULT_IMPORTANCE, claim.frame_ref,
                claim.timestamp.isoformat(),
                str(claim.id), claim.model_dump_json(), claim.subject, claim.status, claim.speaker, claim.meeting_id,
            ),
        )
        self._conn.commit()
        return WriteResult(claim_id=claim.id, superseded=superseded_id)

    # -- search --------------------------------------------------------

    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]:
        return [claim for claim, _ in self.search_scored(query, filters)]

    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[tuple[Claim, float]]:
        """Their query path. `rank` order: FTS5's bm25 (more negative is
        better), scored relative to the best hit so the top is 1.0 and a
        floor can be applied. `recency` order: their listing order, every
        match scored 1.0 -- the order carries no relevance. An empty
        query is their full listing, newest first."""
        filters = filters or {}
        where, params = _where(filters, filters.get("include_superseded", False))
        order = filters.get("order", "rank")
        expression = fts_expression(query, filters.get("match", "any"))

        if not expression:
            rows = self._conn.execute(
                f"SELECT payload FROM memories {where} ORDER BY created_at DESC, id DESC",  # noqa: S608
                params,
            ).fetchall()
            return [(Claim.model_validate_json(row[0]), 1.0) for row in rows]

        order_by = "f.rank" if order == "rank" else "m.created_at DESC, m.id DESC"
        rows = self._conn.execute(
            "SELECT m.payload, f.rank FROM memories_fts f JOIN memories m ON m.id = f.rowid "
            f"WHERE memories_fts MATCH ? {where.replace('WHERE', 'AND', 1)} "  # noqa: S608
            f"ORDER BY {order_by} LIMIT {CANDIDATE_LIMIT}",
            (expression, *params),
        ).fetchall()
        if not rows:
            return []
        if order != "rank":
            return [(Claim.model_validate_json(payload), 1.0) for payload, _ in rows]
        best = min(rank for _, rank in rows)  # most negative = best
        return [
            (Claim.model_validate_json(payload), (rank / best) if best < 0 else 1.0)
            for payload, rank in rows
        ]

    # -- internals -----------------------------------------------------

    def _active_claims(self) -> list[Claim]:
        rows = self._conn.execute(
            "SELECT payload FROM memories WHERE status = 'active' AND subject IS NOT NULL"
        ).fetchall()
        return [Claim.model_validate_json(row[0]) for row in rows]


def _where(filters: dict, include_superseded: bool) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if not include_superseded:
        clauses.append("status != 'superseded'")
    if filters.get("speaker"):
        clauses.append("speaker_label = ?")
        params.append(filters["speaker"])
    if filters.get("meeting_id"):
        clauses.append("meeting_id = ?")
        params.append(filters["meeting_id"])
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params
