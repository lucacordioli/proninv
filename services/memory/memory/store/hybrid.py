"""Experiment 3: hybrid — files remain the single source of truth for
claim *content* (`KeywordFilesStore`'s file read/write helpers do the
actual writing), but conflict resolution is **not** delegated to
`KeywordFilesStore` the way it used to be. Hybrid makes its own
real-BGE-based subject-match decision via its own sqlite index (same
mechanism, and the same documented limitation, as vector_only.py — see
that module's docstring), then applies the decision using
`KeywordFilesStore`'s file helpers directly. This is deliberately
different from keyword_files.py's own *standalone* conflict resolution
(token-overlap, no embedding): when keyword_files runs as its own
experiment it stays the pure-keyword baseline; when it's the file-backing
half of hybrid, hybrid already has a real vector index available, which
is the whole reason hybrid is its own experiment rather than a copy of
keyword_files.

No duplicated data: the index table stores only (id, file_ref,
embedding, subject_embedding, status) — never claim text. A search hit
reads the actual content back from the file it points to; the vector
index never becomes a second copy of the truth.

Role-based priority: no ranking hierarchy (see `conflict_resolver.py` for
why not) -- role only ever blocks a supersession when the existing
claim is attributed and the new one isn't; everything else is recency
alone, same as the other two backends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from memory.models import Claim

from . import _bge, conflict_resolver
from .base import WriteResult
from .keyword_files import KeywordFilesStore, _read_claim_file, _write_claim_file
from .vector_only import DEFAULT_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD


class HybridStore:
    def __init__(
        self,
        directory: str,
        db_path: str,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        subject_similarity_threshold: float = DEFAULT_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD,
    ) -> None:
        self._files = KeywordFilesStore(directory=directory)
        self.embedding_model = embedding_model
        self.subject_similarity_threshold = subject_similarity_threshold
        self._conn = _bge.connect(db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS claim_index (
                id TEXT PRIMARY KEY,
                file_ref TEXT NOT NULL,
                embedding BLOB NOT NULL,
                subject_embedding BLOB,
                status TEXT NOT NULL,
                speaker_label TEXT,
                meeting_id TEXT
            )
            """
        )
        _bge.ensure_columns(self._conn, "claim_index", {"speaker_label": "TEXT", "meeting_id": "TEXT"})
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_claim_index_speaker ON claim_index(speaker_label)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_claim_index_meeting ON claim_index(meeting_id)")
        self._conn.commit()

    def write(self, claim: Claim) -> WriteResult:
        superseded_id = None
        subject_vector = None
        if claim.subject:
            subject_vector = _bge.embed(claim.subject, self.embedding_model)
            candidate = self._active_claim_matching_subject(subject_vector)
            resolution = conflict_resolver.resolve(claim, candidate)
            if resolution.superseded is not None:
                superseded = resolution.superseded
                superseded.status = "superseded"
                _write_claim_file(self._files.path_for(superseded.id), superseded)
                self._conn.execute(
                    "UPDATE claim_index SET status = 'superseded' WHERE id = ?",
                    (str(superseded.id),),
                )
                superseded_id = superseded.id

        _write_claim_file(self._files.path_for(claim.id), claim)

        text_vector = _bge.embed(claim.text, self.embedding_model)
        self._conn.execute(
            "INSERT OR REPLACE INTO claim_index (id, file_ref, embedding, subject_embedding, status, speaker_label, meeting_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(claim.id), str(self._files.path_for(claim.id)), text_vector, subject_vector, claim.status,
             claim.speaker, claim.meeting_id),
        )
        self._conn.commit()
        return WriteResult(claim_id=claim.id, superseded=superseded_id)

    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]:
        return [claim for claim, _ in self.search_scored(query, filters)]

    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[tuple[Claim, float]]:
        """Ranked by cosine similarity of the claim's BGE embedding to the
        query's; the score is that similarity (1 - cosine distance),
        clamped to [0, 1]."""
        filters = filters or {}
        include_superseded = filters.get("include_superseded", False)
        query_vector = _bge.embed(query, self.embedding_model)

        where, params = _bge.where_clause(filters, include_superseded)
        rows = self._conn.execute(
            f"SELECT file_ref, vec_distance_cosine(embedding, ?) AS distance FROM claim_index {where} "  # noqa: S608
            f"ORDER BY distance ASC",
            (query_vector, *params),
        ).fetchall()
        return [(_read_claim_file(Path(row[0])), max(0.0, min(1.0, 1.0 - float(row[1])))) for row in rows]

    def _active_claim_matching_subject(self, subject_vector: bytes) -> Optional[Claim]:
        row = self._conn.execute(
            "SELECT file_ref, vec_distance_cosine(subject_embedding, ?) AS distance FROM claim_index "
            "WHERE status = 'active' AND subject_embedding IS NOT NULL "
            "ORDER BY distance ASC LIMIT 1",
            (subject_vector,),
        ).fetchone()
        if row is None:
            return None
        file_ref, distance = row
        if distance > _bge.distance_ceiling(self.subject_similarity_threshold):
            return None
        return _read_claim_file(Path(file_ref))
