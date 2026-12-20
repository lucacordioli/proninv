"""Experiment 2: vector-only — every claim lives in a sqlite table, found
by real BGE embedding similarity via the real `sqlite-vec` extension.

Uses a plain table plus `sqlite-vec`'s `vec_distance_cosine()` as a
scalar function in `ORDER BY`, rather than a `vec0` virtual table: at our
scale (no need for approximate/indexed nearest-neighbor search yet),
this is simpler because it avoids `vec0`'s requirement of an integer
rowid — our claim ids are UUIDs — while still being genuinely backed by
the real extension, not a Python-side loop. Revisit if/when claim
volume ever makes an actual ANN index worth the added complexity.

Conflict resolution: a new claim's `subject` is matched against existing
*active* claims' subjects via real BGE cosine similarity (not exact
string equality) -- LLMClaimExtractor is prompted for a descriptive
multi-word subject phrase specifically so this has enough signal to
work with (see llm_claim_extractor.py). Known, accepted limitation:
generic sentence embeddings can't reliably distinguish "same identifier,
different descriptor" (should match) from "different identifier, same
descriptor pattern" (should not) when only one word differs -- e.g.
"the alpha project launch timeline" vs "the alpha project launch
deadline" (same project, should match) scores almost identically to
"the alpha project launch timeline" vs "the beta project launch
timeline" (different project, should not) under BGE. Verified
empirically before landing this feature, not discovered later: BGE
reliably separates *different-topic* subjects from *same-topic* ones,
just not *which specific instance* within a topic. `MEMORY_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD`
is calibrated to that same-topic/different-topic gap, not the
finer-grained (and, for a generic embedding, unsolvable) case.
Role-based priority: no ranking hierarchy (see `conflict_resolver.py` for
why not) -- role only ever blocks a supersession when the existing
claim is attributed and the new one isn't; everything else is recency
alone, same as keyword_files.py.
"""

from __future__ import annotations

from typing import Any, Optional

from memory.models import Claim

from . import _bge, conflict_resolver
from .base import WriteResult

DEFAULT_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD = 0.75


class VectorOnlyStore:
    def __init__(
        self,
        db_path: str,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        subject_similarity_threshold: float = DEFAULT_SUBJECT_EMBEDDING_SIMILARITY_THRESHOLD,
    ) -> None:
        self.embedding_model = embedding_model
        self.subject_similarity_threshold = subject_similarity_threshold
        self._conn = _bge.connect(db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY,
                subject TEXT,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                embedding BLOB NOT NULL,
                subject_embedding BLOB,
                speaker_label TEXT,
                meeting_id TEXT
            )
            """
        )
        _bge.ensure_columns(self._conn, "claims", {"speaker_label": "TEXT", "meeting_id": "TEXT"})
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_claims_speaker ON claims(speaker_label)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_claims_meeting ON claims(meeting_id)")
        self._conn.commit()

    def write(self, claim: Claim) -> WriteResult:
        superseded_id = None
        subject_vector = None
        if claim.subject:
            subject_vector = _bge.embed(claim.subject, self.embedding_model)
            candidate = self._active_claim_matching_subject(subject_vector)
            resolution = conflict_resolver.resolve(claim, candidate)
            if resolution.superseded is not None:
                self._conn.execute(
                    "UPDATE claims SET status = 'superseded' WHERE id = ?",
                    (str(resolution.superseded.id),),
                )
                superseded_id = resolution.superseded.id

        vector = _bge.embed(claim.text, self.embedding_model)
        self._conn.execute(
            "INSERT OR REPLACE INTO claims (id, subject, status, payload, embedding, subject_embedding, speaker_label, meeting_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (str(claim.id), claim.subject, claim.status, claim.model_dump_json(), vector, subject_vector,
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
            f"SELECT payload, vec_distance_cosine(embedding, ?) AS distance FROM claims {where} "  # noqa: S608
            f"ORDER BY distance ASC",
            (query_vector, *params),
        ).fetchall()
        return [(Claim.model_validate_json(row[0]), max(0.0, min(1.0, 1.0 - float(row[1])))) for row in rows]

    def _active_claim_matching_subject(self, subject_vector: bytes) -> Optional[Claim]:
        row = self._conn.execute(
            "SELECT payload, vec_distance_cosine(subject_embedding, ?) AS distance FROM claims "
            "WHERE status = 'active' AND subject_embedding IS NOT NULL "
            "ORDER BY distance ASC LIMIT 1",
            (subject_vector,),
        ).fetchone()
        if row is None:
            return None
        payload, distance = row
        if distance > _bge.distance_ceiling(self.subject_similarity_threshold):
            return None
        return Claim.model_validate_json(payload)
