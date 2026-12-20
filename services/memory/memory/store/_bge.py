"""Real embedding for the Claim index — `vector_only`/`hybrid` only.
`keyword_files` never needs this at all (pure keyword search over
files).

Deliberately separate from libs/text-similarity's cheap hashed stand-in:
that one is shared with the capture-side window-buffer for cheap,
always-on topic-shift/situation-change detection, where loading a real
~130MB model would be the wrong tradeoff for a lightweight daemon. This
module is memory-only, used purely for the Claim index's semantic
search quality.

Model instances are cached per model name (loading is expensive). The
first `embed()` call for a given model triggers a one-time download from
the HuggingFace Hub, cached on disk afterward.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastembed import TextEmbedding

# fastembed (onnxruntime) and sqlite-vec are imported where they are used,
# not at module load: the wiki store never touches them, and the packaged
# app (apps/proninv) leaves them out of its Python runtime.
_model_cache: dict[str, "TextEmbedding"] = {}


def _get_model(model_name: str) -> "TextEmbedding":
    from fastembed import TextEmbedding

    if model_name not in _model_cache:
        _model_cache[model_name] = TextEmbedding(model_name=model_name)
    return _model_cache[model_name]


def embed(text: str, model_name: str) -> bytes:
    """Returns sqlite-vec's serialized float32 blob format, ready to bind
    directly into an INSERT or a `vec_distance_cosine(...)` query.
    """
    import sqlite_vec

    model = _get_model(model_name)
    vector = next(model.embed([text]))
    return sqlite_vec.serialize_float32(vector.tolist())


def connect(db_path: str) -> sqlite3.Connection:
    # The evaluation CLIs wipe the run directory before ingesting
    # (MemoryConfig.fresh) and sqlite3.connect does not create parent
    # directories: the first real vector_only run died with "unable to
    # open database file" on data/memory/runs/vector_only/vector.db.
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.enable_load_extension(True)
    import sqlite_vec

    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def distance_ceiling(similarity_threshold: float) -> float:
    """Converts a cosine *similarity* floor (1.0 = identical, what callers
    configure and reason about) into the *distance* ceiling
    `vec_distance_cosine()` actually returns (0.0 = identical, 2.0 =
    opposite) -- empirically verified as exactly `1 - similarity` (not an
    assumption): identical vectors -> distance 0.0, orthogonal -> 1.0,
    opposite -> 2.0.
    """
    return 1.0 - similarity_threshold


def ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    """Add the columns a newer schema expects to a table created before
    them -- memory-api's live database is never wiped, unlike the
    evaluation's run directories. CREATE TABLE IF NOT EXISTS does not
    touch an existing table, so this is the migration."""
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, kind in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


def where_clause(filters: dict, include_superseded: bool) -> tuple[str, list]:
    """The filters a search accepts, as SQL on the indexed columns:
    `speaker` (exact label) and `meeting_id`, plus the status rule. A
    speaker filter is what "what did C say" becomes when the recall path
    can name C."""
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
