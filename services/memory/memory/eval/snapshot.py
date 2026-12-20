"""What each backend actually put on disk -- captured, not described.

A comparison of memory representations is only defensible if the
representations can be shown. This writes, for one run directory, an
`ARTEFACTS.md` a reader can open next to the numbers:

    manifest      store, models, cache dir hash, git revision, when
    tree          every directory with file counts and bytes, the first
                  few entries of each, depth-limited
    samples       one of each kind of file, verbatim (truncated):
                    episodes/<id>.json          the raw layer, immutable
                    keyword/<id>.md             one claim, frontmatter + text
                    vector.db                   sqlite: tables, columns, row counts
                    wiki/conventions.md         the schema
                    wiki/index.md               the catalog
                    wiki/log.md                 the last entries
                    wiki/pages/<slug>.md        one subject page
                    wiki/pages/synthesis.md     what the wiki concludes
                    wiki/sources/<id>.md        one source page

With `--copy`, the text artefacts (everything but sqlite and the model
cache) are copied under the output directory too, so the thesis keeps
the wiki itself, not only a picture of it.

Run directories are per backend (`data/memory/runs/<store>/`) so four
snapshots sit side by side.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

MAX_ENTRIES_PER_DIR = 6
MAX_DEPTH = 4
MAX_SAMPLE_CHARS = 2500
SKIP_DIRS = {"__pycache__"}


def snapshot(run_dir: Path, out_dir: Path, store: str, copy: bool = False, cache_dir: Optional[Path] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [f"# Artefacts — `{store}`", "", *_manifest(run_dir, store, cache_dir), "", "## Tree", "", "```",
             *_tree(run_dir), "```", "", "## Samples", ""]
    for title, path in _samples(run_dir):
        parts += [f"### `{path.relative_to(run_dir)}` — {title}", ""]
        if path.suffix == ".db":
            parts += ["```", *_sqlite(path), "```", ""]
        else:
            text = path.read_text(errors="replace")
            fence = "json" if path.suffix == ".json" else "markdown"
            parts += [f"```{fence}", text[:MAX_SAMPLE_CHARS] + ("\n…" if len(text) > MAX_SAMPLE_CHARS else ""), "```", ""]
    target = out_dir / "ARTEFACTS.md"
    target.write_text("\n".join(parts) + "\n")
    if copy:
        _copy_text(run_dir, out_dir / "files")
    return target


# --- manifest -------------------------------------------------------------

def _manifest(run_dir: Path, store: str, cache_dir: Optional[Path]) -> list[str]:
    rows = [
        ("store", store),
        ("run directory", str(run_dir)),
        ("captured", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        ("git revision", _git_rev(run_dir)),
        ("MEMORY_LLM_MODEL", os.environ.get("MEMORY_LLM_MODEL", "")),
        ("MEMORY_WIKI_MODEL", os.environ.get("MEMORY_WIKI_MODEL", "")),
        ("MEMORY_EVAL_SYNTH_MODEL", os.environ.get("MEMORY_EVAL_SYNTH_MODEL", "")),
        ("MEMORY_EVAL_JUDGE_MODEL", os.environ.get("MEMORY_EVAL_JUDGE_MODEL", "")),
        ("MEMORY_LLM_TEMPERATURE", os.environ.get("MEMORY_LLM_TEMPERATURE", "")),
        ("MEMORY_SEGMENTER", os.environ.get("MEMORY_SEGMENTER", "")),
        ("MEMORY_DATASET", os.environ.get("MEMORY_DATASET", "")),
        ("MEMORY_QMSUM_SPLIT / DOMAIN / MEETING", "/".join(os.environ.get(k, "") for k in
                                                     ("MEMORY_QMSUM_SPLIT", "MEMORY_QMSUM_DOMAIN", "MEMORY_QMSUM_MEETING"))),
        ("bytes on disk", str(_size(run_dir))),
        ("episodes / records", _records_line(run_dir / "episodes")),
    ]
    if cache_dir is not None and cache_dir.exists():
        files = sorted(cache_dir.rglob("*.json"))
        digest = hashlib.sha256()
        for f in files:
            digest.update(f.name.encode())
        rows.append(("model-call cache", f"{len(files)} entries, sha256 of names {digest.hexdigest()[:16]}"))
    return ["| | |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)]


def _records_line(episodes_dir: Path) -> str:
    """How many episodes the run holds and how many records (transcript
    turns) they keep, with how many of those carry a speaker -- the raw
    layer's own fill rate, before any model touched it."""
    import json

    episodes = records = with_speaker = 0
    for path in sorted(episodes_dir.glob("*.json")) if episodes_dir.exists() else []:
        try:
            data = json.loads(path.read_text())
        except ValueError:
            continue
        episodes += 1
        for record in data.get("records", []):
            records += 1
            speaker = (record.get("detail") or {}).get("speaker") or {}
            if speaker.get("name") or speaker.get("label") or speaker.get("id"):
                with_speaker += 1
    return f"{episodes} episodes, {records} records, {with_speaker} with a speaker"


def _git_rev(start: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(start), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "(none)"
    except Exception:
        return "(none)"


def _size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# --- tree -----------------------------------------------------------------

def _tree(root: Path) -> list[str]:
    lines = [f"{root.name}/  ({_count(root)} files, {_size(root):,} bytes)"]
    lines += _walk(root, "", 1)
    return lines


def _walk(directory: Path, prefix: str, depth: int) -> list[str]:
    out: list[str] = []
    entries = sorted((e for e in directory.iterdir() if e.name not in SKIP_DIRS), key=lambda e: (e.is_file(), e.name))
    dirs = [e for e in entries if e.is_dir()]
    files = [e for e in entries if e.is_file()]
    for d in dirs:
        out.append(f"{prefix}{d.name}/  ({_count(d)} files, {_size(d):,} bytes)")
        if depth < MAX_DEPTH:
            out += _walk(d, prefix + "  ", depth + 1)
    for f in files[:MAX_ENTRIES_PER_DIR]:
        out.append(f"{prefix}{f.name}  ({f.stat().st_size:,} bytes)")
    if len(files) > MAX_ENTRIES_PER_DIR:
        out.append(f"{prefix}… {len(files) - MAX_ENTRIES_PER_DIR} more files")
    return out


def _count(path: Path) -> int:
    return sum(1 for f in path.rglob("*") if f.is_file())


# --- samples --------------------------------------------------------------

def _samples(run_dir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []

    def first(pattern: str, title: str, exclude: Iterable[str] = ()) -> None:
        for p in sorted(run_dir.glob(pattern)):
            if p.is_file() and p.stem not in exclude:
                out.append((title, p))
                return

    first("episodes/*.json", "the raw layer: one immutable episode")
    first("karpathy/*.md", "one claim file (keyword_files / hybrid)")
    first("keyword/*.md", "one claim file (keyword_files / hybrid)")
    first("vector.db", "the sqlite index (vector_only / hybrid)")
    first("wiki/conventions.md", "the schema the model reads")
    first("wiki/index.md", "the catalog")
    first("wiki/log.md", "the append-only log")
    first("wiki/pages/overview.md", "what the wiki covers")
    first("wiki/pages/synthesis.md", "what the wiki concludes")
    first("wiki/pages/*.md", "one subject page", exclude=("overview", "synthesis"))
    first("wiki/sources/*.md", "one source page")
    return out


def _sqlite(path: Path) -> list[str]:
    lines: list[str] = []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        for (name, sql) in conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"):
            (n,) = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()
            lines += [f"-- {name}: {n} rows", sql or "", ""]
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({name})")]
            row = conn.execute(f"SELECT * FROM {name} LIMIT 1").fetchone()
            if row:
                shown = {c: (f"<{len(v)} bytes>" if isinstance(v, (bytes, bytearray)) else (str(v)[:120] + ("…" if len(str(v)) > 120 else "")))
                         for c, v in zip(cols, row)}
                lines += ["-- first row:", json.dumps(shown, indent=2), ""]
        conn.close()
    except Exception as exc:  # pragma: no cover - depends on the file
        lines.append(f"(could not read: {exc})")
    return lines


# --- copy -----------------------------------------------------------------

def _copy_text(run_dir: Path, dest: Path) -> None:
    for src in run_dir.rglob("*"):
        if not src.is_file() or src.suffix in (".db", ".db-journal") or any(p in SKIP_DIRS for p in src.parts):
            continue
        target = dest / src.relative_to(run_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
