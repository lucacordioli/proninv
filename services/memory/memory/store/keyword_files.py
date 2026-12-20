"""Experiment 1: **keyword retrieval over flat claim files** — one plain
markdown+frontmatter file per claim, human-readable and git-diffable.

RENAMED. This was `karpathy_files`, which claimed a method it does not
implement. Karpathy's LLM-wiki pattern is one page per *subject*, folded
and rewritten as new material arrives, with an index, an append-only log
and a lint pass. This backend borrows the file format and nothing else:
claims are appended, never folded, and retrieval is pure keyword
matching. The pattern itself is `karpathy_llm_wiki` -- see that module.

What this backend contributes to the 3-way comparison is the *keyword*
axis: it is the only one with no embedding anywhere, which is what makes
it the baseline the two vector backends are measured against.

Frontmatter is hand-rolled (flat `key: value` lines between `---`
markers), not real YAML — the field set is simple enough that adding a
YAML dependency isn't worth it. The delimiter detection is line-based
(only a line that is *exactly* `---` after stripping counts, the first
one opens and the next one closes), not a blind `str.split("---", 2)` —
that distinction matters: a naive split breaks the moment a claim's own
body text contains a `---` line (a markdown rule, emphasis, etc.);
line-based detection doesn't, since anything after the closing delimiter
line stays body regardless of further `---` occurrences within it.

Conflict resolution (Subject matcher + Conflict resolver in
memory-architecture.svg): a new claim whose `subject` is a close enough
match (token-overlap similarity, not exact string equality -- see
`subject_matcher.py`) to an existing *active* claim's subject supersedes
it -- unless `conflict_resolver` says otherwise (see
that module's docstring for the reasoning: role only ever blocks a
supersession when the *existing* claim is attributed and the *new* one
isn't -- no role-priority hierarchy involved). Everything else (both
attributed, neither attributed, or the new one being the attributed
one) is recency alone, same as always.

`search()` matches on shared keywords (stopword-filtered token overlap),
not "the whole query as one literal substring" -- found the hard way,
running a real QMSum evaluation: with the old whole-string check, every
query scored exactly 0 (verified directly: the query "What was decided
on DARPA?" matches zero claims verbatim, but one claim genuinely
contains "DARPA" as a keyword) -- natural-language *question* queries
essentially never appear verbatim inside a claim's *statement* text, so
the old check wasn't "strict keyword search", it was silently broken
for this exact use case. Stopword filtering matters here specifically
because without it, a query like "what was decided" would match nearly
every claim on "was" alone, which isn't meaningfully different from the
previous "match nothing" failure -- both make this backend's actual
retrieval behavior invisible in a comparison against `vector_only`/
`hybrid`. No ranking is applied to multiple keyword matches (an honest
limitation of a deliberately naive baseline, not something this fix
attempts to solve) -- results come back in whatever order
`sorted(glob(...))` (by claim id) produces.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from memory.models import Claim

from . import conflict_resolver, subject_matcher
from .base import WriteResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Small and deliberately not exhaustive -- just enough that common
# function words don't dominate matching (see module docstring). Not
# imported from libs/text-similarity's own stopword list: that one is
# private to that module, and duplicating a dozen words here is cheaper
# than adding a cross-package dependency for it.
_STOPWORDS = frozenset(
    """
    a an the and or but if so to of in on at for from with without by
    is are was were be been being am i you he she it we they this that
    these those have has had do does did will would should can could
    not no yes also very just about anyway what who whom which
    """.split()
)


def _keywords(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS}

_FRONTMATTER_FIELDS = [
    "id",
    "episode_id",
    "subject",
    "speaker",
    "role",
    "timestamp",
    "frame_ref",
    "status",
    "supersedes",
    "meeting_id",
    "turn_start",
    "turn_end",
    "record_ids",
]
# List-valued frontmatter (the records a claim cites), written
# comma-separated so the file stays one `key: value` per line.
_LIST_FIELDS = frozenset({"record_ids"})


def _serialize(value: Any) -> str:
    if isinstance(value, list):
        return ",".join(str(v) for v in value)
    return "null" if value is None else str(value)


def _write_claim_file(path: Path, claim: Claim) -> None:
    dumped = claim.model_dump(mode="json")
    lines = ["---"]
    lines.extend(f"{name}: {_serialize(dumped[name])}" for name in _FRONTMATTER_FIELDS)
    lines.append("---")
    lines.append(claim.text)
    path.write_text("\n".join(lines) + "\n")


def _read_claim_file(path: Path) -> Claim:
    lines = path.read_text().splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path}: expected frontmatter delimiter on the first line")

    closing_index = next(
        (i for i in range(1, len(lines)) if lines[i].strip() == "---"),
        None,
    )
    if closing_index is None:
        raise ValueError(f"{path}: no closing frontmatter delimiter found")

    frontmatter_lines = lines[1:closing_index]
    body_lines = lines[closing_index + 1 :]  # kept verbatim — may itself contain "---" lines

    data: dict[str, Any] = {}
    for line in frontmatter_lines:
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key in _LIST_FIELDS:
            data[key] = [v for v in value.split(",") if v]
        else:
            data[key] = None if value == "null" else value
    data["text"] = "\n".join(body_lines).strip()
    return Claim.model_validate(data)


class KeywordFilesStore:
    def __init__(
        self,
        directory: str,
        subject_similarity_threshold: float = subject_matcher.DEFAULT_SUBJECT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.subject_similarity_threshold = subject_similarity_threshold

    def write(self, claim: Claim) -> WriteResult:
        candidate = self._best_matching_active_claim(claim.subject) if claim.subject else None
        resolution = conflict_resolver.resolve(claim, candidate)
        return self._write_resolved(claim, resolution.superseded)

    def _write_resolved(self, claim: Claim, existing: Optional[Claim]) -> WriteResult:
        """Applies an already-decided supersession target -- split out
        from `write()` so `HybridStore` can make its own (real-BGE-based)
        matching decision and still reuse this exact apply-and-persist
        step, rather than reimplementing file writing itself.
        """
        superseded_id = None
        if existing is not None:
            claim.supersedes = existing.id
            self._mark_superseded(existing)
            superseded_id = existing.id

        _write_claim_file(self.path_for(claim.id), claim)
        return WriteResult(claim_id=claim.id, superseded=superseded_id)

    def search(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[Claim]:
        return [claim for claim, _ in self.search_scored(query, filters)]

    def search_scored(self, query: str, filters: Optional[dict[str, Any]] = None) -> list[tuple[Claim, float]]:
        """Ranked by keyword-overlap count, most-shared-keywords first --
        not "any keyword match is as good as any other". Found the hard
        way via a real evaluation run's own spot-checked results: an
        unranked keyword match lets a claim sharing exactly *one*
        coincidental word with the query (in one real case: a claim
        about a TV remote control matched a query about a research
        workshop, purely because both mention "remote"/similar) rank
        exactly as well as a claim genuinely sharing most of the query's
        real keywords. This doesn't eliminate coincidental single-word
        matches -- a real keyword baseline still has that limitation --
        but it stops them from crowding out genuinely stronger matches
        in the top-k a caller actually asked for.

        Ties (equal overlap count) break on recency (`timestamp`, most
        recent first) -- found via a real evaluation run producing
        different precision/recall/MRR across repeated, identically
        configured runs of the exact same experiment: `claim.id` is a
        fresh random UUID every run (even a cache-hit LLM call still
        builds a brand-new `Claim(id=uuid4(), ...)`), so the previous
        tiebreak (`sorted(glob(...))`, i.e. by filename/id) silently
        reordered tied candidates on every single run. Recency is at
        least a real, meaningful field to break on (same rationale as
        `store/conflict_resolver.py`'s "role first, then recency"), though
        it still doesn't make which candidate wins fully reproducible
        run-over-run when several claims share both overlap count *and*
        an identical timestamp (all claims from one un-chunked episode
        share `episode.start_time` verbatim) -- a real limitation of
        UUID-based claim identity, not something this fixes.
        """
        filters = filters or {}
        include_superseded = filters.get("include_superseded", False)
        query_keywords = _keywords(query)

        scored: list[tuple[int, Claim]] = []
        for path in sorted(self.directory.glob("*.md")):
            claim = _read_claim_file(path)
            if claim.status == "superseded" and not include_superseded:
                continue
            if filters.get("speaker") and claim.speaker != filters["speaker"]:
                continue
            if filters.get("meeting_id") and claim.meeting_id != filters["meeting_id"]:
                continue
            if not query_keywords:
                # No keywords at all (empty query, or a query that's
                # entirely stopwords) -- degrade to "everything", same
                # as the old empty-query behavior, rather than matching
                # nothing. Ranking is meaningless here; every claim ties.
                scored.append((0, claim))
                continue
            overlap = len(_keywords(claim.text) & query_keywords)
            if overlap > 0:
                scored.append((overlap, claim))

        scored.sort(key=lambda pair: (pair[0], pair[1].timestamp), reverse=True)
        # Score = share of the query's keywords the claim carries, so a
        # floor means "at least this fraction of what was asked".
        denominator = len(query_keywords) or 1
        return [(claim, overlap / denominator if query_keywords else 1.0) for overlap, claim in scored]

    def _best_matching_active_claim(self, subject: str) -> Optional[Claim]:
        candidates = [
            claim
            for path in self.directory.glob("*.md")
            for claim in [_read_claim_file(path)]
            if claim.status == "active" and claim.subject
        ]
        return subject_matcher.best_matching_active_claim(candidates, subject, self.subject_similarity_threshold)

    def _mark_superseded(self, claim: Claim) -> None:
        claim.status = "superseded"
        _write_claim_file(self.path_for(claim.id), claim)

    def path_for(self, claim_id: Any) -> Path:
        return self.directory / f"{claim_id}.md"
